import asyncio
import json
from base64 import b64decode
from dataclasses import asdict
from os import utime
from threading import Event
from unittest.mock import Mock, call, patch

from fastmcp import Client
from mcp.types import AudioContent, ImageContent, TextContent
from nbformat import NotebookNode

from jupyter_notebook_mcp import _cell_search
from jupyter_notebook_mcp._notebook_store import (
    DEFAULT_MAX_OUTPUT_CHARS,
    CellTarget,
    CellVersion,
    NotebookWriter,
    create_notebook_file,
    notebook_format,
    notebook_lock,
    open_notebook_for_execution,
)
from jupyter_notebook_mcp.notebook_file_tools import (
    EditedCell,
    MovedCell,
    clear_output,
    read_cell,
)
from jupyter_notebook_mcp.server import mcp
from tests._support import (
    NotebookTestCase,
    call_cell,
    call_tool_as,
    media_client,
    output_previews,
    write_notebook,
)


class NotebookFileToolTests(NotebookTestCase):
    async def test_create_notebook_is_empty_and_rejects_existing_paths(self) -> None:
        path = self.directory / "new notebook.ipynb"
        async with Client(mcp) as client:
            created = await client.call_tool("create_notebook", {"path": str(path)})
            self.assertEqual(created.structured_content, {"path": str(path.resolve())})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["cells"], [])

            added = await call_tool_as(client, "add_cell", path, CellVersion, source="print(1)")
            self.assertEqual(added.index, 0)
            before = path.read_bytes()
            rejected = await client.call_tool("create_notebook", {"path": str(path)}, raise_on_error=False)
            self.assertTrue(rejected.is_error)
            self.assertEqual(path.read_bytes(), before)

            wrong_extension = path.with_suffix(".json")
            rejected = await client.call_tool(
                "create_notebook", {"path": str(wrong_extension)}, raise_on_error=False,
            )
            self.assertTrue(rejected.is_error)
            self.assertFalse(wrong_extension.exists())

    async def test_notebook_overview_returns_cell_count_and_markdown_headings(self) -> None:
        write_notebook(self.path, source="# Code comment")
        description = "# **Setup** ###\n\nSetup details.\n\n## Notes"
        async with Client(mcp) as client:
            await call_tool_as(client, "add_cell", self.path, CellVersion, index=0, cell_type="markdown", source=description)
            await call_tool_as(client, "add_cell", self.path, CellVersion, cell_type="raw", source="# Raw text")
            await call_tool_as(
                client, "add_cell", self.path, CellVersion, cell_type="markdown",
                source="Some text.\n\n```python\n# In a code fence\n```\n\n> # Quoted heading",
            )
            await call_tool_as(
                client, "add_cell", self.path, CellVersion, cell_type="markdown",
                source="Analysis\n--------\n\n## Data [preparation](https://example.test)\n\n# Results",
            )
            before = self.path.read_bytes()
            result = await client.call_tool("notebook_overview", {"path": str(self.path)})
            self.assertEqual(result.structured_content, {
                "cell_count": 5,
                "headings": [
                    {"index": 0, "level": 1, "title": "Setup"},
                    {"index": 4, "level": 2, "title": "Analysis"},
                ],
                "description": description,
            })
            self.assertEqual(self.path.read_bytes(), before)

    async def test_search_cells_returns_literal_line_matches_and_can_include_outputs(self) -> None:
        write_notebook(self.path, source="skip\nA.B in source\naxb is a different string", output="a.b in stream\n")
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].extend([
            {
                "output_type": "display_data",
                "data": {"text/plain": ["first line\n", "a.b in display\n"], "image/png": "a.b"},
                "metadata": {},
            },
            {
                "output_type": "error", "ename": "ValueError", "evalue": "bad a.b value",
                "traceback": ["first frame", "a.b in traceback"],
            },
        ])
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        async with Client(mcp) as client:
            markdown = await call_tool_as(client, "add_cell", self.path, CellVersion, cell_type="markdown", source="## a.b")
            before = self.path.read_bytes()
            args = {"path": str(self.path), "query": "a.b"}
            source_match = {
                "index": 0, "cell_id": "existing", "line_number": 2, "line": "A.B in source",
                "output_index": None, "line_truncated": False, "mime_type": None,
            }
            heading_match = {
                **source_match, "index": 1, "cell_id": markdown.cell_id, "line_number": 1, "line": "## a.b",
            }
            sources = await client.call_tool("search_cells", args)
            self.assertEqual(sources.structured_content, {
                "matches": [source_match, heading_match], "truncated": False, "next_offset": None,
            })
            both = await client.call_tool("search_cells", {**args, "search_outputs": True})
            self.assertEqual(both.structured_content, {
                "matches": [
                    source_match,
                    {**source_match, "output_index": 0, "line_number": 1, "line": "a.b in stream"},
                    {**source_match, "output_index": 1, "line_number": 2, "line": "a.b in display", "mime_type": "text/plain"},
                    {**source_match, "output_index": 2, "line_number": 1, "line": "ValueError: bad a.b value"},
                    {**source_match, "output_index": 2, "line_number": 3, "line": "a.b in traceback"},
                    heading_match,
                ],
                "truncated": False,
                "next_offset": None,
            })
            assert both.structured_content is not None
            expected = both.structured_content["matches"]
            page_args = {**args, "search_outputs": True, "indices": [1, 0, 1]}
            offset = 0
            for limit, page_matches, next_offset in (
                (2, expected[:2], 2),
                (3, expected[2:5], 5),
                (1, expected[5:], None),
            ):
                page = await client.call_tool("search_cells", {**page_args, "limit": limit, "offset": offset})
                self.assertEqual(page.structured_content, {
                    "matches": page_matches, "truncated": next_offset is not None, "next_offset": next_offset,
                })
                assert page.structured_content is not None
                offset = page.structured_content["next_offset"]

            past_end = await client.call_tool(
                "search_cells", {**page_args, "offset": len(expected) + 1}, raise_on_error=False,
            )
            self.assertTrue(past_end.is_error)
            self.assertEqual(self.path.read_bytes(), before)

    async def test_search_cells_supports_regex_and_case_sensitivity(self) -> None:
        write_notebook(self.path, source="cat-12\nCAT-34\ncat-word\ncat-[0-9]+")
        async with Client(mcp) as client:
            path = str(self.path)
            args = {"path": path, "query": r"^cat-[0-9]+$"}
            literal = await client.call_tool("search_cells", args)
            self.assertEqual(literal.structured_content, {"matches": [], "truncated": False, "next_offset": None})

            for options, expected_lines in (
                ({"query": args["query"], "regex": True}, [1, 2]),
                ({"query": args["query"], "regex": True, "case_sensitive": True}, [1]),
                ({"query": "CAT", "case_sensitive": True}, [2]),
                ({"query": "["}, [4]),
            ):
                with self.subTest(options=options):
                    result = await client.call_tool("search_cells", {"path": path, **options})
                    assert result.structured_content is not None
                    self.assertEqual([match["line_number"] for match in result.structured_content["matches"]], expected_lines)

            invalid = await client.call_tool(
                "search_cells", {"path": path, "query": "[", "regex": True}, raise_on_error=False,
            )
            self.assertTrue(invalid.is_error)
            [error] = invalid.content
            assert isinstance(error, TextContent)
            self.assertIn("Invalid regular expression", error.text)

    async def test_search_pagination_reuses_checkpoint_until_notebook_changes(self) -> None:
        write_notebook(self.path, source="needle first\nneedle second\nneedle third")
        args = {"path": str(self.path), "query": "needle", "limit": 1}
        run = self.enterContext(patch.object(_cell_search, "_run_search", wraps=_cell_search._run_search))
        async with Client(mcp) as client:
            uncached = await client.call_tool("search_cells", {**args, "offset": 1}, raise_on_error=False)
            self.assertTrue(uncached.is_error)
            [error] = uncached.content
            assert isinstance(error, TextContent)
            self.assertIn("Restart the search with offset 0", error.text)
            run.assert_not_called()

            first = await client.call_tool("search_cells", args)
            assert first.structured_content is not None
            continuation = {**args, "offset": first.structured_content["next_offset"]}
            second = await client.call_tool("search_cells", continuation)
            assert second.structured_content is not None
            [match] = second.structured_content["matches"]
            self.assertEqual(match["line"], "needle second")
            self.assertEqual(json.loads(run.call_args.args[0])["resume"], match)

            before = self.path.stat()
            write_notebook(self.path, source="needle third\nneedle first\nneedle second")
            utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
            self.assertEqual(self.path.stat().st_size, before.st_size)
            stale = await client.call_tool("search_cells", continuation, raise_on_error=False)
            self.assertTrue(stale.is_error)
            [error] = stale.content
            assert isinstance(error, TextContent)
            self.assertIn("Restart the search with offset 0", error.text)
            self.assertEqual(run.await_count, 2)

            restarted = await client.call_tool("search_cells", {**args, "offset": 0})
            assert restarted.structured_content is not None
            [match] = restarted.structured_content["matches"]
            self.assertEqual(match["line"], "needle third")
            resumed = await client.call_tool(
                "search_cells", {**args, "offset": restarted.structured_content["next_offset"]},
            )
            assert resumed.structured_content is not None
            [match] = resumed.structured_content["matches"]
            self.assertEqual(match["line"], "needle first")

    async def test_search_pagination_rejects_an_external_write_during_search(self) -> None:
        write_notebook(self.path, source="needle first\nneedle second\nneedle third")
        args = {"path": str(self.path), "query": "needle", "limit": 1}
        run_search = _cell_search._run_search

        async def write_before_worker_reads(request: bytes) -> _cell_search._SearchSuccess | _cell_search._SearchError:
            write_notebook(self.path, source="needle new first\nneedle new second\nneedle new third")
            return await run_search(request)

        async with Client(mcp) as client:
            first = await client.call_tool("search_cells", args)
            assert first.structured_content is not None
            with patch.object(_cell_search, "_run_search", side_effect=write_before_worker_reads):
                continued = await client.call_tool(
                    "search_cells", {**args, "offset": first.structured_content["next_offset"]},
                    raise_on_error=False,
                )

        self.assertTrue(continued.is_error)
        [error] = continued.content
        assert isinstance(error, TextContent)
        self.assertIn("Notebook changed during search", error.text)

    async def test_search_worker_only_matches_lines_after_the_checkpoint(self) -> None:
        write_notebook(self.path, source="needle first\nno hit\nneedle second\nalso no hit\nneedle third")
        checkpoint = _cell_search.CellSearchMatch(0, "existing", 3, "needle second", None, False)
        pattern = Mock(wraps=_cell_search.re.compile("needle"))
        with patch.object(_cell_search, "re", Mock(compile=Mock(return_value=pattern))):
            page, next_match = await _cell_search._search_saved_notebook(
                str(self.path), "needle", indices=None, cell_ids=None, search_outputs=False,
                limit=1, offset=1, regex=True, case_sensitive=True, resume=checkpoint,
            )

        self.assertEqual(pattern.search.call_args_list, [call("also no hit"), call("needle third")])
        self.assertEqual(page.matches, [checkpoint])
        self.assertEqual(page.next_offset, 2)
        self.assertEqual(next_match, _cell_search.CellSearchMatch(0, "existing", 5, "needle third", None, False))

    async def test_slow_search_holds_its_notebook_lock_and_leaves_other_notebooks_responsive(self) -> None:
        write_notebook(self.path, source="a" * 28 + "!")
        lock = notebook_lock(self.path.resolve())
        other_path = self.directory / "other.ipynb"
        write_notebook(other_path)
        worker_started = asyncio.Event()
        workers: list[asyncio.subprocess.Process] = []

        async def start_worker(*args, **kwargs) -> asyncio.subprocess.Process:
            process = await asyncio.create_subprocess_exec(*args, **kwargs)
            workers.append(process)
            worker_started.set()
            return process

        async with Client(mcp) as client:
            with (
                patch.object(_cell_search, "_SEARCH_TIMEOUT_SECONDS", 2),
                patch.object(_cell_search, "create_subprocess_exec", side_effect=start_worker),
            ):
                async with asyncio.TaskGroup() as tasks:
                    search = tasks.create_task(client.call_tool(
                        "search_cells",
                        {"path": str(self.path), "query": r"^(a+)+$", "regex": True},
                        raise_on_error=False,
                    ))
                    await asyncio.wait_for(worker_started.wait(), timeout=5)
                    self.assertTrue(lock.locked())
                    same_notebook = tasks.create_task(call_cell(client, "read_cell", self.path, index=0))
                    other_cell = await asyncio.wait_for(call_cell(client, "read_cell", other_path, index=0), timeout=1.5)
                    self.assertEqual(other_cell.cell_id, "existing")
                    self.assertFalse(same_notebook.done())
                    self.assertFalse(search.done())

            self.assertFalse(lock.locked())
            self.assertEqual(same_notebook.result().cell_id, "existing")
            result = search.result()
            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Notebook search timed out", error.text)
            [worker] = workers
            self.assertIsNotNone(worker.returncode)

    async def test_search_worker_failure_reports_stderr(self) -> None:
        async def fail_worker(executable: str, *args, **kwargs) -> asyncio.subprocess.Process:
            return await asyncio.create_subprocess_exec(
                executable, "-c", "import sys; sys.stderr.write('search worker diagnostic'); sys.exit(7)",
                **kwargs,
            )

        async with Client(mcp) as client:
            with patch.object(_cell_search, "create_subprocess_exec", side_effect=fail_worker):
                result = await client.call_tool(
                    "search_cells", {"path": str(self.path), "query": "print"}, raise_on_error=False,
                )

        self.assertTrue(result.is_error)
        [error] = result.content
        assert isinstance(error, TextContent)
        self.assertIn("exit code 7", error.text)
        self.assertIn("search worker diagnostic", error.text)

    async def test_search_cells_can_search_a_subset_by_index_or_id(self) -> None:
        write_notebook(self.path, source="needle in first cell")
        async with Client(mcp) as client:
            middle = await call_tool_as(client, "add_cell", self.path, CellVersion, source="needle in middle cell")
            last = await call_tool_as(client, "add_cell", self.path, CellVersion, source="needle in last cell")
            args = {"path": str(self.path), "query": "needle", "limit": 2}
            by_index = await client.call_tool("search_cells", {**args, "indices": [2, 1, 2]})
            by_id = await client.call_tool("search_cells", {**args, "cell_ids": [last.cell_id, middle.cell_id]})
            self.assertEqual(by_index.structured_content, by_id.structured_content)
            assert by_index.structured_content is not None
            self.assertEqual([match["index"] for match in by_index.structured_content["matches"]], [1, 2])
            self.assertFalse(by_index.structured_content["truncated"])

            empty = await client.call_tool("search_cells", {**args, "indices": []})
            self.assertEqual(empty.structured_content, {"matches": [], "truncated": False, "next_offset": None})

            for invalid in ({"indices": [0, 3]}, {"cell_ids": ["missing"]}, {"indices": [], "cell_ids": []}):
                with self.subTest(invalid=invalid):
                    rejected = await client.call_tool("search_cells", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(rejected.is_error)

    async def test_search_cells_bounds_match_count_and_long_lines(self) -> None:
        write_notebook(self.path, source=f"{'x' * 800}needle{'y' * 800}\nneedle")
        async with Client(mcp) as client:
            args = {"path": str(self.path), "query": "needle"}
            result = await client.call_tool("search_cells", {**args, "limit": 1})
            assert result.structured_content is not None
            self.assertTrue(result.structured_content["truncated"])
            [match] = result.structured_content["matches"]
            self.assertTrue(match["line_truncated"])
            self.assertLessEqual(len(match["line"]), 500)
            self.assertIn("needle", match["line"])

            exact = await client.call_tool("search_cells", {**args, "limit": 2})
            assert exact.structured_content is not None
            self.assertEqual(len(exact.structured_content["matches"]), 2)
            self.assertFalse(exact.structured_content["truncated"])
            for invalid in ({"query": ""}, {"limit": 0}, {"limit": 101}, {"offset": -1}):
                with self.subTest(invalid=invalid):
                    rejected = await client.call_tool("search_cells", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(rejected.is_error)

    async def test_read_by_index_and_id_with_optional_outputs(self) -> None:
        before = self.path.read_bytes()
        async with Client(mcp) as client:
            default = await call_cell(client, "read_cell", self.path, index=0)
            with_outputs = await call_cell(
                client, "read_cell", self.path, cell_id="existing", include_outputs=True
            )
            for args in ({"index": -1}, {"cell_id": "missing"}, {"index": 0, "cell_id": "existing"}):
                with self.subTest(args=args):
                    result = await client.call_tool(
                        "read_cell", {"path": str(self.path), **args}, raise_on_error=False
                    )
                    self.assertTrue(result.is_error)

        self.assertEqual(default.cell_id, "existing")
        self.assertEqual(default.cell_type, "code")
        self.assertEqual(default.cell["source"], "print(1)")
        self.assertNotIn("outputs", default.cell)
        self.assertEqual(default.output_indices, [])
        self.assertEqual(default.output_count, 1)
        self.assertFalse(default.outputs_truncated)
        self.assertFalse(default.outputs_filtered)
        self.assertEqual(with_outputs.output_indices, [0])
        self.assertEqual(with_outputs.output_count, 1)
        self.assertEqual(
            with_outputs.cell["outputs"],
            [{"output_type": "stream", "name": "stdout", "text": "1\n"}],
        )
        self.assertEqual(default.content_hash, with_outputs.content_hash)
        self.assertEqual(self.path.read_bytes(), before)

    async def test_read_cell_output_pages_saved_text_with_the_normal_budget(self) -> None:
        text = 'é"\\\n' * DEFAULT_MAX_OUTPUT_CHARS
        error = {
            "output_type": "error", "ename": "ValueError", "evalue": "bad value",
            "traceback": ["first frame", "last frame"],
        }
        write_notebook(self.path, output=text)
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append(error)
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        before = self.path.read_bytes()
        async with Client(mcp) as client:
            args = {"path": str(self.path), "index": 0, "output_index": 0}
            offset = 0
            output_hash = None
            pages = []
            for _ in range(20):
                result = await client.call_tool("read_cell_output", {**args, "offset": offset, "output_hash": output_hash})
                assert result.structured_content is not None
                page = result.structured_content
                self.assertEqual((page["index"], page["cell_id"], page["output_index"]), (0, "existing", 0))
                self.assertEqual(page["offset"], offset)
                if output_hash is None:
                    output_hash = page["output_hash"]
                    self.assertIsInstance(output_hash, str)
                self.assertEqual(page["output_hash"], output_hash)
                self.assertLessEqual(
                    len(json.dumps(page["output"], separators=(",", ":"), ensure_ascii=False)),
                    DEFAULT_MAX_OUTPUT_CHARS,
                )
                chunk = page["output"]["text"]
                self.assertTrue(chunk)
                pages.append(chunk)
                if page["next_offset"] is None:
                    break
                offset += len(chunk)
                self.assertEqual(page["next_offset"], offset)
            self.assertEqual("".join(pages), text)

            error_page = await client.call_tool("read_cell_output", {
                "path": str(self.path), "cell_id": "existing", "output_index": 1, "offset": 22, "length": 5,
            })
            assert error_page.structured_content is not None
            self.assertEqual(error_page.structured_content["output"], {"output_type": "error", "text": "first"})
            self.assertEqual(error_page.structured_content["next_offset"], 27)
            for invalid in ({"offset": -1}, {"length": 0}, {"max_output_chars": 2}, {"output_index": 2}):
                with self.subTest(invalid=invalid):
                    result = await client.call_tool("read_cell_output", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(result.is_error)

        self.assertEqual(self.path.read_bytes(), before)

    async def test_output_readers_report_available_saved_indices(self) -> None:
        args = {"path": str(self.path), "cell_id": "existing", "output_index": 1}
        async with media_client() as client:
            for tool, extra in (("read_cell_output", {}), ("read_cell_image", {"mime_type": "image/png"})):
                with self.subTest(tool=tool):
                    missing = await client.call_tool(tool, {**args, **extra}, raise_on_error=False)
                    self.assertTrue(missing.is_error)
                    [error] = missing.content
                    assert isinstance(error, TextContent)
                    self.assertIn("0 <= output_index < 1", error.text)

            cell = await call_cell(client, "read_cell", self.path, cell_id="existing")
            await client.call_tool("clear_output", {
                "path": str(self.path), "cell_id": cell.cell_id, "content_hash": cell.content_hash,
            })
            for tool, extra in (("read_cell_output", {}), ("read_cell_image", {"mime_type": "image/png"})):
                with self.subTest(tool=tool):
                    missing = await client.call_tool(
                        tool, {**args, **extra, "output_index": 0}, raise_on_error=False,
                    )
                    self.assertTrue(missing.is_error)
                    [error] = missing.content
                    assert isinstance(error, TextContent)
                    self.assertIn("Cell at index 0 has no saved outputs", error.text)

    async def test_read_cell_output_rejects_continuation_after_output_changes(self) -> None:
        write_notebook(self.path, output="first output data\n")
        args = {"path": str(self.path), "cell_id": "existing", "output_index": 0, "length": 6}
        async with Client(mcp) as client:
            first = await client.call_tool("read_cell_output", args)
            assert first.structured_content is not None
            output_hash = first.structured_content["output_hash"]
            offset = first.structured_content["next_offset"]
            self.assertEqual(offset, 6)
            self.assertIsInstance(output_hash, str)

            write_notebook(self.path, output="other output data\n", execution_count=2)
            stale = await client.call_tool("read_cell_output", {
                **args, "offset": offset, "output_hash": output_hash,
            }, raise_on_error=False)
            self.assertTrue(stale.is_error)
            [error] = stale.content
            assert isinstance(error, TextContent)
            self.assertIn("Saved output changed", error.text)

            restarted = await client.call_tool("read_cell_output", args)
            assert restarted.structured_content is not None
            self.assertEqual(restarted.structured_content["output"]["text"], "other ")
            self.assertNotEqual(restarted.structured_content["output_hash"], output_hash)

    async def test_searchable_mime_payloads_can_be_paged_explicitly(self) -> None:
        html = "<p>HTML needle</p>\n<p>Another HTML needle</p>" + "é\n" * DEFAULT_MAX_OUTPUT_CHARS
        payload = {"message": "JSON needle", "values": [1, 2]}
        mime_types = ["text/html", "application/json", "application/vnd.example+json", "model/gltf+json"]
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({
            "output_type": "display_data",
            "data": {
                mime_types[0]: html, mime_types[1]: payload,
                mime_types[2]: {"value": "custom JSON needle"}, mime_types[3]: {"value": "model JSON needle"},
            },
            "metadata": {},
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        async with Client(mcp) as client:
            path = str(self.path)
            search_args = {"path": path, "query": "needle", "search_outputs": True}
            result = await client.call_tool("search_cells", search_args)
            assert result.structured_content is not None
            matches = result.structured_content["matches"]
            self.assertEqual([match["output_index"] for match in matches], [1] * (len(mime_types) + 1))
            self.assertEqual([match["mime_type"] for match in matches], [mime_types[0], *mime_types])
            self.assertEqual([match["line_number"] for match in matches], [1, 2, 2, 2, 2])
            offset = 0
            for expected in matches:
                page = await client.call_tool("search_cells", {**search_args, "limit": 1, "offset": offset})
                assert page.structured_content is not None
                self.assertEqual(page.structured_content["matches"], [expected])
                offset = page.structured_content["next_offset"]
            self.assertIsNone(offset)
            args = {"path": path, "cell_id": matches[0]["cell_id"], "output_index": matches[0]["output_index"]}

            default = await client.call_tool("read_cell_output", args)
            assert default.structured_content is not None
            self.assertIsNone(default.structured_content["output"])
            self.assertCountEqual(default.structured_content["text_mime_types"], mime_types)

            first = await client.call_tool("read_cell_output", {**args, "mime_type": "text/html"})
            self.assertTrue(all(isinstance(item, TextContent) for item in first.content))
            assert first.structured_content is not None
            first_page = first.structured_content["output"]
            self.assertLessEqual(
                len(json.dumps(first_page, separators=(",", ":"), ensure_ascii=False)), DEFAULT_MAX_OUTPUT_CHARS,
            )
            offset = first.structured_content["next_offset"]
            self.assertEqual(offset, len(first_page["data"]["text/html"]))
            second = await client.call_tool("read_cell_output", {
                **args, "mime_type": "text/html", "offset": offset, "max_output_chars": 10_000,
            })
            assert second.structured_content is not None
            self.assertIsNone(second.structured_content["next_offset"])
            self.assertEqual(first_page["data"]["text/html"] + second.structured_content["output"]["data"]["text/html"], html)

            for mime_type in mime_types[1:]:
                result = await client.call_tool("read_cell_output", {**args, "mime_type": mime_type})
                assert result.structured_content is not None
                self.assertEqual(set(result.structured_content["output"]["data"]), {mime_type})
                self.assertIn("JSON needle", result.structured_content["output"]["data"][mime_type])
                self.assertIsNone(result.structured_content["next_offset"])

    async def test_read_cell_image_requires_an_explicit_output_and_mime_type(self) -> None:
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>é</text></svg>'
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].extend([
            {"output_type": "display_data", "data": {"text/html": "<b>markup</b>"}, "metadata": {}},
            {
                "output_type": "display_data",
                "data": {"image/png": [png[:48] + "\n", png[48:]], "image/svg+xml": svg},
                "metadata": {"image/png": {"width": 1}},
            },
            {
                "output_type": "execute_result", "execution_count": 1,
                "data": {"text/plain": "plot", "application/json": {"hidden": True}, "audio/wav": "AAAA"},
                "metadata": {},
            },
        ])
        notebook["cells"].append({
            "cell_type": "markdown", "id": "with-attachment", "source": "![plot](attachment:plot.png)",
            "metadata": {}, "attachments": {"plot.png": {"image/png": png}},
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        before = self.path.read_bytes()

        async with media_client() as client:
            preview = await call_cell(
                client, "read_cell", self.path, index=0, include_outputs=True, max_output_chars=10_000,
            )
            self.assertFalse(preview.outputs_truncated)
            self.assertTrue(preview.outputs_filtered)
            self.assertEqual(preview.output_count, 4)
            self.assertEqual(preview.output_indices, [0, 2, 3])
            outputs = output_previews(preview)
            self.assertEqual(outputs[1:], [
                {"output_type": "display_data", "data": {}, "metadata": {},
                 "images": [{"mime_type": "image/png"}, {"mime_type": "image/svg+xml"}]},
                {"output_type": "execute_result", "data": {"text/plain": "plot"}, "metadata": {}, "execution_count": 1,
                 "audio": [{"mime_type": "audio/wav"}]},
            ])
            batch = await client.call_tool("read_cells", {
                "path": str(self.path), "indices": [0, 1], "include_outputs": True,
            })
            self.assertTrue(all(isinstance(item, TextContent) for item in batch.content))
            assert batch.structured_content is not None
            first, markdown = batch.structured_content["result"]
            self.assertEqual(first, asdict(preview))
            self.assertNotIn("attachments", markdown["cell"])
            self.assertEqual(markdown["output_count"], 0)

            args = {"path": str(self.path), "cell_id": preview.cell_id, "output_index": 2}
            descriptor = await client.call_tool("read_cell_output", args)
            self.assertTrue(all(isinstance(item, TextContent) for item in descriptor.content))
            assert descriptor.structured_content is not None
            self.assertEqual(descriptor.structured_content["output"], outputs[1])
            self.assertIsNone(descriptor.structured_content["next_offset"])
            rejected = await client.call_tool("read_cell_output", {**args, "mime_type": "image/png"}, raise_on_error=False)
            self.assertTrue(rejected.is_error)
            unsupported = await client.call_tool("read_cell_output", {**args, "output_index": 1})
            assert unsupported.structured_content is not None
            self.assertIsNone(unsupported.structured_content["output"])
            display = await client.call_tool("read_cell_output", {**args, "output_index": 3, "offset": 1, "length": 2})
            assert display.structured_content is not None
            self.assertEqual(display.structured_content["output"]["data"], {"text/plain": "lo"})
            self.assertEqual(display.structured_content["next_offset"], 3)
            for mime_type, expected in (("image/png", b64decode(png)), ("image/svg+xml", svg.encode("utf-8"))):
                result = await client.call_tool("read_cell_image", {**args, "mime_type": mime_type})
                self.assertIsNone(result.structured_content)
                [image] = result.content
                self.assertIsInstance(image, ImageContent)
                assert isinstance(image, ImageContent)
                self.assertEqual(image.mime_type, mime_type)
                self.assertEqual(b64decode(image.data), expected)

            for invalid in ({}, {"mime_type": "text/html"}, {"mime_type": "image/jpeg"},
                            {"mime_type": "image/png", "output_index": -1},
                            {"mime_type": "image/png", "output_index": 0}):
                with self.subTest(invalid=invalid):
                    result = await client.call_tool("read_cell_image", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(result.is_error)
                    self.assertTrue(all(isinstance(item, TextContent) for item in result.content))

        self.assertEqual(self.path.read_bytes(), before)

    async def test_read_cell_audio_returns_native_content_for_an_audio_only_output(self) -> None:
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({
            "output_type": "display_data",
            "data": {"audio/wav": ["UklG\n", "Rg=="], "audio/ogg": "invalid!"},
            "metadata": {},
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        before = self.path.read_bytes()

        async with media_client() as client:
            args = {"path": str(self.path), "index": 0, "output_index": 1}
            cell = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(cell.output_indices, [0, 1])
            self.assertTrue(cell.outputs_filtered)
            expected = {
                "output_type": "display_data", "data": {}, "metadata": {},
                "audio": [{"mime_type": "audio/wav"}, {"mime_type": "audio/ogg"}],
            }
            self.assertEqual(output_previews(cell)[1], expected)
            page = await client.call_tool("read_cell_output", args)
            assert page.structured_content is not None
            self.assertEqual(page.structured_content["output"], expected)
            self.assertEqual(page.structured_content["text_mime_types"], [])
            self.assertIsNone(page.structured_content["next_offset"])

            audio = await client.call_tool("read_cell_audio", {**args, "mime_type": "audio/wav"})
            self.assertIsNone(audio.structured_content)
            self.assertEqual(audio.content, [AudioContent(type="audio", mime_type="audio/wav", data="UklGRg==")])

            for invalid in (
                {}, {"mime_type": "image/png"}, {"mime_type": "audio/mpeg"}, {"mime_type": "audio/ogg"},
                {"mime_type": "audio/wav", "output_index": -1},
            ):
                with self.subTest(invalid=invalid):
                    result = await client.call_tool("read_cell_audio", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(result.is_error)

        self.assertEqual(self.path.read_bytes(), before)

    async def test_read_cell_audio_selects_clips_within_one_output(self) -> None:
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({
            "output_type": "display_data",
            "data": {
                "audio/wav": "YQ==",
                "text/html": (
                    '<audio src="data:audio/wav;base64,Yg=="></audio>'
                    '<audio src="data:audio/ogg;base64,eA=="></audio>'
                    '<audio><source src="data:audio/wav;base64,Yw=="></audio>'
                ),
            },
            "metadata": {},
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")

        async with media_client() as client:
            args = {"path": str(self.path), "index": 0, "output_index": 1}
            page = await client.call_tool("read_cell_output", args)
            assert page.structured_content is not None
            self.assertEqual(page.structured_content["output"]["audio"], [
                {"mime_type": "audio/wav", "clip_count": 3}, {"mime_type": "audio/ogg"},
            ])
            wav_args = {**args, "mime_type": "audio/wav"}
            for clip_index, data in enumerate(("YQ==", "Yg==", "Yw==")):
                request = {**wav_args, "clip_index": clip_index} if clip_index else wav_args
                result = await client.call_tool("read_cell_audio", request)
                clip, hint = result.content
                self.assertEqual(clip, AudioContent(type="audio", mime_type="audio/wav", data=data))
                assert isinstance(hint, TextContent)
                self.assertIn(f"Clip {clip_index + 1} of 3", hint.text)
                self.assertIn("clip_index from 0 to 2", hint.text)
            for clip_index in (-1, 3):
                error = await client.call_tool(
                    "read_cell_audio", {**wav_args, "clip_index": clip_index}, raise_on_error=False,
                )
                self.assertTrue(error.is_error)
                [message] = error.content
                assert isinstance(message, TextContent)
                self.assertIn("0 <= clip_index < 3", message.text)

    async def test_read_cell_can_expand_the_output_preview(self) -> None:
        output = '"\\' * DEFAULT_MAX_OUTPUT_CHARS + "\n"
        write_notebook(self.path, output="first stream\n")
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({"output_type": "stream", "name": "stderr", "text": output})
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        before = self.path.read_bytes()
        async with Client(mcp) as client:
            preview = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertTrue(preview.outputs_truncated)
            self.assertFalse(preview.outputs_filtered)
            limited = output_previews(preview)
            self.assertLessEqual(
                len(json.dumps(limited, separators=(",", ":"), ensure_ascii=False)), DEFAULT_MAX_OUTPUT_CHARS,
            )
            first, second = limited
            self.assertEqual(first["text"], "first stream\n")
            second_text = second["text"]
            assert isinstance(second_text, str)
            self.assertTrue(output.startswith(second_text))
            self.assertTrue(second_text)

            expanded = await call_cell(
                client, "read_cell", self.path, index=0,
                include_outputs=True, max_output_chars=5 * DEFAULT_MAX_OUTPUT_CHARS,
            )
            self.assertFalse(expanded.outputs_truncated)
            self.assertEqual([item["text"] for item in output_previews(expanded)], ["first stream\n", output])
            batch = await client.call_tool(
                "read_cells", {"path": str(self.path), "indices": [0], "include_outputs": True},
            )
            self.assertEqual(batch.structured_content, {"result": [asdict(preview)]})
            self.assertEqual(self.path.read_bytes(), before)

            notebook["cells"][0]["outputs"].reverse()
            self.path.write_text(json.dumps(notebook), encoding="utf-8")
            preview = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertTrue(preview.outputs_truncated)
            large, small = output_previews(preview)
            self.assertEqual(small["text"], "first stream\n")
            large_text = large["text"]
            assert isinstance(large_text, str)
            self.assertTrue(output.startswith(large_text))
            self.assertGreater(len(json.dumps(large, separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS * 3 // 4)

    async def test_output_preview_prioritizes_the_final_error(self) -> None:
        stream_text = "x" * (2 * DEFAULT_MAX_OUTPUT_CHARS)
        error = {
            "output_type": "error", "ename": "ValueError", "evalue": "example",
            "traceback": ["outer frame", "inner frame"],
        }
        write_notebook(self.path, output=stream_text)
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append(error)
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        async with Client(mcp) as client:
            result = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertTrue(result.outputs_truncated)
            self.assertEqual(result.output_indices, [0, 1])
            stream, actual_error = output_previews(result)
            preview_text = stream["text"]
            assert isinstance(preview_text, str)
            self.assertTrue(preview_text)
            self.assertLess(len(preview_text), len(stream_text))
            self.assertEqual(actual_error, error)

            error["traceback"] = ["outer frame", "inner frame " + stream_text]
            self.path.write_text(json.dumps(notebook), encoding="utf-8")
            result = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertTrue(result.outputs_truncated)
            self.assertEqual(result.output_indices, [1])
            [actual_error] = output_previews(result)
            batch = await client.call_tool(
                "read_cells", {"path": str(self.path), "indices": [0], "include_outputs": True},
            )
            self.assertEqual(batch.structured_content, {"result": [asdict(result)]})
            self.assertEqual(actual_error["ename"], "ValueError")
            self.assertEqual(actual_error["evalue"], "example")
            traceback = actual_error["traceback"]
            assert isinstance(traceback, list)
            [frame] = traceback
            self.assertTrue(frame.startswith("inner frame "))
            self.assertLess(len(frame), len(error["traceback"][-1]))
            self.assertLessEqual(
                len(json.dumps(result.cell["outputs"], separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS,
            )

    async def test_add_inserts_before_an_anchor_or_appends(self) -> None:
        async with Client(mcp) as client:
            inserted = await call_tool_as(
                client, "add_cell", self.path, CellVersion, cell_id="existing", cell_type="markdown", source="# Title"
            )
            appended = await call_tool_as(client, "add_cell", self.path, CellVersion, cell_type="raw", source="raw text")
            original = await call_cell(client, "read_cell", self.path, index=1)
            saved = await call_cell(client, "read_cell", self.path, cell_id=inserted.cell_id)
            saved_raw = await call_cell(client, "read_cell", self.path, cell_id=appended.cell_id)

        self.assertEqual((saved.index, saved.cell_type), (0, "markdown"))
        self.assertEqual((original.index, original.cell_id), (1, "existing"))
        self.assertEqual((saved_raw.index, saved_raw.cell_type), (2, "raw"))
        self.assertEqual(saved.content_hash, inserted.content_hash)
        self.assertEqual(saved_raw.content_hash, appended.content_hash)

    async def test_read_cells_preserves_request_order_and_filters_outputs(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            added = await call_tool_as(client, "add_cell", self.path, CellVersion, source="# End", cell_type="markdown")
            appended = await call_cell(client, "read_cell", self.path, cell_id=added.cell_id)
            with_outputs = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            before = self.path.read_bytes()
            by_index = await client.call_tool("read_cells", {"path": str(self.path), "indices": [1, 0]})
            by_id = await client.call_tool(
                "read_cells",
                {"path": str(self.path), "cell_ids": [original.cell_id, appended.cell_id], "include_outputs": True},
            )
            self.assertEqual(by_index.structured_content, {"result": [asdict(appended), asdict(original)]})
            self.assertEqual(by_id.structured_content, {"result": [asdict(with_outputs), asdict(appended)]})
            self.assertEqual(self.path.read_bytes(), before)

    async def test_edit_accepts_a_shared_source_hash_and_rejects_stale_hashes(self) -> None:
        async with Client(mcp) as reader, Client(mcp) as editor:
            original = await call_cell(reader, "read_cell", self.path, index=0)
            write_notebook(self.path, output="rerun\n", execution_count=2)
            rerun = await call_cell(reader, "read_cell", self.path, index=0)
            self.assertEqual(original.content_hash, rerun.content_hash)

            edited = await call_tool_as(
                editor, "edit_cell", self.path, EditedCell, cell_id=original.cell_id,
                source="print(2)", content_hash=original.content_hash,
            )
            self.assertNotEqual(edited.content_hash, original.content_hash)
            before = self.path.read_bytes()
            for precondition in ({}, {"content_hash": original.content_hash}):
                result = await reader.call_tool(
                    "edit_cell", {"path": str(self.path), "index": 0, "source": "stale", **precondition},
                    raise_on_error=False,
                )
                self.assertTrue(result.is_error)

            saved = await call_cell(reader, "read_cell", self.path, index=0)
            self.assertEqual(saved.cell["source"], "print(2)")
            self.assertEqual(self.path.read_bytes(), before)

    async def test_edit_returns_a_diff_of_old_and_new_source(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(original.cell["source"], "print(1)")
            edited = await call_tool_as(
                client, "edit_cell", self.path, EditedCell, index=0,
                source="print(2)\nprint(3)", content_hash=original.content_hash,
            )
            saved = await call_cell(client, "read_cell", self.path, cell_id=edited.cell_id)
            self.assertEqual(saved.cell["source"], "print(2)\nprint(3)")
            self.assertEqual(saved.content_hash, edited.content_hash)
            self.assertNotEqual(edited.content_hash, original.content_hash)
            self.assertEqual(edited.diff, (
                f"--- cell/{edited.cell_id}\n"
                f"+++ cell/{edited.cell_id}\n"
                "@@ -1 +1,2 @@\n"
                "-print(1)\n"
                "\\ No newline at end of file\n"
                "+print(2)\n"
                "+print(3)\n"
                "\\ No newline at end of file\n"
            ))

    async def test_move_cell_returns_old_and_new_index(self) -> None:
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(2)")
            await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(3)")

            moved = await call_tool_as(
                client, "move_cell", self.path, MovedCell,
                index=0,
                content_hash=first.content_hash,
                new_index=2,
            )

            self.assertEqual(moved.old_index, 0)
            self.assertEqual(moved.new_index, 2)
            self.assertEqual(moved.cell_id, first.cell_id)

            remaining = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(remaining.cell_id, second.cell_id)
            self.assertEqual((await call_cell(client, "read_cell", self.path, index=2)).cell_id, first.cell_id)

    async def test_move_cell_by_id(self) -> None:
        async with Client(mcp) as client:
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(2)")
            moved = await call_tool_as(
                client, "move_cell", self.path, MovedCell,
                cell_id=second.cell_id,
                content_hash=second.content_hash,
                new_index=0,
            )
            self.assertEqual(moved.old_index, 1)
            self.assertEqual(moved.new_index, 0)
            self.assertEqual(moved.cell_id, second.cell_id)

            top = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(top.cell_id, second.cell_id)

    async def test_move_cell_rejects_stale_hash_and_out_of_range(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(2)")

            stale = await client.call_tool(
                "move_cell",
                {"path": str(self.path), "index": 0, "content_hash": "stale", "new_index": 1},
                raise_on_error=False,
            )
            self.assertTrue(stale.is_error)

            for new_index in (-1, 2, 5):
                with self.subTest(new_index=new_index):
                    out_of_range = await client.call_tool(
                        "move_cell",
                        {
                            "path": str(self.path), "index": 0,
                            "content_hash": original.content_hash, "new_index": new_index,
                        },
                        raise_on_error=False,
                    )
                    self.assertTrue(out_of_range.is_error)
                    [error] = out_of_range.content
                    assert isinstance(error, TextContent)
                    self.assertIn(f"Cell index out of range: {new_index}", error.text)

            # unchanged
            self.assertEqual(await call_cell(client, "read_cell", self.path, index=0), original)
            saved_second = await call_cell(client, "read_cell", self.path, index=1)
            self.assertEqual((saved_second.cell_id, saved_second.content_hash), (second.cell_id, second.content_hash))

    async def test_concurrent_edits_of_the_same_version_only_save_once(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            edits = (
                client.call_tool(
                    "edit_cell",
                    {
                        "path": str(self.path),
                        "index": 0,
                        "source": source,
                        "content_hash": original.content_hash,
                    },
                    raise_on_error=False,
                )
                for source in ("first", "second")
            )
            results = await asyncio.gather(*edits)
            self.assertEqual(sum(result.is_error for result in results), 1)
            winner = next(result for result in results if not result.is_error)
            assert winner.structured_content is not None
            saved = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(saved.content_hash, winner.structured_content["content_hash"])

    async def test_edit_preserves_notebook_when_fsync_fails(self) -> None:
        original_contents = self.path.read_bytes()
        original_paths = set(self.directory.iterdir())

        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            with patch("jupyter_notebook_mcp._notebook_store.fsync", side_effect=OSError("sync failed")) as sync:
                result = await client.call_tool(
                    "edit_cell",
                    {
                        "path": str(self.path), "index": 0, "source": "print(2)",
                        "content_hash": original.content_hash,
                    },
                    raise_on_error=False,
                )

        sync.assert_called_once()
        self.assertTrue(result.is_error)
        self.assertEqual(self.path.read_bytes(), original_contents)
        self.assertEqual(set(self.directory.iterdir()), original_paths)

    async def test_edit_preserves_an_external_save_after_loading(self) -> None:
        external_path = self.directory / "external.ipynb"
        write_notebook(external_path, output="rerun\n", execution_count=2)
        external_contents = external_path.read_bytes()
        original_stat = self.path.stat()
        write = notebook_format.write

        def write_and_simulate_external_save(notebook: NotebookNode, stream: NotebookWriter) -> None:
            write(notebook, stream)
            self.path.write_bytes(external_contents)
            utime(self.path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns + 2_000_000_000))

        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            with patch.object(notebook_format, "write", side_effect=write_and_simulate_external_save):
                result = await client.call_tool(
                    "edit_cell",
                    {
                        "path": str(self.path), "index": 0, "source": "print(2)",
                        "content_hash": original.content_hash,
                    },
                    raise_on_error=False,
                )

        self.assertTrue(result.is_error)
        [error] = result.content
        assert isinstance(error, TextContent)
        self.assertIn("Notebook changed on disk", error.text)
        self.assertEqual(self.path.read_bytes(), external_contents)

    async def test_notebook_writes_hold_the_lock_until_finished_after_direct_cancellation(self) -> None:
        loop = asyncio.get_running_loop()
        write = notebook_format.write
        for operation in ("create", "edit", "execute"):
            with self.subTest(operation=operation):
                path = (self.directory / f"{operation}.ipynb").resolve()
                if operation != "create":
                    write_notebook(path)

                write_started = asyncio.Event()
                reader_started = asyncio.Event()
                release_write = Event()

                def pause_write(notebook: NotebookNode, stream: NotebookWriter) -> None:
                    loop.call_soon_threadsafe(write_started.set)
                    if not release_write.wait(timeout=5):
                        raise TimeoutError("Test did not release the notebook writer")
                    write(notebook, stream)

                async def save() -> None:
                    if operation == "create":
                        await create_notebook_file(str(path))
                        return
                    original = await read_cell(str(path), index=0)
                    if operation == "edit":
                        await clear_output(str(path), original.content_hash, index=0)
                    else:
                        target = CellTarget(original.content_hash, index=0)
                        async with open_notebook_for_execution(str(path), [target]) as (_, _, selected):
                            selected[0]["outputs"] = []

                async def read_after_save() -> bytes:
                    reader_started.set()
                    async with notebook_lock(path):
                        return path.read_bytes()

                with patch.object(notebook_format, "write", side_effect=pause_write):
                    async with asyncio.TaskGroup() as tasks:
                        writer = tasks.create_task(save())
                        try:
                            await asyncio.wait_for(write_started.wait(), timeout=5)
                            reader = tasks.create_task(read_after_save())
                            await reader_started.wait()
                            writer.cancel("first cancellation")
                            await asyncio.sleep(0)
                            writer.cancel("second cancellation")
                            await asyncio.sleep(0)
                            self.assertFalse(writer.done())
                            self.assertFalse(reader.done())
                        finally:
                            release_write.set()

                with self.assertRaisesRegex(asyncio.CancelledError, "first cancellation"):
                    writer.result()
                cells = json.loads(reader.result())["cells"]
                if operation == "create":
                    self.assertEqual(cells, [])
                else:
                    self.assertEqual(cells[0]["outputs"], [])

    async def test_execution_context_preserves_the_error_if_the_final_save_fails(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
        target = CellTarget(original.content_hash, index=0)
        execution_error = RuntimeError("execution failed")
        with patch.object(notebook_format, "write", side_effect=OSError("save failed")) as write:
            with self.assertRaises(RuntimeError) as caught:
                async with open_notebook_for_execution(str(self.path), [target]):
                    raise execution_error
        write.assert_called_once()
        self.assertIs(caught.exception, execution_error)
        self.assertEqual(execution_error.__notes__, ["Could not save notebook: save failed"])

    async def test_clear_output_requires_a_current_hash_and_preserves_other_cell_data(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertTrue(original.cell["outputs"])
            before = self.path.read_bytes()
            args = {"path": str(self.path), "cell_id": original.cell_id}
            stale = await client.call_tool(
                "clear_output", {**args, "content_hash": "stale"}, raise_on_error=False,
            )
            self.assertTrue(stale.is_error)
            self.assertEqual(self.path.read_bytes(), before)

            cleared = await call_tool_as(client, "clear_output", self.path, CellVersion, cell_id=original.cell_id, content_hash=original.content_hash)
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(cleared, CellVersion(saved.index, saved.cell_id, saved.content_hash))
            self.assertEqual(saved.cell, {**original.cell, "outputs": [], "execution_count": None})
            self.assertEqual(saved.content_hash, original.content_hash)

    async def test_clear_outputs_validates_the_batch_and_returns_cells_in_request_order(self) -> None:
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            first_version = CellVersion(first.index, first.cell_id, first.content_hash)
            markdown = await call_tool_as(client, "add_cell", self.path, CellVersion, source="# Notes", cell_type="markdown")
            last = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(2)")
            notebook = json.loads(self.path.read_bytes())
            notebook["cells"][last.index]["outputs"] = notebook["cells"][first.index]["outputs"]
            notebook["cells"][last.index]["execution_count"] = 7
            self.path.write_text(json.dumps(notebook), encoding="utf-8")

            first_target = {"index": first.index, "content_hash": first.content_hash}
            last_target = {"cell_id": last.cell_id, "content_hash": last.content_hash}
            path = {"path": str(self.path)}
            before = self.path.read_bytes()
            for invalid in (
                {**last_target, "content_hash": "stale"},
                {"index": markdown.index, "content_hash": markdown.content_hash},
                {"cell_id": first.cell_id, "content_hash": first.content_hash},
            ):
                with self.subTest(invalid=invalid):
                    rejected = await client.call_tool(
                        "clear_outputs", {**path, "targets": [first_target, invalid]}, raise_on_error=False,
                    )
                    self.assertTrue(rejected.is_error)
                    self.assertEqual(self.path.read_bytes(), before)

            result = await client.call_tool("clear_outputs", {**path, "targets": [last_target, first_target]})
            saved = [
                await call_cell(client, "read_cell", self.path, index=position, include_outputs=True)
                for position in (last.index, first.index)
            ]
            self.assertEqual(result.structured_content, {"result": [asdict(last), asdict(first_version)]})
            self.assertEqual([cell.cell["outputs"] for cell in saved], [[], []])
            self.assertEqual([cell.cell["execution_count"] for cell in saved], [None, None])
            saved_markdown = await call_cell(client, "read_cell", self.path, index=markdown.index)
            self.assertEqual(saved_markdown.cell["source"], "# Notes")
            self.assertEqual(saved_markdown.content_hash, markdown.content_hash)

    async def test_remove_requires_a_current_hash_and_persists_by_id_and_index(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            appended = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(3)")
            edited = await call_tool_as(
                client, "edit_cell", self.path, EditedCell, cell_id=original.cell_id,
                source="print(2)", content_hash=original.content_hash,
            )
            target = {"path": str(self.path), "cell_id": original.cell_id}
            before = self.path.read_bytes()
            for precondition in ({}, {"content_hash": original.content_hash}):
                rejected = await client.call_tool(
                    "remove_cell", {**target, **precondition}, raise_on_error=False
                )
                self.assertTrue(rejected.is_error)
                self.assertEqual(self.path.read_bytes(), before)

            removed = await client.call_tool("remove_cell", {**target, "content_hash": edited.content_hash})
            self.assertEqual(removed.structured_content, {"index": 0, "cell_id": original.cell_id})
            remaining = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(remaining.cell_id, appended.cell_id)
            removed = await client.call_tool(
                "remove_cell", {"path": str(self.path), "index": 0, "content_hash": remaining.content_hash}
            )
            self.assertEqual(removed.structured_content, {"index": 0, "cell_id": appended.cell_id})

        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["cells"], [])

    async def test_remove_cells_rejects_partial_batches_and_returns_original_indices(self) -> None:
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            middle = await call_tool_as(client, "add_cell", self.path, CellVersion, source="keep")
            last = await call_tool_as(client, "add_cell", self.path, CellVersion, source="remove")
            by_index = {"index": 2, "content_hash": last.content_hash}
            by_id = {"cell_id": first.cell_id, "content_hash": first.content_hash}
            before = self.path.read_bytes()
            for invalid in (
                {"cell_id": first.cell_id},
                {**by_id, "content_hash": "stale"},
                {"cell_id": last.cell_id, "content_hash": last.content_hash},
                {"index": 3, "content_hash": first.content_hash},
            ):
                with self.subTest(target=invalid):
                    rejected = await client.call_tool(
                        "remove_cells", {"path": str(self.path), "targets": [by_index, invalid]},
                        raise_on_error=False,
                    )
                    self.assertTrue(rejected.is_error)
                    self.assertEqual(self.path.read_bytes(), before)

            removed = await client.call_tool(
                "remove_cells", {"path": str(self.path), "targets": [by_index, by_id]}
            )
            self.assertEqual(removed.structured_content, {"result": [
                {"index": 2, "cell_id": last.cell_id}, {"index": 0, "cell_id": first.cell_id},
            ]})
            remaining = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(remaining.cell_id, middle.cell_id)

        self.assertEqual(len(json.loads(self.path.read_text(encoding="utf-8"))["cells"]), 1)

    async def test_legacy_cell_id_is_stable_and_persists_on_write(self) -> None:
        write_notebook(self.path, legacy=True)
        before = self.path.read_bytes()
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            self.assertEqual(await call_cell(client, "read_cell", self.path, cell_id=original.cell_id), original)
            self.assertEqual(self.path.read_bytes(), before)
            await call_tool_as(
                client, "edit_cell", self.path, EditedCell, cell_id=original.cell_id,
                source="legacy edit", content_hash=original.content_hash,
            )
        self.assertRegex(self.path.read_text(encoding="utf-8"), rf'"id"\s*:\s*"{original.cell_id}"')
