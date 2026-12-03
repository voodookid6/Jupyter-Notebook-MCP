import json
from os import utime
from unittest.mock import patch

from fastmcp import Client
from mcp.types import TextContent

from jupyter_notebook_mcp.notebook_data import cell_search
from jupyter_notebook_mcp.notebook_data.file_store import CellVersion
from jupyter_notebook_mcp.server import mcp
from jupyter_notebook_mcp.tools import search_tools
from tests._support import NotebookTestCase, call_tool_as, write_notebook


class SearchToolTests(NotebookTestCase):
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
        run = self.enterContext(patch.object(search_tools, "run_search", wraps=search_tools.run_search))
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
        run_search = search_tools.run_search

        async def write_before_worker_reads(request: bytes) -> cell_search._SearchSuccess | cell_search._SearchError:
            write_notebook(self.path, source="needle new first\nneedle new second\nneedle new third")
            return await run_search(request)

        async with Client(mcp) as client:
            first = await client.call_tool("search_cells", args)
            assert first.structured_content is not None
            with patch.object(search_tools, "run_search", side_effect=write_before_worker_reads):
                continued = await client.call_tool(
                    "search_cells", {**args, "offset": first.structured_content["next_offset"]},
                    raise_on_error=False,
                )

        self.assertTrue(continued.is_error)
        [error] = continued.content
        assert isinstance(error, TextContent)
        self.assertIn("Notebook changed during search", error.text)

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

    async def test_search_continuation_crosses_from_source_into_output(self) -> None:
        await self.assert_search_pages((2, 2, 2))

    async def test_search_continuation_crosses_between_outputs(self) -> None:
        await self.assert_search_pages((4, 4))

    async def test_search_continuation_accepts_a_different_page_limit(self) -> None:
        await self.assert_search_pages((1, 3, 2))

    async def assert_search_pages(self, limits: tuple[int, ...]) -> None:
        write_notebook(self.path, source="# needle source 1\n# needle source 2", output="needle output 0a\nneedle output 0b\n")
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({
            "output_type": "stream", "name": "stdout", "text": "unmatched\nneedle output 1\n",
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        expected = [
            (None, 1, "# needle source 1"),
            (None, 2, "# needle source 2"),
            (0, 1, "needle output 0a"),
            (0, 2, "needle output 0b"),
            (1, 2, "needle output 1"),
        ]

        async with Client(mcp) as client:
            offset = 0
            for limit in limits:
                result = await client.call_tool("search_cells", {
                    "path": str(self.path), "query": "needle", "search_outputs": True, "limit": limit, "offset": offset,
                })
                assert result.structured_content is not None
                page = result.structured_content
                matches = page["matches"]
                end = offset + limit
                self.assertEqual(
                    [(match["output_index"], match["line_number"], match["line"]) for match in matches],
                    expected[offset:end],
                )
                self.assertTrue(all(match["cell_id"] == "existing" and match["index"] == 0 for match in matches))
                self.assertIs(page["truncated"], end < len(expected))
                self.assertEqual(page["next_offset"], end if end < len(expected) else None)
                offset = page["next_offset"]
            self.assertIsNone(offset)
