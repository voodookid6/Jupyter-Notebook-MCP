import asyncio
import json
import sys
from base64 import b64decode
from dataclasses import asdict

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from mcp.types import AudioContent, ImageContent, TextContent

from jupyter_notebook_mcp.notebook_data.file_store import (
    CellReference,
    CellVersion,
)
from jupyter_notebook_mcp.server import mcp
from jupyter_notebook_mcp.tools.file_tools import (
    EditedCell,
    MovedCell,
)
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

    async def test_create_notebook_reports_missing_parent_directory(self) -> None:
        parent = self.directory / "missing directory"
        async with Client(mcp) as client:
            rejected = await client.call_tool(
                "create_notebook", {"path": str(parent / "new notebook.ipynb")}, raise_on_error=False,
            )

        self.assertTrue(rejected.is_error)
        [error] = rejected.content
        assert isinstance(error, TextContent)
        self.assertEqual(
            error.text,
            f"Notebook parent directory does not exist: {parent}. "
            "Create it first or choose a path in an existing directory.",
        )
        self.assertFalse(parent.exists())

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

    async def test_execution_lock_rejects_source_changes_and_index_shifts_until_unlocked(self) -> None:
        write_notebook(self.path, source="print(1)\n# setup arg")
        path = {"path": str(self.path)}
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp", "--require-notebook-key"], keep_alive=False)
        async with Client(transport) as client:
            overview = await client.call_tool("notebook_overview", {**path, "index": 0})
            assert overview.structured_content is not None
            keyed = {**path, "notebook_key": overview.structured_content["notebook_key"]}
            self.assertIsNone(overview.structured_content["cell_header"])
            prior_cell = await call_cell(client, "read_cell", self.path, index=0)
            previous = {"cell_id": prior_cell.cell_id, "content_hash": prior_cell.content_hash}
            lock_tool = "lock_cell_to_allow_hashless_execution"
            with self.assertRaisesRegex(ToolError, "Start the cell with a purpose comment"):
                await client.call_tool(lock_tool, {
                    **keyed, "cell_header": {"cell_id": prior_cell.cell_id, "comment": "# setup arg"},
                    "content_hash": prior_cell.content_hash,
                })

            source = "# validation\nprint(42)"
            added = await client.call_tool("add_cell", {**keyed, "source": source})
            assert added.structured_content is not None
            overview = await client.call_tool("notebook_overview", {**path, "cell_id": added.structured_content["cell_id"]})
            assert overview.structured_content is not None
            header = overview.structured_content["cell_header"]
            self.assertEqual(header, {
                "cell_id": added.structured_content["cell_id"], "comment": "# validation",
            })
            cell_id = header["cell_id"]
            target = {"cell_id": cell_id, "content_hash": added.structured_content["content_hash"]}
            lock_args = {**keyed, "cell_header": header, "content_hash": target["content_hash"]}

            for args, reason in (
                ({**lock_args, "content_hash": "stale"}, "Cell version mismatch"),
                ({**lock_args, "cell_header": {**header, "comment": "# forged purpose"}}, "purpose comment does not match"),
                ({**keyed, "cell_header": header}, "content_hash"),
            ):
                with self.assertRaisesRegex(ToolError, reason):
                    await client.call_tool(lock_tool, args)
            await client.call_tool("add_cell", {**keyed, "index": 0, "source": "# moves the cell before locking"})
            locked_index = 2
            notebook = json.loads(self.path.read_bytes())
            notebook["cells"][locked_index]["metadata"]["tags"] = ["keep"]
            self.path.write_text(json.dumps(notebook), encoding="utf-8")
            locked = await client.call_tool(lock_tool, lock_args)
            self.assertEqual(locked.structured_content, {
                "cell_id": cell_id, "index": locked_index, "can_execute_without_hash": True,
            })

            unchanged = await client.call_tool("edit_cell", {**keyed, **target, "source": source})
            assert unchanged.structured_content is not None
            self.assertEqual(unchanged.structured_content["diff"], "")

            before = self.path.read_bytes()
            saved = await call_cell(client, "read_cell", self.path, cell_id=cell_id)
            self.assertEqual(saved.cell["metadata"], {"tags": ["keep"]})
            batch = await client.call_tool("read_cells", {**path, "cell_ids": [cell_id]})
            assert batch.structured_content is not None
            self.assertEqual(batch.structured_content["result"][0]["cell"]["metadata"], {"tags": ["keep"]})
            self.assertEqual(self.path.read_bytes(), before)
            for name, args in (
                ("edit_cell", {**target, "source": "print('changed')"}),
                ("remove_cell", target),
                ("move_cell", {**target, "new_index": 0}),
                ("add_cell", {"index": locked_index, "source": "# shifts the locked cell"}),
                ("move_cell", {**previous, "new_index": locked_index}),
                ("remove_cells", {"targets": [previous]}),
            ):
                with self.subTest(name=name, args=args):
                    with self.assertRaisesRegex(ToolError, "unlock_cell_and_disallow_hashless_execution"):
                        await client.call_tool(name, {**keyed, **args})
                    self.assertEqual(self.path.read_bytes(), before)

            await client.call_tool("add_cell", {**keyed, "source": "# after the locked cell"})
            await client.call_tool("clear_output", {**keyed, **target})
            with self.assertRaisesRegex(ToolError, f"Retry with cell_id={cell_id!r} to run this cell"):
                await client.call_tool("execute_cell", {**keyed, "index": locked_index})

            notebook = json.loads(self.path.read_bytes())
            self.assertNotIn("jupyter_notebook_mcp_execution_locks", notebook["metadata"])
            self.assertEqual(notebook["cells"][locked_index]["metadata"]["jupyter_notebook_mcp_execution_lock"], {
                **target, "index": locked_index,
            })
            notebook["cells"][locked_index]["source"] = "# validation\nprint('changed outside MCP')"
            self.path.write_text(json.dumps(notebook), encoding="utf-8")
            overview = await client.call_tool("notebook_overview", path)
            assert overview.structured_content is not None
            self.assertEqual(overview.structured_content["cells_executable_without_hash"], [])
            current = await call_cell(client, "read_cell", self.path, cell_id=cell_id)
            self.assertNotEqual(current.content_hash, target["content_hash"])
            for name, args in (
                ("execute_cell", {"cell_id": cell_id}),
                ("execute_cell", {"cell_id": cell_id, "content_hash": current.content_hash}),
                ("execute_cells", {"targets": [{"cell_id": cell_id}]}),
                (lock_tool, {"cell_header": header, "content_hash": current.content_hash}),
            ):
                with self.subTest(tool=name, args=args):
                    with self.assertRaisesRegex(ToolError, "is stale.*read_cell.*content_hash_hint.*unlock_cell"):
                        await client.call_tool(name, {**keyed, **args})

            unlock_tool = "unlock_cell_and_disallow_hashless_execution"
            with self.assertRaisesRegex(ToolError, "Cell version mismatch"):
                await client.call_tool(unlock_tool, {**keyed, **target})
            before = self.path.read_bytes()
            for name, args in (
                ("edit_cell", {"cell_id": cell_id, "content_hash": current.content_hash, "source": "print('change')"}),
                ("add_cell", {"index": locked_index, "source": "# shifts the stale locked cell"}),
                ("remove_cell", previous),
            ):
                with self.subTest(tool=name):
                    with self.assertRaisesRegex(ToolError, unlock_tool):
                        await client.call_tool(name, {**keyed, **args})
                    self.assertEqual(self.path.read_bytes(), before)
            unlock_args = {**keyed, "index": locked_index, "content_hash": current.content_hash}
            with self.assertRaises(ToolError):
                await client.call_tool(unlock_tool, {**unlock_args, "cell_id": cell_id})
            unlocked = await client.call_tool(unlock_tool, unlock_args)
            self.assertEqual(unlocked.structured_content, {"cell_id": cell_id, "unlocked": True})
            with self.assertRaisesRegex(ToolError, "read_cell.*content_hash_hint.*of this cell.*lock_cell_to_allow_hashless_execution"):
                await client.call_tool("execute_cell", {**keyed, "cell_id": cell_id})
            await client.call_tool("remove_cell", {**keyed, **previous})
            moved = await call_cell(client, "read_cell", self.path, cell_id=cell_id)
            self.assertEqual(moved.index, locked_index - 1)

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

            cleared = await call_tool_as(
                client, "clear_output", self.path, CellReference, cell_id=original.cell_id, content_hash=original.content_hash,
            )
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(cleared, CellReference(saved.index, saved.cell_id))
            self.assertEqual(saved.cell, {**original.cell, "outputs": [], "execution_count": None})
            self.assertEqual(saved.content_hash, original.content_hash)

    async def test_clear_outputs_validates_the_batch_and_returns_cells_in_request_order(self) -> None:
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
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
            self.assertEqual(result.structured_content, {"result": [
                {"index": last.index, "cell_id": last.cell_id},
                {"index": first.index, "cell_id": first.cell_id},
            ]})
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
            empty = await client.call_tool(
                "remove_cells", {"path": str(self.path), "targets": []}, raise_on_error=False,
            )
            self.assertTrue(empty.is_error)
            self.assertEqual(self.path.read_bytes(), before)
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
