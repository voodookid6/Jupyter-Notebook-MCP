import json
from dataclasses import asdict

from fastmcp import Client
from mcp.types import TextContent

from jupyter_notebook_mcp.notebook_data.output_formatting import (
    DEFAULT_MAX_OUTPUT_CHARS,
)
from jupyter_notebook_mcp.server import mcp
from tests._support import NotebookTestCase, call_cell, output_previews, write_notebook


def serialized_size(value: object) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


class NotebookOutputRetrievalTests(NotebookTestCase):
    async def test_entirely_omitted_trailing_outputs_remain_discoverable(self) -> None:
        notebook = json.loads(self.path.read_bytes())
        outputs = notebook["cells"][0]["outputs"]
        outputs.extend([
            {"output_type": "display_data", "data": {"text/plain": "preview"}, "metadata": {}},
            {"output_type": "display_data", "data": {"text/plain": "needle a"}, "metadata": {}},
            {"output_type": "display_data", "data": {"text/plain": "needle b"}, "metadata": {}},
        ])
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        omitted_indices = [2, 3]

        async with Client(mcp) as client:
            preview = await call_cell(
                client, "read_cell", self.path, index=0, include_outputs=True,
                max_output_chars=74,
            )
            self.assertTrue(preview.outputs_truncated)
            self.assertTrue(preview.output_indices)
            self.assertTrue(set(preview.output_indices).isdisjoint(omitted_indices))
            self.assertEqual(preview.output_count, len(outputs))

            search = await client.call_tool("search_cells", {
                "path": str(self.path), "query": "needle", "search_outputs": True,
            })
            assert search.structured_content is not None
            matches = search.structured_content["matches"]
            self.assertEqual([match["output_index"] for match in matches], omitted_indices)
            for match in matches:
                output_index = match["output_index"]
                result = await client.call_tool("read_cell_output", {
                    "path": str(self.path), "cell_id": match["cell_id"], "output_index": output_index,
                })
                assert result.structured_content is not None
                self.assertEqual(result.structured_content["output"], outputs[output_index])

    async def test_image_descriptor_fits_or_is_omitted_under_tight_budgets(self) -> None:
        self.write_image_output()
        descriptor = {
            "output_type": "display_data", "data": {}, "metadata": {}, "images": [{"mime_type": "image/png"}],
        }
        async with Client(mcp) as client:
            budget = serialized_size([descriptor])
            for max_output_chars, expected, indices in (
                (budget, [descriptor], [0]),
                (budget - 1, [], []),
            ):
                with self.subTest(max_output_chars=max_output_chars):
                    result = await call_cell(
                        client, "read_cell", self.path, index=0, include_outputs=True,
                        max_output_chars=max_output_chars,
                    )
                    self.assertEqual(result.output_count, 1)
                    self.assertEqual(result.cell["outputs"], expected)
                    self.assertEqual(result.output_indices, indices)
                    self.assertIs(result.outputs_truncated, not indices)
                    self.assertLessEqual(serialized_size(result.cell["outputs"]), max_output_chars)

    async def test_image_only_output_exposes_no_further_preview_or_output_page(self) -> None:
        self.write_image_output()
        async with Client(mcp) as client:
            preview = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(preview.output_count, 1)
            self.assertEqual(preview.output_indices, [0])
            self.assertFalse(preview.outputs_truncated)
            [descriptor] = output_previews(preview)
            self.assertEqual(descriptor["images"], [{"mime_type": "image/png"}])

            result = await client.call_tool("read_cell_output", {
                "path": str(self.path), "cell_id": preview.cell_id, "output_index": 0,
            })
            assert result.structured_content is not None
            self.assertEqual(result.structured_content["output"], descriptor)
            self.assertEqual(result.structured_content["text_mime_types"], [])
            self.assertIsNone(result.structured_content["next_offset"])

    def write_image_output(self) -> None:
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"] = [{
            "output_type": "display_data", "data": {"image/png": png}, "metadata": {},
        }]
        self.path.write_text(json.dumps(notebook), encoding="utf-8")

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
            await self.assert_output_pages_reconstruct(client, text)

            error_page = await client.call_tool("read_cell_output", {
                "path": str(self.path), "cell_id": "existing", "output_index": 1, "offset": 22, "length": 5,
            })
            assert error_page.structured_content is not None
            self.assertEqual(error_page.structured_content["output"], {"output_type": "error", "text": "first"})
            self.assertEqual(error_page.structured_content["next_offset"], 27)
            args = {"path": str(self.path), "index": 0, "output_index": 0}
            for invalid in ({"offset": -1}, {"length": 0}, {"max_output_chars": 2}, {"output_index": 2}):
                with self.subTest(invalid=invalid):
                    result = await client.call_tool("read_cell_output", {**args, **invalid}, raise_on_error=False)
                    self.assertTrue(result.is_error)

        self.assertEqual(self.path.read_bytes(), before)

    async def test_read_cell_output_tells_callers_to_omit_mime_type_for_streams(self) -> None:
        args = {"path": str(self.path), "index": 0, "output_index": 0}
        async with Client(mcp) as client:
            rejected = await client.call_tool(
                "read_cell_output", {**args, "mime_type": "text/plain"}, raise_on_error=False,
            )
            self.assertTrue(rejected.is_error)
            [error] = rejected.content
            assert isinstance(error, TextContent)
            self.assertIn(
                "Output 0 is a stdout stream. Omit mime_type to read its text (received 'text/plain').",
                error.text,
            )

            page = await client.call_tool("read_cell_output", args)
            assert page.structured_content is not None
            self.assertEqual(page.structured_content["output"]["text"], "1\n")

    async def test_output_pages_reconstruct_escaped_characters(self) -> None:
        text = 'quote " backslash \\ tab \t line \n control \x01\n' * 5
        write_notebook(self.path, output=text)
        async with Client(mcp) as client:
            await self.assert_output_pages_reconstruct(client, text, max_output_chars=90)

    async def test_output_pages_reconstruct_unicode_characters(self) -> None:
        text = "שלום 日本語 😀 e\u0301 👩\u200d💻\n" * 10
        write_notebook(self.path, output=text)
        async with Client(mcp) as client:
            await self.assert_output_pages_reconstruct(client, text, max_output_chars=90)

    async def assert_output_pages_reconstruct(
        self, client: Client, text: str, *, max_output_chars: int | None = None,
    ) -> None:
        args = {"path": str(self.path), "index": 0, "output_index": 0}
        if max_output_chars is not None:
            args["max_output_chars"] = max_output_chars
        budget = DEFAULT_MAX_OUTPUT_CHARS if max_output_chars is None else max_output_chars
        chunks = []
        offset = 0
        output_hash = None
        for _ in range(len(text)):
            result = await client.call_tool("read_cell_output", {**args, "offset": offset, "output_hash": output_hash})
            assert result.structured_content is not None
            page = result.structured_content
            self.assertEqual((page["index"], page["cell_id"], page["output_index"]), (0, "existing", 0))
            self.assertEqual(page["offset"], offset)
            if output_hash is None:
                output_hash = page["output_hash"]
                self.assertIsInstance(output_hash, str)
            self.assertEqual(page["output_hash"], output_hash)
            chunk = page["output"]["text"]
            self.assertTrue(chunk)
            self.assertLessEqual(serialized_size(page["output"]), budget)
            chunks.append(chunk)
            offset += len(chunk)
            self.assertEqual(page["next_offset"], offset if offset < len(text) else None)
            if page["next_offset"] is None:
                self.assertGreater(len(chunks), 1)
                self.assertEqual("".join(chunks), text)
                return
        self.fail("Output pagination never returned a final page")

    async def test_search_match_in_json_only_output_can_be_retrieved(self) -> None:
        mime_type = "application/json"
        payload = {"message": "JSON-only needle", "values": [1, {"nested": True}]}
        notebook = json.loads(self.path.read_bytes())
        notebook["cells"][0]["outputs"].append({
            "output_type": "display_data", "data": {mime_type: payload}, "metadata": {},
        })
        self.path.write_text(json.dumps(notebook), encoding="utf-8")

        async with Client(mcp) as client:
            search = await client.call_tool("search_cells", {
                "path": str(self.path), "query": payload["message"], "search_outputs": True,
            })
            assert search.structured_content is not None
            [match] = search.structured_content["matches"]
            self.assertEqual(match["output_index"], 1)
            self.assertEqual(match["mime_type"], mime_type)
            result = await client.call_tool("read_cell_output", {
                "path": str(self.path), "cell_id": match["cell_id"], "output_index": match["output_index"],
                "mime_type": match["mime_type"],
            })
            assert result.structured_content is not None
            data = result.structured_content["output"]["data"]
            self.assertEqual(set(data), {mime_type})
            self.assertEqual(json.loads(data[mime_type]), payload)
            self.assertIsNone(result.structured_content["next_offset"])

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
