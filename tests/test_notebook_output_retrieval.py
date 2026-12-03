import json

from fastmcp import Client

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
