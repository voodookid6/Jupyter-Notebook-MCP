import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from unittest import IsolatedAsyncioTestCase
from urllib.parse import quote

from fastmcp import Client
from fastmcp.client.transports import ClientTransport, StdioTransport
from mcp.types import TextResourceContents

from jupyter_notebook_mcp.notebook_cells import CellResult
from jupyter_notebook_mcp.server import mcp

Transport = TypeVar("Transport", bound=ClientTransport)


def write_notebook(
    path: Path,
    *,
    source: str = "print(1)",
    output: str = "1\n",
    execution_count: int = 1,
    legacy: bool = False,
) -> None:
    cell: dict[str, object] = {
        "cell_type": "code",
        "execution_count": execution_count,
        "metadata": {"tags": [f"run-{execution_count}"]},
        "outputs": [{"output_type": "stream", "name": "stdout", "text": output}],
        "source": source,
    }
    if not legacy:
        cell["id"] = "existing"
    path.write_text(
        json.dumps({"nbformat": 4, "nbformat_minor": 4 if legacy else 5, "metadata": {}, "cells": [cell]}),
        encoding="utf-8",
    )


async def call_cell(client: Client[Transport], name: str, path: Path, **args: str | int | bool) -> CellResult:
    result = await client.call_tool(name, {"path": str(path), **args})
    assert result.structured_content is not None
    return CellResult(**result.structured_content)


class NotebookMCPTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "my notebook #.ipynb"
        write_notebook(self.path)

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
        self.assertEqual(
            with_outputs.cell["outputs"],
            [{"output_type": "stream", "name": "stdout", "text": "1\n"}],
        )
        self.assertEqual(default.content_hash, with_outputs.content_hash)
        self.assertEqual(self.path.read_bytes(), before)

    async def test_add_inserts_before_an_anchor_or_appends(self) -> None:
        async with Client(mcp) as client:
            inserted = await call_cell(
                client, "add_cell", self.path, cell_id="existing", cell_type="markdown", source="# Title"
            )
            appended = await call_cell(client, "add_cell", self.path, cell_type="raw", source="raw text")
            original = await call_cell(client, "read_cell", self.path, index=1)
            saved = await call_cell(client, "read_cell", self.path, cell_id=inserted.cell_id)

        self.assertEqual((inserted.index, inserted.cell_type), (0, "markdown"))
        self.assertEqual((original.index, original.cell_id), (1, "existing"))
        self.assertEqual((appended.index, appended.cell_type), (2, "raw"))
        self.assertEqual(saved, inserted)

    async def test_read_cells_preserves_request_order_and_filters_outputs(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            appended = await call_cell(client, "add_cell", self.path, source="# End", cell_type="markdown")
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

            edited = await call_cell(
                editor, "edit_cell", self.path, cell_id=original.cell_id,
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

    async def test_remove_requires_a_current_hash_and_persists_by_id_and_index(self) -> None:
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            appended = await call_cell(client, "add_cell", self.path, source="print(3)")
            edited = await call_cell(
                client, "edit_cell", self.path, cell_id=original.cell_id,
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
            middle = await call_cell(client, "add_cell", self.path, source="keep")
            last = await call_cell(client, "add_cell", self.path, source="remove")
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
            await call_cell(
                client, "edit_cell", self.path, cell_id=original.cell_id,
                source="legacy edit", content_hash=original.content_hash,
            )
        self.assertRegex(self.path.read_text(encoding="utf-8"), rf'"id"\s*:\s*"{original.cell_id}"')

    async def test_stdio_resources_include_the_notebook_path(self) -> None:
        other = self.directory / "another notebook %.ipynb"
        write_notebook(other, source="print(2)")
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp"],
            keep_alive=False, log_file=self.directory / "server.log",
        )

        async with Client(transport) as client:
            tools = await client.list_tools()
            self.assertEqual(
                {tool.name for tool in tools},
                {"read_cell", "read_cells", "add_cell", "edit_cell", "remove_cell", "remove_cells"},
            )
            templates = await client.list_resource_templates()
            self.assertEqual(
                [item.uri_template for item in templates], ["notebook://notebooks/{path}/cells/{cell_id}"]
            )
            for path in (self.path, other):
                expected = await call_cell(client, "read_cell", path, cell_id="existing")
                uri = f"notebook://notebooks/{quote(str(path.resolve()), safe='')}/cells/existing"
                self.assertEqual(expected.uri, uri)
                [resource] = await client.read_resource(uri)
                assert isinstance(resource, TextResourceContents)
                self.assertEqual(resource.mime_type, "application/json")
                self.assertEqual(json.loads(resource.text), asdict(expected))
