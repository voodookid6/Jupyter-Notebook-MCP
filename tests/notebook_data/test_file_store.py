import asyncio
import json
from os import utime
from threading import Event
from unittest.mock import patch

from fastmcp import Client
from mcp.types import TextContent
from nbformat import NotebookNode

from jupyter_notebook_mcp.notebook_data.file_store import (
    CellTarget,
    NotebookWriter,
    create_notebook_file,
    notebook_format,
    notebook_lock,
    open_notebook_for_execution,
)
from jupyter_notebook_mcp.server import mcp
from jupyter_notebook_mcp.tools.file_tools import EditedCell, clear_output, read_cell
from tests._support import (
    NotebookTestCase,
    call_cell,
    call_tool_as,
    hash_from_hint,
    write_notebook,
)


class FileStoreTests(NotebookTestCase):
    async def test_edit_preserves_notebook_when_fsync_fails(self) -> None:
        original_contents = self.path.read_bytes()
        original_paths = set(self.directory.iterdir())

        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            with patch("jupyter_notebook_mcp.notebook_data.file_store.fsync", side_effect=OSError("sync failed")) as sync:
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
                    content_hash = hash_from_hint(original)
                    if operation == "edit":
                        await clear_output(str(path), content_hash, index=0)
                    else:
                        target = CellTarget(content_hash, index=0)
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
