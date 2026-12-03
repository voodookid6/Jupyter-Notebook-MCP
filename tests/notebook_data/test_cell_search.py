import asyncio
from unittest.mock import Mock, call, patch

from fastmcp import Client
from mcp.types import TextContent

from jupyter_notebook_mcp.notebook_data import cell_search
from jupyter_notebook_mcp.notebook_data.file_store import notebook_lock
from jupyter_notebook_mcp.server import mcp
from tests._support import NotebookTestCase, call_cell, write_notebook


class CellSearchWorkerTests(NotebookTestCase):
    async def test_search_worker_only_matches_lines_after_the_checkpoint(self) -> None:
        write_notebook(self.path, source="needle first\nno hit\nneedle second\nalso no hit\nneedle third")
        checkpoint = cell_search.CellSearchMatch(0, "existing", 3, "needle second", None, False)
        pattern = Mock(wraps=cell_search.re.compile("needle"))
        with patch.object(cell_search, "re", Mock(compile=Mock(return_value=pattern))):
            page, next_match = await cell_search._search_saved_notebook(
                str(self.path), "needle", indices=None, cell_ids=None, search_outputs=False,
                limit=1, offset=1, regex=True, case_sensitive=True, resume=checkpoint,
            )

        self.assertEqual(pattern.search.call_args_list, [call("also no hit"), call("needle third")])
        self.assertEqual(page.matches, [checkpoint])
        self.assertEqual(page.next_offset, 2)
        self.assertEqual(next_match, cell_search.CellSearchMatch(0, "existing", 5, "needle third", None, False))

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
                patch.object(cell_search, "_SEARCH_TIMEOUT_SECONDS", 2),
                patch.object(cell_search, "create_subprocess_exec", side_effect=start_worker),
            ):
                async with asyncio.TaskGroup() as tasks:
                    search_task = tasks.create_task(client.call_tool(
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
                    self.assertFalse(search_task.done())

            self.assertFalse(lock.locked())
            self.assertEqual(same_notebook.result().cell_id, "existing")
            result = search_task.result()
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
            for safe_path, expected_options in ((False, ("-m",)), (True, ("-P", "-m"))):
                with (
                    self.subTest(safe_path=safe_path),
                    patch.object(cell_search, "flags", Mock(safe_path=safe_path)),
                    patch.object(cell_search, "create_subprocess_exec", side_effect=fail_worker) as spawn,
                ):
                    result = await client.call_tool(
                        "search_cells", {"path": str(self.path), "query": "print"}, raise_on_error=False,
                    )

                    spawn.assert_awaited_once()
                    assert spawn.await_args is not None
                    self.assertEqual(spawn.await_args.args[1:-1], expected_options)
                    self.assertTrue(result.is_error)
                    [error] = result.content
                    assert isinstance(error, TextContent)
                    self.assertIn("exit code 7", error.text)
                    self.assertIn("search worker diagnostic", error.text)
