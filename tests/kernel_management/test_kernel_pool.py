import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from anyio import CancelScope
from fastmcp.exceptions import ToolError
from nbformat import NotebookNode

from jupyter_notebook_mcp.kernel_management.kernel_pool import KernelPool
from jupyter_notebook_mcp.kernel_management.kernel_specs import with_notebook_venv_hint


def test_notebook_venv_search_stops_at_git_boundary_or_eighth_parent() -> None:
    python_path = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    message = "No kernel selected."
    with TemporaryDirectory() as temporary_directory:
        outside = Path(temporary_directory)
        repository = outside / "project"
        notebook = repository.joinpath(*(["nested"] * 8), "test.ipynb")
        notebook.parent.mkdir(parents=True)
        outside_python = outside / ".venv" / python_path
        outside_python.parent.mkdir(parents=True)
        outside_python.touch()
        assert with_notebook_venv_hint(notebook, message) == message

        (repository / ".git").mkdir()
        repository_python = repository / "venv" / python_path
        repository_python.parent.mkdir(parents=True)
        repository_python.touch()
        assert f'python_executable set to "{repository_python}"' in with_notebook_venv_hint(notebook, message)

        (notebook.parents[4] / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
        assert with_notebook_venv_hint(notebook, message) == message


class KernelCleanupTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.path = Path("test.ipynb")
        self.notebook = NotebookNode()
        self.manager = Mock(
            is_alive=AsyncMock(return_value=True),
            shutdown_kernel=AsyncMock(),
            interrupt_kernel=AsyncMock(),
        )
        self.client = Mock(
            async_start_new_kernel=AsyncMock(),
            async_start_new_kernel_client=AsyncMock(),
        )
        self.make_manager = self.enterContext(patch(
            "jupyter_notebook_mcp.kernel_management.kernel_pool.make_kernel_manager",
            return_value=self.manager,
        ))
        self.enterContext(patch(
            "jupyter_notebook_mcp.kernel_management.kernel_pool.NotebookKernelClient",
            return_value=self.client,
        ))

    def test_kernel_limit_requires_a_positive_integer(self) -> None:
        for value in ("", "0", "-1", "1.5", "unlimited"):
            with (
                self.subTest(value=value),
                patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_MAX_KERNELS": value}),
                self.assertRaisesRegex(ValueError, "JUPYTER_NOTEBOOK_MCP_MAX_KERNELS must be a positive integer"),
            ):
                KernelPool(asyncio.TaskGroup())

    async def test_default_kernel_limit_is_twenty(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("JUPYTER_NOTEBOOK_MCP_MAX_KERNELS", None)
            async with asyncio.TaskGroup() as tasks:
                pool = KernelPool(tasks)
                try:
                    for index in range(20):
                        async with pool.use_kernel(Path(f"notebook-{index}.ipynb"), self.notebook):
                            pass
                    with self.assertRaisesRegex(ToolError, r"Kernel limit reached \(20\)"):
                        async with pool.use_kernel(self.path, self.notebook):
                            self.fail("The 21st kernel should exceed the default limit")
                finally:
                    await pool.close()

    async def test_kernel_limit_counts_startup_and_shutdown_and_allows_reuse(self) -> None:
        other = Path("other.ipynb")
        starting = asyncio.Event()
        finish_start = asyncio.Event()
        stopping = asyncio.Event()
        finish_stop = asyncio.Event()

        async def start(**_: object) -> None:
            starting.set()
            await finish_start.wait()

        async def shutdown(*, now: bool) -> None:
            stopping.set()
            await finish_stop.wait()

        self.client.async_start_new_kernel.side_effect = start
        self.manager.shutdown_kernel.side_effect = shutdown
        with patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_MAX_KERNELS": "1"}):
            async with asyncio.TaskGroup() as tasks:
                pool = KernelPool(tasks)

                async def use(path: Path) -> bool:
                    async with pool.use_kernel(path, self.notebook) as (_, fresh):
                        return fresh

                try:
                    startup = tasks.create_task(use(self.path))
                    await asyncio.wait_for(starting.wait(), timeout=5)
                    with self.assertRaisesRegex(ToolError, r"Kernel limit reached \(1\).+stop_kernel"):
                        await use(other)
                    finish_start.set()
                    self.assertTrue(await startup)
                    self.assertFalse(await use(self.path))

                    shutdown_task = tasks.create_task(pool.stop(self.path))
                    await asyncio.wait_for(stopping.wait(), timeout=5)
                    with self.assertRaisesRegex(ToolError, r"Kernel limit reached \(1\)"):
                        await use(other)
                    self.make_manager.assert_called_once()
                    finish_stop.set()
                    self.assertTrue(await shutdown_task)
                    self.assertTrue(await use(other))
                finally:
                    finish_start.set()
                    finish_stop.set()
                    await pool.close()

    async def test_failed_shutdown_is_retried_before_starting_a_new_kernel(self) -> None:
        self.manager.shutdown_kernel.side_effect = [RuntimeError("shutdown failed"), None, None]
        async with asyncio.TaskGroup() as tasks:
            pool = KernelPool(tasks)
            try:
                async with pool.use_kernel(self.path, self.notebook):
                    pass
                with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                    await pool.stop(self.path)
                self.assertEqual(await pool.interrupt(self.path), {
                    "interrupted": False, "hint": "The kernel is shutting down or awaiting shutdown cleanup.",
                })
                self.manager.interrupt_kernel.assert_not_awaited()
                async with pool.use_kernel(self.path, self.notebook) as (_, fresh):
                    self.assertTrue(fresh)
                self.assertEqual(self.manager.shutdown_kernel.await_count, 2)
                self.assertEqual(self.client.async_start_new_kernel.await_count, 2)
            finally:
                await pool.close()

    async def test_kernel_start_retries_tcp_port_collisions(self) -> None:
        managers = [
            Mock(is_alive=AsyncMock(return_value=True), shutdown_kernel=AsyncMock()),
            Mock(is_alive=AsyncMock(return_value=True), shutdown_kernel=AsyncMock()),
        ]
        clients = [
            Mock(
                kc=None,
                async_start_new_kernel=AsyncMock(),
                async_start_new_kernel_client=AsyncMock(side_effect=RuntimeError("kernel died")),
            ),
            Mock(
                kc=None,
                async_start_new_kernel=AsyncMock(),
                async_start_new_kernel_client=AsyncMock(),
            ),
        ]
        stderr = [
            Mock(
                open=AsyncMock(side_effect=lambda: os.open(os.devnull, os.O_WRONLY)),
                diagnostic=Mock(return_value="zmq.error.ZMQError: Address already in use"),
                close=AsyncMock(),
            ),
            Mock(
                open=AsyncMock(side_effect=lambda: os.open(os.devnull, os.O_WRONLY)),
                diagnostic=Mock(return_value=""),
                close=AsyncMock(),
            ),
        ]
        self.make_manager.side_effect = managers
        with (
            patch("jupyter_notebook_mcp.kernel_management.kernel_pool.NotebookKernelClient", side_effect=clients),
            patch("jupyter_notebook_mcp.kernel_management.kernel_pool.KernelStderr", side_effect=stderr),
        ):
            async with asyncio.TaskGroup() as tasks:
                pool = KernelPool(tasks)
                try:
                    async with pool.use_kernel(self.path, self.notebook) as (_, fresh):
                        self.assertTrue(fresh)
                    self.assertEqual(self.make_manager.call_count, 2)
                    managers[0].shutdown_kernel.assert_awaited_once_with(now=True)
                    clients[1].async_start_new_kernel_client.assert_awaited_once()
                finally:
                    await pool.close()

    async def test_port_collision_with_failed_cleanup_leaves_kernel_tracked(self) -> None:
        startup_error = RuntimeError("kernel died during startup")
        self.client.async_start_new_kernel_client.side_effect = startup_error
        self.manager.shutdown_kernel.side_effect = [RuntimeError("shutdown failed"), None]
        stderr = Mock(
            open=AsyncMock(side_effect=lambda: os.open(os.devnull, os.O_WRONLY)),
            diagnostic=Mock(return_value="zmq.error.ZMQError: Address already in use"),
            close=AsyncMock(),
        )
        with patch("jupyter_notebook_mcp.kernel_management.kernel_pool.KernelStderr", return_value=stderr):
            async with asyncio.TaskGroup() as tasks:
                pool = KernelPool(tasks)
                try:
                    with self.assertLogs("jupyter_notebook_mcp.kernel_management.kernel_pool", level="ERROR"):
                        with self.assertRaisesRegex(RuntimeError, "Failed to clean up the previous kernel") as raised:
                            async with pool.use_kernel(self.path, self.notebook):
                                self.fail("A port collision should prevent this kernel from being used")

                    self.assertIs(raised.exception.__cause__, startup_error)
                    self.make_manager.assert_called_once()
                    self.manager.shutdown_kernel.assert_awaited_once_with(now=True)
                    stderr.close.assert_not_awaited()

                    self.assertTrue(await pool.stop(self.path))
                    self.assertEqual(self.manager.shutdown_kernel.await_count, 2)
                    stderr.close.assert_awaited_once()
                    self.assertFalse(await pool.stop(self.path))
                finally:
                    await pool.close()

    async def test_cancelled_stop_finishes_shutdown_and_close_joins_it(self) -> None:
        started = asyncio.Event()
        finish = asyncio.Event()

        async def shutdown(*, now: bool) -> None:
            started.set()
            await finish.wait()

        self.manager.shutdown_kernel.side_effect = shutdown
        async with asyncio.TaskGroup() as tasks:
            pool = KernelPool(tasks)
            async with pool.use_kernel(self.path, self.notebook):
                pass
            stop = asyncio.create_task(pool.stop(self.path))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                stop.cancel()
                close = tasks.create_task(pool.close())
                await asyncio.sleep(0)
                stop.cancel()
                await asyncio.sleep(0)
                self.assertFalse(stop.done())
                self.assertFalse(close.done())
            finally:
                finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await stop
            self.assertIsNone(await close)
            self.assertFalse(await pool.stop(self.path))
            self.manager.shutdown_kernel.assert_awaited_once_with(now=True)

    async def test_shutdown_completes_in_a_cancelled_anyio_scope(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            pool = KernelPool(tasks)
            async with pool.use_kernel(self.path, self.notebook):
                pass
            with CancelScope() as scope:
                scope.cancel()
                self.assertTrue(await pool.stop(self.path))
            self.manager.shutdown_kernel.assert_awaited_once_with(now=True)
            self.assertFalse(await pool.stop(self.path))

    async def test_idle_kernel_expires_after_an_interrupted_acquisition(self) -> None:
        for interruption in ("error", "cancellation"):
            with self.subTest(interruption=interruption):
                checking = asyncio.Event()
                shut_down = asyncio.Event()

                async def check_liveness() -> bool:
                    self.manager.is_alive.side_effect = None
                    checking.set()
                    if interruption == "error":
                        raise RuntimeError("liveness check failed")
                    await asyncio.Future()
                    return True

                async def shutdown(*, now: bool) -> None:
                    shut_down.set()

                self.manager.shutdown_kernel.side_effect = shutdown
                with patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.1"}):
                    async with asyncio.TaskGroup() as tasks:
                        pool = KernelPool(tasks)

                        async def acquire() -> None:
                            async with pool.use_kernel(self.path, self.notebook):
                                self.fail("Acquisition should have been interrupted")

                        try:
                            async with pool.use_kernel(self.path, self.notebook):
                                pass
                            self.manager.is_alive.side_effect = check_liveness
                            if interruption == "error":
                                with self.assertRaisesRegex(RuntimeError, "liveness check failed"):
                                    await acquire()
                            else:
                                acquisition = tasks.create_task(acquire())
                                await asyncio.wait_for(checking.wait(), timeout=5)
                                acquisition.cancel()
                                with self.assertRaises(asyncio.CancelledError):
                                    await acquisition

                            await asyncio.wait_for(shut_down.wait(), timeout=5)
                            while await asyncio.wait_for(pool.stop(self.path), timeout=5):
                                pass
                            self.assertFalse(await pool.stop(self.path))
                        finally:
                            await pool.close()

    async def test_idle_shutdown_retries_after_liveness_or_shutdown_failures(self) -> None:
        for stage in ("liveness", "shutdown", "shutdown cancellation"):
            with self.subTest(stage=stage):
                shut_down = asyncio.Event()
                self.manager.shutdown_kernel.reset_mock()
                self.manager.is_alive.reset_mock()
                if stage == "liveness":
                    self.manager.is_alive.side_effect = [OSError("poll failed"), OSError("poll failed"), True]

                async def shutdown(*, now: bool) -> None:
                    if self.manager.shutdown_kernel.await_count < 3:
                        if stage == "shutdown":
                            raise OSError("shutdown failed")
                        if stage == "shutdown cancellation":
                            raise asyncio.CancelledError
                    shut_down.set()

                self.manager.shutdown_kernel.side_effect = shutdown
                with (
                    patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.01"}),
                    patch("jupyter_notebook_mcp.kernel_management.kernel_pool._IDLE_SHUTDOWN_RETRY_SECONDS", 0.01),
                    self.assertLogs("jupyter_notebook_mcp.kernel_management.kernel_pool", level="ERROR") as logs,
                ):
                    async with asyncio.TaskGroup() as tasks:
                        pool = KernelPool(tasks)
                        try:
                            async with pool.use_kernel(self.path, self.notebook):
                                pass
                            await asyncio.wait_for(shut_down.wait(), timeout=5)
                            while await asyncio.wait_for(pool.stop(self.path), timeout=5):
                                pass
                            self.assertFalse(await pool.stop(self.path))
                        finally:
                            self.manager.is_alive.side_effect = None
                            self.manager.shutdown_kernel.side_effect = None
                            await pool.close()
                self.assertEqual(self.manager.is_alive.await_count, 3)
                self.assertEqual(len(logs.records), 2)

    async def test_close_cancels_a_pending_idle_shutdown_retry(self) -> None:
        retry_scheduled = asyncio.Event()
        self.manager.shutdown_kernel.side_effect = [OSError("shutdown failed"), None]
        with (
            patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.01"}),
            patch("jupyter_notebook_mcp.kernel_management.kernel_pool._IDLE_SHUTDOWN_RETRY_SECONDS", 60.0),
            patch("jupyter_notebook_mcp.kernel_management.kernel_pool._logger.exception", side_effect=lambda *args: retry_scheduled.set()),
        ):
            async with asyncio.timeout(5):
                async with asyncio.TaskGroup() as tasks:
                    pool = KernelPool(tasks)
                    async with pool.use_kernel(self.path, self.notebook):
                        pass
                    await retry_scheduled.wait()
                    await pool.close()
                    self.assertFalse(await pool.stop(self.path))
        self.assertEqual(self.manager.shutdown_kernel.await_count, 2)

    async def test_cleanup_failure_preserves_the_startup_or_execution_error(self) -> None:
        for stage in ("startup", "execution"):
            with self.subTest(stage=stage):
                original_error = ValueError(stage)
                self.client.async_start_new_kernel_client.side_effect = (
                    original_error if stage == "startup" else None
                )
                self.manager.shutdown_kernel.reset_mock()
                self.manager.shutdown_kernel.side_effect = [RuntimeError("shutdown failed"), None]
                async with asyncio.TaskGroup() as tasks:
                    pool = KernelPool(tasks)
                    try:
                        with self.assertLogs("jupyter_notebook_mcp.kernel_management.kernel_pool", level="ERROR"):
                            with self.assertRaises(ValueError) as caught:
                                async with pool.use_kernel(self.path, self.notebook):
                                    raise original_error
                        self.assertIs(caught.exception, original_error)
                    finally:
                        await pool.close()
                    self.assertEqual(self.manager.shutdown_kernel.await_count, 2)
