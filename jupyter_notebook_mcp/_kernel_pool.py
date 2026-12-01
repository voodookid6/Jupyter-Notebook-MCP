import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import isfinite
from os import getenv
from pathlib import Path
from subprocess import DEVNULL
from sys import executable
from typing import Protocol, cast

from anyio import CancelScope
from fastmcp.server.lifespan import lifespan
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager, NoSuchKernel
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbformat import NotebookNode

_logger = logging.getLogger(__name__)
_PYTHON_SETTING = "JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE"


class _KernelManager(Protocol):
    async def is_alive(self) -> bool: ...
    async def interrupt_kernel(self) -> None: ...
    async def shutdown_kernel(self, *, now: bool) -> None: ...
    async def cleanup_resources(self) -> None: ...


class _PythonKernelSpecManager(KernelSpecManager):
    def __init__(self, python_executable: Path) -> None:
        super().__init__()
        self._spec = KernelSpec(
            argv=[str(python_executable), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="Python",
            language="python",
        )

    def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
        return self._spec


def _python_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError("python_executable must be an absolute path to a Python executable on the server")
    # A virtual environment's executable can be a symlink to its base Python.
    return path


def _make_manager(notebook: NotebookNode, python_path: Path | None) -> tuple[AsyncKernelManager, Path]:
    if python_path is not None:
        manager = AsyncKernelManager(kernel_name="python3", kernel_spec_manager=_PythonKernelSpecManager(python_path))
        return manager, python_path

    metadata = cast(dict[str, object], notebook["metadata"])
    kernelspec = metadata.get("kernelspec")
    name = cast(dict[str, object], kernelspec).get("name") if isinstance(kernelspec, dict) else None
    if isinstance(name, str) and name:
        manager = AsyncKernelManager(kernel_name=name)
        try:
            spec = manager.kernel_spec
        except NoSuchKernel:
            spec = None
        if spec is not None and spec.argv:
            launcher = Path(spec.argv[0])
            if launcher.is_absolute():
                server_python = Path(executable)
                same_directory = launcher.parent.resolve() == server_python.parent.resolve()
                if not same_directory or launcher.resolve() != server_python.resolve():
                    return manager, launcher
    raise ValueError(
        f"Set python_executable or {_PYTHON_SETTING}, or select a registered notebook "
        "kernel with an absolute executable outside the MCP server environment."
    )


class _NotebookClient(NotebookClient):
    def __init__(self, notebook: NotebookNode, manager: AsyncKernelManager) -> None:
        super().__init__(
            notebook,
            km=manager,
            allow_errors=True,
            record_timing=False,
            on_cell_execute=self._clear_replaced_displays,
        )

    def _clear_replaced_displays(self, *, cell_index: int, **_: object) -> None:
        # NBClient replaces the cell's outputs after this hook.
        self.clear_display_id_mapping(cell_index)

    def use_notebook(self, notebook: NotebookNode) -> None:
        if self.nb is notebook:
            return

        previous_cells = cast(list[NotebookNode], self.nb["cells"])
        current_cells = cast(list[NotebookNode], notebook["cells"])
        positions = {cast(str, cell["id"]): index for index, cell in enumerate(current_cells)}
        display_maps = cast(dict[str, dict[int, list[int]]], self._display_id_map)
        # Display references use positional indices. Keep them attached to the same saved outputs.
        for display_id, cell_map in tuple(display_maps.items()):
            updated: dict[int, list[int]] = {}
            for old_index, output_indices in cell_map.items():
                previous = previous_cells[old_index]
                new_index = positions.get(cast(str, previous["id"]))
                if output_indices and new_index is not None:
                    old_outputs = previous.get("outputs")
                    if old_outputs == current_cells[new_index].get("outputs"):
                        updated[new_index] = output_indices
            if updated:
                display_maps[display_id] = updated
            else:
                del display_maps[display_id]
        self.nb = notebook


@dataclass
class _Kernel:
    manager: _KernelManager
    client: _NotebookClient
    executable: Path
    idle_task: asyncio.Task[None] | None = None
    shutdown_task: asyncio.Task[None] | None = None


class KernelPool:
    """Manage notebook kernels on the MCP server's event loop."""

    def __init__(self, idle_tasks: asyncio.TaskGroup) -> None:
        setting = "JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS"
        self._idle_timeout = float(getenv(setting, "1800"))
        if not isfinite(self._idle_timeout) or self._idle_timeout <= 0:
            raise ValueError(f"{setting} must be a positive number of seconds")
        self._kernels: dict[Path, _Kernel] = {}
        self._idle_tasks = idle_tasks

    async def _get_or_start(
        self, path: Path, notebook: NotebookNode, python_executable: str | None
    ) -> tuple[_Kernel, bool]:
        requested = _python_path(python_executable) if python_executable is not None else None
        kernel = self._kernels.get(path)
        if kernel is not None:
            if kernel.shutdown_task is None:
                if requested is not None and requested != kernel.executable:
                    raise ValueError("Stop the notebook's kernel before changing python_executable")
                self._cancel_idle(kernel)
                if await kernel.manager.is_alive() and kernel.shutdown_task is None:
                    return kernel, False
            await self.stop(path)

        configured = getenv(_PYTHON_SETTING)
        if requested is None and configured:
            requested = _python_path(configured)
        manager, launcher = _make_manager(notebook, requested)
        client = _NotebookClient(notebook, manager)
        kernel = _Kernel(cast(_KernelManager, manager), client, launcher)
        self._kernels[path] = kernel
        try:
            await client.async_start_new_kernel(cwd=str(path.parent), stdout=DEVNULL, stderr=DEVNULL)
            await client.async_start_new_kernel_client()
        except BaseException:
            await self._stop_after_failure(path)
            raise
        return kernel, True

    @asynccontextmanager
    async def use_kernel(
        self, path: Path, notebook: NotebookNode, python_executable: str | None = None
    ) -> AsyncGenerator[tuple[_NotebookClient, bool], None]:
        """Provide a live kernel with its idle timer paused while it is in use."""
        kernel, started = await self._get_or_start(path, notebook, python_executable)
        try:
            yield kernel.client, started
        except BaseException:
            await self._stop_after_failure(path)
            raise
        else:
            kernel.idle_task = self._idle_tasks.create_task(self._expire(path, kernel))

    async def _stop_after_failure(self, path: Path) -> None:
        try:
            await self.stop(path)
        except (Exception, asyncio.CancelledError):
            _logger.exception("Failed to clean up kernel for %s", path)

    async def stop(self, path: Path) -> bool:
        kernel = self._kernels.get(path)
        if kernel is None:
            return False
        task = kernel.shutdown_task
        if task is None or task.done():
            self._cancel_idle(kernel)
            task = asyncio.create_task(self._shutdown(path, kernel))
            kernel.shutdown_task = task
        await self._wait_for_cleanup(task)
        return True

    async def _shutdown(self, path: Path, kernel: _Kernel) -> None:
        client = kernel.client.kc
        if client is not None:
            client.stop_channels()
        if await kernel.manager.is_alive():
            await kernel.manager.shutdown_kernel(now=True)
        else:
            await kernel.manager.cleanup_resources()
        del self._kernels[path]

    @staticmethod
    async def _wait_for_cleanup(task: asyncio.Task[None]) -> None:
        cancellation = None
        # Shield both AnyIO cancel scopes and direct asyncio task cancellation.
        with CancelScope(shield=True):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as error:
                    cancellation = error
                except Exception:
                    break
        if cancellation is not None:
            if not task.cancelled() and (error := task.exception()) is not None:
                _logger.error("Kernel cleanup failed during cancellation", exc_info=error)
            raise cancellation
        task.result()

    async def interrupt(self, path: Path) -> bool:
        """Interrupt the notebook's running kernel without stopping it.

        Sends an interrupt through the kernel manager so nbclient records the
        interruption as a cell error. Returns true if a kernel was interrupted,
        false if none is running.
        """
        kernel = self._kernels.get(path)
        if kernel is None or kernel.shutdown_task is not None:
            return False
        if not await kernel.manager.is_alive() or kernel.shutdown_task is not None:
            return False
        await kernel.manager.interrupt_kernel()
        return True

    async def close(self) -> None:
        await self._wait_for_cleanup(asyncio.create_task(self._close_kernels()))

    async def _close_kernels(self) -> None:
        results = await asyncio.gather(
            *(self.stop(path) for path in tuple(self._kernels)), return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise BaseExceptionGroup("Failed to clean up kernels", errors)

    def _cancel_idle(self, kernel: _Kernel) -> None:
        if kernel.idle_task is not None:
            kernel.idle_task.cancel()
            kernel.idle_task = None

    async def _expire(self, path: Path, kernel: _Kernel) -> None:
        await asyncio.sleep(self._idle_timeout)
        if self._kernels.get(path) is kernel:
            kernel.idle_task = None
            try:
                await self.stop(path)
            except Exception:
                _logger.exception("Failed to shut down idle kernel for %s", path)


@lifespan
async def kernel_lifespan(_server: object) -> AsyncGenerator[dict[str, KernelPool], None]:
    async with asyncio.TaskGroup() as idle_tasks:
        pool = KernelPool(idle_tasks)
        try:
            yield {"kernels": pool}
        finally:
            await pool.close()
