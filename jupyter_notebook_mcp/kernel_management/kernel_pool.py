import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from math import isfinite
from os import close, getenv
from pathlib import Path
from subprocess import DEVNULL

from fastmcp.exceptions import ToolError
from fastmcp.server.lifespan import lifespan
from jupyter_client.manager import AsyncKernelManager
from nbclient.exceptions import DeadKernelError
from nbformat import NotebookNode

from .._async_utils import wait_for_task
from .kernel_client import InterruptedKernel, NotebookKernelClient
from .kernel_specs import (
    KernelInfo,
    KernelSpecInput,
    configured_python,
    make_kernel_manager,
    parse_kernel_selection,
    validate_kernel_selection,
)
from .kernel_stderr import KernelStderr

_logger = logging.getLogger(__name__)
_MAX_KERNELS_SETTING = "JUPYTER_NOTEBOOK_MCP_MAX_KERNELS"
_MAX_KERNEL_START_RETRIES = 2
_IDLE_SHUTDOWN_RETRY_SECONDS = 1.0
_MAX_IDLE_SHUTDOWN_RETRY_SECONDS = 60.0


@dataclass
class _Kernel:
    manager: AsyncKernelManager
    client: NotebookKernelClient
    stderr: KernelStderr
    busy: bool | None = None
    idle_task: asyncio.Task[None] | None = None
    shutdown_task: asyncio.Task[None] | None = None


@dataclass(frozen=True)
class KernelStatus:
    alive: bool = field(metadata={"description": "True if the notebook's managed kernel process is alive."})
    busy: bool | None = field(metadata={"description": "Whether the server is executing cells. Null when unavailable."})


class KernelPool:
    """Manage notebook kernels on the MCP server's event loop."""

    def __init__(self, idle_tasks: asyncio.TaskGroup) -> None:
        setting = "JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS"
        self._idle_timeout = float(getenv(setting, "1800"))
        if not isfinite(self._idle_timeout) or self._idle_timeout <= 0:
            raise ValueError(f"{setting} must be a positive number of seconds")
        try:
            self._max_kernels = int(getenv(_MAX_KERNELS_SETTING, "20"))
        except ValueError as error:
            raise ValueError(f"{_MAX_KERNELS_SETTING} must be a positive integer") from error
        if self._max_kernels <= 0:
            raise ValueError(f"{_MAX_KERNELS_SETTING} must be a positive integer")
        self._kernels: dict[Path, _Kernel] = {}
        self._selections: dict[Path, Path | KernelSpecInput] = {}
        self._idle_tasks = idle_tasks

    async def set_kernel_spec(
        self, path: Path, python_executable: str | None, kernelspec: KernelSpecInput | None,
    ) -> Path | KernelInfo:
        """Record a selection while the caller holds the notebook lock."""
        selection = parse_kernel_selection(python_executable, kernelspec)

        if self._selections.get(path) != selection and (await self.status(path)).alive:
            raise ValueError("Use stop_kernel before changing the selection for a live kernel")
        result = await validate_kernel_selection(selection, path.parent)
        self._selections[path] = selection
        return result

    async def _get_or_start(self, path: Path, notebook: NotebookNode) -> tuple[_Kernel, bool]:
        kernel = self._kernels.get(path)
        if kernel is not None:
            if kernel.shutdown_task is None and await kernel.manager.is_alive() and kernel.shutdown_task is None:
                self._cancel_idle(kernel)
                return kernel, False
            await self.stop(path)

        selection = self._selections.get(path)
        if selection is None:
            selection = configured_python()
        retries = 0
        while True:
            if len(self._kernels) >= self._max_kernels:
                raise ToolError(
                    f"Kernel limit reached ({self._max_kernels}). "
                    "Use stop_kernel on another notebook to free a slot, then retry."
                )
            manager = make_kernel_manager(path, notebook, selection)
            client = NotebookKernelClient(notebook, manager)
            stderr = KernelStderr()
            kernel = _Kernel(manager, client, stderr)
            # Reserve the slot before startup yields to another notebook.
            self._kernels[path] = kernel
            try:
                writer = await stderr.open()
                try:
                    await client.async_start_new_kernel(cwd=str(path.parent), stdout=DEVNULL, stderr=writer)
                finally:
                    close(writer)
                await client.async_start_new_kernel_client()
            except BaseException as error:
                await self._stop_after_failure(path)
                diagnostic = stderr.diagnostic()
                if (
                    isinstance(error, Exception)
                    and "Address already in use" in diagnostic
                    and retries < _MAX_KERNEL_START_RETRIES
                ):
                    if self._kernels.get(path) is kernel:
                        raise RuntimeError("Failed to clean up the previous kernel after a TCP port collision.") from error
                    retries += 1
                    _logger.warning(
                        "Kernel startup hit a TCP port collision for %s; retrying (%d/%d)",
                        path,
                        retries,
                        _MAX_KERNEL_START_RETRIES,
                    )
                    continue
                if isinstance(error, Exception) and diagnostic:
                    raise RuntimeError(f"{error}\nKernel startup stderr:\n{diagnostic}") from error
                raise
            return kernel, True

    @asynccontextmanager
    async def use_kernel(self, path: Path, notebook: NotebookNode) -> AsyncGenerator[tuple[NotebookKernelClient, bool], None]:
        """Provide a live kernel with its idle timer paused while it is in use."""
        kernel, started = await self._get_or_start(path, notebook)
        kernel.busy = True
        try:
            yield kernel.client, started
        except BaseException as error:
            await self._stop_after_failure(path)
            if isinstance(error, DeadKernelError) and (diagnostic := kernel.stderr.diagnostic()):
                raise DeadKernelError(f"{error}\nKernel stderr:\n{diagnostic}") from error
            raise
        else:
            kernel.idle_task = self._idle_tasks.create_task(self._expire(path, kernel))
        finally:
            kernel.busy = False

    async def status(self, path: Path) -> KernelStatus:
        kernel = self._kernels.get(path)
        if kernel is None or not await kernel.manager.is_alive() or self._kernels.get(path) is not kernel:
            return KernelStatus(alive=False, busy=None)
        busy = kernel.busy if kernel.shutdown_task is None else None
        return KernelStatus(alive=True, busy=busy)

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
            task = asyncio.create_task(self._shutdown(path, kernel))
            kernel.shutdown_task = task
        await wait_for_task(task, logger=_logger, failure_message="Kernel cleanup failed during cancellation")
        return True

    async def _shutdown(self, path: Path, kernel: _Kernel) -> None:
        client = kernel.client.kc
        if client is not None:
            client.stop_channels()
        if await kernel.manager.is_alive():
            await kernel.manager.shutdown_kernel(now=True)
        else:
            await kernel.manager.cleanup_resources()
        await kernel.stderr.close()
        del self._kernels[path]
        self._cancel_idle(kernel)

    async def interrupt(self, path: Path) -> InterruptedKernel:
        """Interrupt the running cell and wait for the kernel to confirm it stopped."""
        kernel = self._kernels.get(path)
        if kernel is None:
            return {"interrupted": False, "hint": "There is no kernel session for this notebook."}
        if kernel.shutdown_task is not None:
            return {"interrupted": False, "hint": "The kernel is shutting down or awaiting shutdown cleanup."}
        if not kernel.busy:
            return {"interrupted": False, "hint": "The kernel is idle."}
        return await kernel.client.interrupt_cell(kernel.manager)

    async def close(self) -> None:
        task = asyncio.create_task(self._close_kernels())
        await wait_for_task(task, logger=_logger, failure_message="Kernel cleanup failed during cancellation")

    async def _close_kernels(self) -> None:
        for kernel in self._kernels.values():
            self._cancel_idle(kernel)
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
        retry_delay = _IDLE_SHUTDOWN_RETRY_SECONDS
        while self._kernels.get(path) is kernel:
            try:
                await self.stop(path)
            except (Exception, asyncio.CancelledError):
                if kernel.idle_task is None or kernel.idle_task.cancelling():
                    raise
                _logger.exception("Failed to shut down idle kernel for %s. Retrying in %s seconds.", path, retry_delay)
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, _MAX_IDLE_SHUTDOWN_RETRY_SECONDS)
            else:
                return


@lifespan
async def kernel_lifespan(_server: object) -> AsyncGenerator[dict[str, KernelPool], None]:
    async with asyncio.TaskGroup() as idle_tasks:
        pool = KernelPool(idle_tasks)
        try:
            yield {"kernels": pool}
        finally:
            await pool.close()
