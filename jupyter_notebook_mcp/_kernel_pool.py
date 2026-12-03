import asyncio
import logging
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import chain
from math import isfinite
from os import close, getenv
from pathlib import Path
from queue import Empty
from subprocess import DEVNULL
from sys import executable
from time import monotonic

from anyio import fail_after, run_process
from fastmcp.exceptions import ToolError
from fastmcp.server.lifespan import lifespan
from jupyter_client.asynchronous.client import AsyncKernelClient
from jupyter_client.kernelspec import KernelSpec as JupyterKernelSpec
from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel
from jupyter_client.manager import AsyncKernelManager
from jupyter_client.provisioning.factory import KernelProvisionerFactory
from jupyter_client.provisioning.local_provisioner import LocalProvisioner
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionComplete, CellTimeoutError, DeadKernelError
from nbformat import NotebookNode
from traitlets import TraitError
from typing_extensions import NotRequired, TypedDict

from ._async_utils import wait_for_task
from ._kernel_stderr import KernelStderr
from ._notebook_store import cell_identifier, cell_source, notebook_cells

_logger = logging.getLogger(__name__)
_PYTHON_SETTING = "JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE"
_MAX_KERNELS_SETTING = "JUPYTER_NOTEBOOK_MCP_MAX_KERNELS"
_MAX_VENV_PARENT_DIRECTORIES = 8
_PYTHON_CHECK_TIMEOUT_SECONDS = 10
_PYTHON_LAUNCHER = re.compile(r"(?:pythonw?|pypy)(?:[0-9]+(?:\.[0-9]+)?)?(?:\.exe)?", re.IGNORECASE)
_IPYKERNEL_MISSING = 3
# Like ipykernel_launcher, keep the notebook directory off the default import path during startup.
_PYTHON_CHECK = f"""\
import sys
if sys.path and sys.path[0] == "":
    sys.path.pop(0)
try:
    import ipykernel_launcher
    from ipykernel import kernelapp
except ModuleNotFoundError as error:
    if error.name in ("ipykernel", "ipykernel_launcher"):
        sys.exit({_IPYKERNEL_MISSING})
    raise
"""
_MAX_KERNEL_START_RETRIES = 2
_IDLE_SHUTDOWN_RETRY_SECONDS = 1.0
_MAX_IDLE_SHUTDOWN_RETRY_SECONDS = 60.0
_INTERRUPT_TIMEOUT_SECONDS = 5
_TIMEOUT_REPLY = object()
_UNSAVED_CODE_INDEX = -1


@dataclass(frozen=True)
class KernelSpecInput:
    name: str
    argv: list[str] | None = None
    display_name: str | None = None
    language: str | None = None
    interrupt_mode: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    kernel_protocol_version: str = ""
    resource_dir: str = ""


@dataclass(frozen=True)
class KernelInfo:
    name: str
    display_name: str
    language: str


class InterruptedKernel(TypedDict):
    interrupted: bool
    hint: NotRequired[str]


class KernelCellTimeout(CellTimeoutError):
    def __init__(self, message: str, *, interrupt_timed_out: bool) -> None:
        super().__init__(message)
        self.interrupt_timed_out = interrupt_timed_out


class KernelLookupError(ValueError):
    pass


class _KernelSpecManager(KernelSpecManager):
    def __init__(self, spec: JupyterKernelSpec) -> None:
        super().__init__()
        self._spec = spec

    def get_kernel_spec(self, kernel_name: str) -> JupyterKernelSpec:
        return self._spec


def _python_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("python_executable must be an absolute path to a Python executable on the server")
    if not path.is_file():
        raise KernelLookupError(f'Python executable not found on the server: "{path}"')
    # A virtual environment's executable can be a symlink to its base Python.
    return path


def with_notebook_venv_hint(path: Path, message: str) -> str:
    for directory in path.parents[:_MAX_VENV_PARENT_DIRECTORIES + 1]:
        for name in (".venv", "venv"):
            environment = directory / name
            with suppress(OSError):
                for python in chain(environment.glob("*/python"), environment.glob("*/python.exe")):
                    if python.is_file():
                        return f'{message}\nTry calling set_kernel_spec with python_executable set to "{python}".'
        with suppress(OSError):
            if (directory / ".git").exists():
                break
    return message


async def _check_python_kernel(
    python: Path | str, cwd: Path, *, options: list[str] | None = None, env: dict[str, str] | None = None,
) -> None:
    stderr = KernelStderr()
    writer = await stderr.open()
    try:
        with fail_after(_PYTHON_CHECK_TIMEOUT_SECONDS):
            result = await run_process(
                [str(python), *(options or ()), "-c", _PYTHON_CHECK],
                cwd=cwd, env=env, stdin=DEVNULL, stdout=DEVNULL, stderr=writer, check=False,
            )
    except TimeoutError as error:
        raise ValueError(
            f'Checking ipykernel in "{python}" timed out after {_PYTHON_CHECK_TIMEOUT_SECONDS} seconds.'
        ) from error
    except OSError as error:
        raise ValueError(f'Could not run Python executable "{python}": {error.strerror or error}') from error
    finally:
        close(writer)
        await stderr.close()

    if result.returncode == _IPYKERNEL_MISSING:
        raise ValueError(
            f'Python at "{python}" could not load ipykernel. '
            "Run that interpreter with `-m pip install ipykernel` or choose another kernel."
        )
    if result.returncode:
        message = f'Python kernel validation failed for "{python}" (exit code {result.returncode})'
        if diagnostic := stderr.diagnostic():
            message += f":\n{diagnostic}"
        raise ValueError(message)


def _registered_manager(kernel_name: str) -> AsyncKernelManager:
    manager = AsyncKernelManager(kernel_name=kernel_name)
    try:
        spec = manager.kernel_spec
    except NoSuchKernel as error:
        raise KernelLookupError(f"Registered kernel not found: {kernel_name!r}") from error
    if spec is None or not spec.argv:
        raise KernelLookupError(f"Registered kernel has no launch command: {kernel_name!r}")
    return manager


async def _check_kernelspec(manager: AsyncKernelManager, cwd: Path) -> None:
    spec = manager.kernel_spec
    assert spec is not None
    factory = KernelProvisionerFactory.instance()
    provisioner = spec.metadata.get("kernel_provisioner", {})
    if not isinstance(provisioner, dict) or not isinstance(provisioner.get("config", {}), dict):
        raise ValueError("kernelspec.metadata.kernel_provisioner must be an object with an optional config object")
    provisioner_name = provisioner.get("provisioner_name", factory.default_provisioner_name)
    if not factory.is_provisioner_available(spec):
        raise ValueError(f"Kernel provisioner is unavailable: {provisioner_name!r}")
    if provisioner_name != "local-provisioner":
        return

    python, *args = manager.format_kernel_cmd()
    if not _PYTHON_LAUNCHER.fullmatch(Path(python).name) or "-m" not in args:
        return
    module_index = args.index("-m")
    options = args[:module_index]
    if args[module_index + 1:module_index + 2] != ["ipykernel_launcher"] or any(
        not option.startswith("-") or option in {"--", "-c"} for option in options
    ):
        return

    # Without a parent manager, the provisioner prepares the environment without a connection file.
    launch = await LocalProvisioner(kernel_spec=spec).pre_launch()
    await _check_python_kernel(python, cwd, options=options, env=launch["env"])


def _selected_manager(selection: Path | KernelSpecInput) -> AsyncKernelManager:
    if isinstance(selection, Path):
        spec = JupyterKernelSpec(
            name="python3",
            argv=[str(selection), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="Python",
            language="python",
        )
    elif selection.argv is None:
        return _registered_manager(selection.name)
    else:
        if not selection.argv or not selection.argv[0].strip():
            raise ValueError("kernelspec.argv must contain a launch command")
        # Jupyter supplies defaults for omitted fields and can mutate provisioner metadata.
        fields = {key: value for key, value in asdict(selection).items() if value is not None}
        try:
            spec = JupyterKernelSpec(**fields)
        except TraitError as error:
            raise ValueError(str(error)) from error
    return AsyncKernelManager(kernel_name=spec.name, kernel_spec_manager=_KernelSpecManager(spec))


def _make_manager(path: Path, notebook: NotebookNode, selection: Path | KernelSpecInput | None) -> AsyncKernelManager:
    if selection is not None:
        return _selected_manager(selection)

    metadata: dict[str, object] = notebook["metadata"]
    kernelspec = metadata.get("kernelspec")
    name = kernelspec.get("name") if isinstance(kernelspec, dict) else None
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
                    return manager
    raise ValueError(with_notebook_venv_hint(
        path,
        f"Use set_kernel_spec or set {_PYTHON_SETTING}, or select a registered notebook "
        "kernel with an absolute executable outside the MCP server environment.",
    ))


class _NotebookClient(NotebookClient):
    def __init__(self, notebook: NotebookNode, manager: AsyncKernelManager) -> None:
        super().__init__(
            notebook,
            km=manager,
            force_raise_errors=True,
            interrupt_on_timeout=True,
            error_on_timeout={
                "ename": "CellTimeoutError", "evalue": "Cell execution timed out", "traceback": [],
                "timeout_marker": _TIMEOUT_REPLY,
            },
            iopub_timeout=_INTERRUPT_TIMEOUT_SECONDS,
            record_timing=False,
            on_cell_execute=self._prepare_cell,
            on_cell_executed=self._check_cell_completion,
        )
        self._cell_idle = False
        self._interrupt_pending = False
        self._unsaved_code: NotebookNode | None = None

    async def async_execute_code(self, capture: NotebookNode) -> None:
        """Send source directly and use NBClient's polling to collect its outputs."""
        client = self.kc
        assert isinstance(client, AsyncKernelClient)
        self._cell_idle = False
        self.clear_before_next_output = False
        msg_id = client.execute(cell_source(capture), allow_stdin=False)
        # Display IDs for direct execution belong to this request's output buffer.
        saved_display_ids = self._display_id_map
        self._display_id_map = {}
        self._unsaved_code = capture
        alive_task = asyncio.create_task(self._async_poll_kernel_alive())
        output_task = asyncio.create_task(self._async_poll_output_msg(msg_id, capture, _UNSAVED_CODE_INDEX))
        reply_task = asyncio.create_task(
            self._async_poll_for_reply(msg_id, capture, self.timeout, output_task, alive_task),
        )
        self.task_poll_for_reply = reply_task
        try:
            reply = await reply_task
            await self._check_cell_completion(cell=capture, cell_index=_UNSAVED_CODE_INDEX, execute_reply=reply)
            await self._check_raise_for_error(capture, _UNSAVED_CODE_INDEX, reply)
        except asyncio.CancelledError:
            if alive_task.done() and not alive_task.cancelled():
                raise DeadKernelError("Kernel died") from None
            raise
        finally:
            alive_task.cancel()
            output_task.cancel()
            await asyncio.gather(alive_task, output_task, return_exceptions=True)
            self._unsaved_code = None
            self._display_id_map = saved_display_ids

    def _update_display_id(self, display_id: str, msg: dict[str, object]) -> None:
        cell = self._unsaved_code
        if cell is None:
            super()._update_display_id(display_id, msg)
            return
        # Direct execution only updates outputs collected for this request.
        content = msg["content"]
        assert isinstance(content, dict)
        cell_map: dict[int, list[int]] = self._display_id_map.get(display_id, {})
        for index in cell_map.get(_UNSAVED_CODE_INDEX, []):
            output = cell.outputs[index]
            output["data"] = content["data"]
            output["metadata"] = content["metadata"]

    async def interrupt_cell(self, manager: AsyncKernelManager) -> InterruptedKernel:
        reply = self.task_poll_for_reply
        if self._interrupt_pending or self._cell_idle or reply is None or reply.done():
            return {"interrupted": False}

        self._interrupt_pending = True
        try:
            async with asyncio.timeout(_INTERRUPT_TIMEOUT_SECONDS):
                if not await manager.is_alive() or reply.done() or self._cell_idle:
                    return {"interrupted": False}
                await manager.interrupt_kernel()
                # A timeout in this tool must leave NBClient's reply task running.
                await asyncio.wait((reply,))
        except TimeoutError:
            return {"interrupted": False}
        finally:
            self._interrupt_pending = False

        if reply is not self.task_poll_for_reply or not self._cell_idle or reply.cancelled() or reply.exception():
            return {"interrupted": False}
        content = reply.result()["content"]
        if content.get("status") == "error" and content.get("ename") == "KeyboardInterrupt":
            return {"interrupted": True}
        return {
            "interrupted": False,
            "hint": "The cell finished and the kernel went idle after the interrupt request. "
                    "Whether the interrupt caused the cell to stop is unknown.",
        }

    def _prepare_cell(self, *, cell_index: int, **_: object) -> None:
        self._cell_idle = False
        # NBClient replaces the cell's outputs after this hook.
        self.clear_display_id_mapping(cell_index)

    def process_message(self, msg: dict[str, object], cell: NotebookNode, cell_index: int) -> NotebookNode | None:
        try:
            return super().process_message(msg, cell, cell_index)
        except CellExecutionComplete:
            self._cell_idle = True
            raise

    async def _check_cell_completion(
        self, *, cell: NotebookNode, cell_index: int, execute_reply: dict[str, object],
    ) -> None:
        content = execute_reply["content"]
        assert isinstance(content, dict)
        if content.get("timeout_marker") is _TIMEOUT_REPLY:
            # NBClient sent the interrupt and waited for the original cell's IOPub idle message.
            timeout = self.timeout
            assert timeout is not None
            raise KernelCellTimeout(f"Cell execution timed out after {timeout} s.", interrupt_timed_out=not self._cell_idle)
        if self._cell_idle:
            return

        message = f"Timeout waiting for IOPub output after {self.iopub_timeout} s."
        manager = self.km
        assert isinstance(manager, AsyncKernelManager)
        parent_header = execute_reply["parent_header"]
        assert isinstance(parent_header, dict)
        msg_id = parent_header["msg_id"]
        assert isinstance(msg_id, str)
        try:
            await manager.interrupt_kernel()
            await self._wait_for_cell_idle(msg_id, cell, cell_index)
        except (Empty, TimeoutError) as error:
            raise KernelCellTimeout(message, interrupt_timed_out=True) from error
        raise KernelCellTimeout(message, interrupt_timed_out=False)

    async def _wait_for_cell_idle(self, msg_id: str, cell: NotebookNode, index: int) -> None:
        client = self.kc
        assert isinstance(client, AsyncKernelClient)
        deadline = monotonic() + _INTERRUPT_TIMEOUT_SECONDS
        while (remaining := deadline - monotonic()) > 0:
            message = await client.get_iopub_msg(timeout=remaining)
            if message["parent_header"].get("msg_id") == msg_id:
                try:
                    self.process_message(message, cell, index)
                except CellExecutionComplete:
                    return
        raise TimeoutError

    def use_notebook(self, notebook: NotebookNode) -> None:
        if self.nb is notebook:
            return

        previous_cells = notebook_cells(self.nb)
        current_cells = notebook_cells(notebook)
        positions = {cell_identifier(cell): index for index, cell in enumerate(current_cells)}
        display_maps: dict[str, dict[int, list[int]]] = self._display_id_map
        # Display references use positional indices. Keep them attached to the same saved outputs.
        for display_id, cell_map in tuple(display_maps.items()):
            updated: dict[int, list[int]] = {}
            for old_index, output_indices in cell_map.items():
                previous = previous_cells[old_index]
                new_index = positions.get(cell_identifier(previous))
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
    manager: AsyncKernelManager
    client: _NotebookClient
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
        if (python_executable is None) == (kernelspec is None):
            raise ValueError("Provide exactly one of python_executable or kernelspec")
        selection: Path | KernelSpecInput
        if kernelspec is None:
            assert python_executable is not None
            selection = _python_path(python_executable)
        else:
            if not kernelspec.name or kernelspec.name != kernelspec.name.strip():
                raise ValueError("kernelspec.name must be a nonempty kernel name")
            if kernelspec.argv is None and kernelspec != KernelSpecInput(name=kernelspec.name):
                raise ValueError("Provide kernelspec.argv when supplying fields other than name")
            selection = deepcopy(kernelspec)

        if self._selections.get(path) != selection and (await self.status(path)).alive:
            raise ValueError("Use stop_kernel before changing the selection for a live kernel")
        if isinstance(selection, Path):
            await _check_python_kernel(selection, path.parent)
            result = selection
        else:
            manager = _selected_manager(selection)
            await _check_kernelspec(manager, path.parent)
            spec = manager.kernel_spec
            assert spec is not None
            result = KernelInfo(selection.name, spec.display_name or selection.name, spec.language)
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
        configured = getenv(_PYTHON_SETTING)
        if selection is None and configured:
            selection = _python_path(configured)
        retries = 0
        while True:
            if len(self._kernels) >= self._max_kernels:
                raise ToolError(
                    f"Kernel limit reached ({self._max_kernels}). "
                    "Use stop_kernel on another notebook to free a slot, then retry."
                )
            manager = _make_manager(path, notebook, selection)
            client = _NotebookClient(notebook, manager)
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
    async def use_kernel(self, path: Path, notebook: NotebookNode) -> AsyncGenerator[tuple[_NotebookClient, bool], None]:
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
        if kernel is None or not kernel.busy or kernel.shutdown_task is not None:
            return {"interrupted": False}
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
