from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import asdict, dataclass, field
from pathlib import Path

from anyio.to_thread import run_sync
from fastmcp import Context
from fastmcp.exceptions import ToolError
from nbclient.exceptions import CellExecutionError
from nbformat import NotebookNode

from ..kernel_management.kernel_client import InterruptedKernel, KernelCellTimeout
from ..kernel_management.kernel_pool import KernelPool, KernelStatus
from ..kernel_management.kernel_specs import (
    KernelInfo,
    KernelLookupError,
    KernelSpecInput,
    with_notebook_venv_hint,
)
from ..notebook_data.file_store import (
    CellReference,
    ExecutionCellTarget,
    cell_identifier,
    notebook_lock,
    open_notebook,
    open_notebook_for_execution,
    validate_notebook_path,
)
from ..notebook_data.output_formatting import CellOutputPreview, cell_output_preview

_DEFAULT_TIMEOUT_SECONDS = 60


class NotebookExecutionToolError(ToolError):
    def __init__(self, message: str, details: dict[str, object]) -> None:
        super().__init__(message)
        self.details = details

    def __str__(self) -> str:
        # Saving happens on context exit, after the timeout error is raised.
        return "\n".join((super().__str__(), *getattr(self, "__notes__", ())))


@dataclass(frozen=True)
class ExecutedCell(CellReference):
    outputs: list[dict[str, object]] = field(metadata={
        "description": "Bounded preview of the cell's saved outputs. May contain multiple entries for text, errors, images, or audio.",
    })
    outputs_truncated: bool = field(
        metadata={"description": "True if the preview budget clipped or omitted an output."},
    )
    fresh_kernel: bool = field(
        metadata={"description": "True when this call started the kernel. In a batch, only the first result can be true."},
    )
    skipped: bool = field(metadata={"description": "True if the cell did not run. Its preview comes from saved outputs."})
    failed: bool = field(metadata={"description": "True if the kernel reported an error for this cell."})
    output_indices: list[int] = field(
        default_factory=list, metadata={"description": "Original zero-based index of each entry in outputs, in preview order."},
    )
    output_count: int = field(default=0, metadata={"description": "Total number of saved outputs, including omitted outputs."})
    outputs_filtered: bool = field(
        default=False, metadata={"description": "True if the preview deliberately omitted MIME payloads or other output data."},
    )


@dataclass(frozen=True, kw_only=True)
class ExecutedCode(CellOutputPreview):
    fresh_kernel: bool = field(metadata={"description": "True when this call started the kernel."})
    failed: bool = field(metadata={"description": "True when the kernel reported an execution error."})


@dataclass(frozen=True)
class KernelSelection:
    python_executable: str | None
    kernelspec: KernelInfo | None


@dataclass(frozen=True)
class StoppedKernel:
    stopped: bool = field(metadata={"description": "True if an existing kernel was stopped."})


def _kernel_pool(ctx: Context) -> KernelPool:
    pool = ctx.lifespan_context["kernels"]
    assert isinstance(pool, KernelPool)
    return pool


async def set_kernel_spec(
    ctx: Context, path: str, *, python_executable: str | None = None, kernelspec: KernelSpecInput | None = None,
    notebook_key: str | None = None,
) -> KernelSelection:
    """Select the kernel for future executions. Provide exactly one option. Stop a live kernel before changing its selection.

    Args:
        python_executable: Absolute path to a Python interpreter on the server. The server checks that it can import ipykernel_launcher and the ipykernel runtime.
        kernelspec: Jupyter kernelspec for any language. Use only name to select a registered kernel.
            For an inline spec, provide name and argv with the kernel's launch command and arguments.
            Jupyter expands placeholders such as {connection_file} and {resource_dir}.
    """
    pool = _kernel_pool(ctx)
    async with open_notebook(path, notebook_key=notebook_key) as (notebook_path, _):
        try:
            selection = await pool.set_kernel_spec(notebook_path, python_executable, kernelspec)
        except KernelLookupError as error:
            raise ToolError(with_notebook_venv_hint(
                notebook_path, str(error), exclude_python=error.exclude_python,
            )) from error
        except ValueError as error:
            raise ToolError(str(error)) from error
    if isinstance(selection, Path):
        return KernelSelection(str(selection), None)
    return KernelSelection(None, selection)


async def execute_code(
    ctx: Context, path: str, code: str, *, timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    notebook_key: str | None = None,
) -> ExecutedCode:
    """Send source directly to the notebook's kernel and return a bounded output preview.

    Args:
        path: Path to the saved notebook whose kernel should run the code.
        code: Complete source to run in one kernel request. May span multiple lines.
        timeout: Maximum time in seconds to wait for the execution reply.
    """
    if timeout <= 0:
        raise ValueError("Cell timeout must be a positive number of seconds")
    async with open_notebook(path, notebook_key=notebook_key) as (notebook_path, notebook):
        capture = NotebookNode(source=code, metadata={}, outputs=[])
        pool = _kernel_pool(ctx)
        timed_out: KernelCellTimeout | None = None
        failed = False
        async with pool.use_kernel(notebook_path, notebook) as (client, started):
            client.timeout = timeout
            try:
                await client.async_execute_code(capture)
            except KernelCellTimeout as error:
                timed_out = error
            except CellExecutionError:
                failed = True

        if timed_out is not None:
            raise await _execution_timeout(pool, notebook_path, capture, timed_out, started) from timed_out
        return ExecutedCode(
            fresh_kernel=started,
            failed=failed,
            **asdict(cell_output_preview(capture)),
        )


async def execute_cell(
    ctx: Context,
    path: str,
    content_hash: str | None = None,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    notebook_key: str | None = None,
) -> ExecutedCell:
    """Run one code cell, save its outputs, and return a preview. Provide exactly one selector.

    Args:
        content_hash: Current source hash. Omit only when executing a locked cell by cell_id.
        index: Zero-based cell position.
        cell_id: Cell ID.
        timeout: Maximum time in seconds to wait for the execution reply.
    """
    target = ExecutionCellTarget(content_hash, index=index, cell_id=cell_id)
    executed = [result async for result in _execute_cells(
        ctx, path, [target], timeout=timeout, report_progress=False, notebook_key=notebook_key,
    )]
    return executed[0]


@dataclass(frozen=True)
class ExecutedCells:
    result: list[ExecutedCell] = field(metadata={
        "description": (
            "One result per processed cell, in first-occurrence order. "
            "Each cell result can contain multiple entries in `outputs`. "
            "If execution stops on a cell error, all later targets are omitted."
        ),
    })


async def execute_cells(
    ctx: Context,
    path: str,
    targets: list[ExecutionCellTarget],
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    continue_on_error: bool = False,
    notebook_key: str | None = None,
) -> ExecutedCells:
    """Validate all targets, run each cell once in first-occurrence order, and save outputs once. A timeout ends the batch.

    Args:
        targets: Nonempty list of code cell targets. Include each current source hash unless executing a locked cell by cell_id.
        timeout: Maximum time in seconds per cell to wait for the execution reply.
        continue_on_error: Run later cells after a kernel-reported cell error.
    """
    async with aclosing(_execute_cells(
        ctx, path, targets, timeout=timeout, continue_on_error=continue_on_error, report_progress=True,
        notebook_key=notebook_key,
    )) as results:
        return ExecutedCells([result async for result in results])


async def _execute_cells(
    ctx: Context,
    path: str,
    targets: list[ExecutionCellTarget],
    *,
    timeout: int,
    continue_on_error: bool = False,
    report_progress: bool,
    notebook_key: str | None = None,
) -> AsyncGenerator[ExecutedCell, None]:
    if timeout <= 0:
        raise ValueError("Cell timeout must be a positive number of seconds")
    async with open_notebook_for_execution(path, targets, notebook_key=notebook_key) as (notebook_path, notebook, selected):
        pool = _kernel_pool(ctx)
        timed_out: tuple[int, NotebookNode, KernelCellTimeout] | None = None
        async with pool.use_kernel(notebook_path, notebook) as (client, started):
            client.use_notebook(notebook)
            client.timeout = timeout
            for offset, (index, cell) in enumerate(selected.items()):
                previous_outputs = cell.get("outputs")
                try:
                    executed = await client.run_cell(cell, index)
                    failed = False
                except KernelCellTimeout as error:
                    timed_out = (index, cell, error)
                    break
                except CellExecutionError:
                    # NBClient has already collected the outputs on the input cell.
                    executed = cell
                    failed = True
                # NBClient replaces outputs only when the cell runs.
                skipped = not failed and executed.get("outputs") is previous_outputs
                preview = cell_output_preview(executed)
                if report_progress:
                    outcome = "completed"
                    if failed:
                        outcome = "failed"
                    elif skipped:
                        outcome = "skipped"
                    await ctx.report_progress(offset + 1, total=len(selected), message=f"Cell at index {index}: {outcome}")
                yield ExecutedCell(
                    index=index,
                    cell_id=cell_identifier(executed),
                    outputs=preview.outputs,
                    outputs_truncated=preview.outputs_truncated,
                    fresh_kernel=started and offset == 0,
                    skipped=skipped,
                    failed=failed,
                    output_indices=preview.output_indices,
                    output_count=preview.output_count,
                    outputs_filtered=preview.outputs_filtered,
                )
                if failed and not continue_on_error:
                    break

        if timed_out is not None:
            index, cell, error = timed_out
            raise await _execution_timeout(pool, notebook_path, cell, error, started, index=index) from error


async def _execution_timeout(
    pool: KernelPool, notebook_path: Path, cell: NotebookNode, error: KernelCellTimeout, started: bool,
    *, index: int | None = None,
) -> NotebookExecutionToolError:
    kernel_reset = False
    recovery = "The interrupt completed and the kernel was kept."
    if error.interrupt_timed_out:
        try:
            await pool.stop(notebook_path)
        except Exception as stop_error:
            recovery = f"The interrupt timed out and kernel shutdown failed.\n{stop_error}"
        else:
            kernel_reset = True
            recovery = "The interrupt timed out. The kernel was stopped and its in-memory state was lost."
    details: dict[str, object] = {
        "error": "execution_timeout",
        "fresh_kernel": started,
        "kernel_reset": kernel_reset,
        **asdict(cell_output_preview(cell)),
    }
    if index is not None:
        details.update(index=index, cell_id=cell_identifier(cell))
    return NotebookExecutionToolError(f"{error}\n{recovery}", details)


async def _kernel_notebook_path(path: str) -> Path:
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    return notebook_path


async def kernel_status(ctx: Context, path: str) -> KernelStatus:
    """Check the notebook's kernel liveness and execution status without starting it."""
    notebook_path = await _kernel_notebook_path(path)
    pool = _kernel_pool(ctx)
    return await pool.status(notebook_path)


async def stop_kernel(ctx: Context, path: str) -> StoppedKernel:
    """Wait for ongoing execution to finish, then stop the kernel and discard its state."""
    notebook_path = await _kernel_notebook_path(path)
    pool = _kernel_pool(ctx)
    async with notebook_lock(notebook_path):
        return StoppedKernel(await pool.stop(notebook_path))


async def interrupt_kernel(ctx: Context, path: str) -> InterruptedKernel:
    """Interrupt the running cell. Wait up to five seconds for it to report
    KeyboardInterrupt and for the kernel to reach idle. If the cell finishes
    without confirming an interrupt, return interrupted=false with a hint.
    """
    notebook_path = await _kernel_notebook_path(path)
    pool = _kernel_pool(ctx)
    return await pool.interrupt(notebook_path)
