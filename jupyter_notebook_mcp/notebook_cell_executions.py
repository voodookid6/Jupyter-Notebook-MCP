from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import asdict, dataclass, field
from json import dumps
from pathlib import Path
from typing import Any, cast

from anyio.to_thread import run_sync
from fastmcp import Context
from fastmcp.exceptions import ToolError
from nbclient.exceptions import CellExecutionError
from nbformat import NotebookNode

from ._kernel_pool import ExecutionTimeout, KernelPool, KernelStatus
from ._notebook_store import (
    CellReference,
    CellTarget,
    cell_output_preview,
    notebook_lock,
    open_notebook,
    open_notebook_for_execution,
    validate_notebook_path,
)

_DEFAULT_TIMEOUT_SECONDS = 60


class _TimeoutToolError(ToolError):
    def __init__(self, message: str, preview: str) -> None:
        super().__init__(message)
        self._preview = preview

    def __str__(self) -> str:
        # Saving happens on context exit, after the timeout error is raised.
        summary = "\n".join((super().__str__(), *getattr(self, "__notes__", ())))
        return f"{summary}\nPartial output preview:\n{self._preview}"


@dataclass(frozen=True)
class ExecutedCell(CellReference):
    outputs: list[dict[str, Any]] = field(metadata={"description": "Bounded preview of text, errors, and image descriptors."})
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


@dataclass(frozen=True)
class KernelSelection:
    python_executable: str | None
    kernel_name: str | None


@dataclass(frozen=True)
class StoppedKernel:
    stopped: bool = field(metadata={"description": "True if an existing kernel was stopped."})


@dataclass(frozen=True)
class InterruptedKernel:
    interrupted: bool = field(metadata={"description": "True if the running cell reported KeyboardInterrupt and went idle after the request."})


async def set_kernel_spec(
    ctx: Context, path: str, *, python_executable: str | None = None, kernel_name: str | None = None,
) -> KernelSelection:
    """Select the kernel for a notebook path without starting it.

    Provide exactly one selection. It applies to future executions in this MCP
    server process and survives kernel stops. Stop a live kernel before changing
    its selection.

    Args:
        python_executable: Absolute path to a Python executable with ipykernel on the server.
        kernel_name: Name of a Jupyter kernelspec registered on the server.
    """
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    async with open_notebook(path) as (notebook_path, _):
        selection = await pool.set_kernel_spec(notebook_path, python_executable, kernel_name)
    if isinstance(selection, Path):
        return KernelSelection(str(selection), None)
    return KernelSelection(None, selection)


async def execute_cell(
    ctx: Context,
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
) -> ExecutedCell:
    """Run one code cell on the notebook's kernel, save its outputs, and return a preview.
    Provide exactly one selector. `fresh_kernel` signals startup, `skipped` signals
    that the cell did not run, and `failed` signals a kernel-reported error.
    A timeout interrupts the kernel and reports `fresh_kernel` and a bounded output preview.
    If the interrupt also times out, the server stops the kernel and reports the lost state.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
        timeout: Maximum time in seconds to wait for the execution reply.
    """
    target = CellTarget(content_hash, index=index, cell_id=cell_id)
    executed = [result async for result in _execute_cells(ctx, path, [target], timeout=timeout, report_progress=False)]
    return executed[0]


async def execute_cells(
    ctx: Context,
    path: str,
    targets: list[CellTarget],
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    continue_on_error: bool = False,
) -> AsyncIterator[ExecutedCell]:
    """Run code cells in request order on one kernel. Validate all targets first and
    save once, including outputs collected before a failure. A timeout ends the
    batch and interrupts the kernel. If the interrupt also times out, the server
    stops the kernel and reports the lost state. The error includes the timed-out
    cell's bounded output preview and whether the call started the kernel (`fresh_kernel`).
    Among returned cell results, only the first can set `fresh_kernel` to true.
    Progress counts processed targets, including skipped cells and cell errors.

    Args:
        targets: Nonempty list of distinct code cells, each with one selector and its current source hash.
        timeout: Maximum time in seconds per cell to wait for the execution reply.
        continue_on_error: Run later cells after a kernel-reported cell error.
    """
    async with aclosing(_execute_cells(
        ctx, path, targets, timeout=timeout, continue_on_error=continue_on_error, report_progress=True,
    )) as results:
        async for result in results:
            yield result


async def _execute_cells(
    ctx: Context,
    path: str,
    targets: list[CellTarget],
    *,
    timeout: int,
    continue_on_error: bool = False,
    report_progress: bool,
) -> AsyncGenerator[ExecutedCell, None]:
    if timeout <= 0:
        raise ValueError("Cell timeout must be a positive number of seconds")
    async with open_notebook_for_execution(path, targets) as (notebook_path, notebook, selected):
        pool = cast(KernelPool, ctx.lifespan_context["kernels"])
        timed_out: tuple[int, NotebookNode, ExecutionTimeout] | None = None
        async with pool.use_kernel(notebook_path, notebook) as (client, started):
            client.use_notebook(notebook)
            client.timeout = timeout
            for offset, (index, cell) in enumerate(selected.items()):
                previous_outputs = cell.get("outputs")
                try:
                    executed = await client.async_execute_cell(cell, index)
                    failed = False
                except ExecutionTimeout as error:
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
                    cell_id=cast(str, executed["id"]),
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
            details = {
                "index": index,
                "cell_id": cell["id"],
                "fresh_kernel": started,
                "kernel_reset": kernel_reset,
                **asdict(cell_output_preview(cell)),
            }
            encoded = dumps(details, ensure_ascii=False, separators=(",", ":"))
            raise _TimeoutToolError(f"{error}\n{recovery}", encoded) from error


async def kernel_status(ctx: Context, path: str) -> KernelStatus:
    """Check whether the notebook's managed kernel is alive without starting it.

    `busy` tracks this server's cell execution. It is null when there is no live
    kernel or while a live kernel is starting or stopping.
    """
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    return await pool.status(notebook_path)


async def stop_kernel(ctx: Context, path: str) -> StoppedKernel:
    """Wait for ongoing execution to finish, then stop the kernel and discard its state.

    Use `interrupt_kernel` to interrupt running code. The next execution after
    a stop starts a fresh kernel.
    """
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    async with notebook_lock(notebook_path):
        return StoppedKernel(await pool.stop(notebook_path))


async def interrupt_kernel(ctx: Context, path: str) -> InterruptedKernel:
    """Interrupt the running cell. Wait up to five seconds for it to report
    KeyboardInterrupt and for the kernel to reach idle. Return false without confirmation.
    """
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    return InterruptedKernel(await pool.interrupt(notebook_path))
