from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from json import dumps
from pathlib import Path
from typing import Any, cast

from anyio.to_thread import run_sync
from fastmcp import Context
from fastmcp.exceptions import ToolError
from nbclient.exceptions import CellExecutionError, CellTimeoutError

from ._kernel_pool import KernelPool, KernelStatus
from ._notebook_store import (
    CellReference,
    CellTarget,
    cell_output_preview,
    notebook_lock,
    open_notebook_for_execution,
    validate_notebook_path,
)

_DEFAULT_TIMEOUT_SECONDS = 60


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
class StoppedKernel:
    stopped: bool = field(metadata={"description": "True if an existing kernel was stopped."})


@dataclass(frozen=True)
class InterruptedKernel:
    interrupted: bool = field(metadata={"description": "True if the interrupt request was sent to the kernel."})


async def execute_cell(
    ctx: Context,
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    python_executable: str | None = None,
) -> ExecutedCell:
    """Run one code cell on the notebook's kernel, save its outputs, and return a preview.
    Provide exactly one selector. `fresh_kernel` signals startup, `skipped` signals
    that the cell did not run, and `failed` signals a kernel-reported error.
    A timeout stops the kernel and includes a bounded output preview in the tool error.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
        timeout: Maximum execution time in seconds.
        python_executable: Absolute path to the client's Python on the server.
    """
    target = CellTarget(content_hash, index=index, cell_id=cell_id)
    executed = [
        result async for result in execute_cells(ctx, path, [target], timeout=timeout, python_executable=python_executable)
    ]
    return executed[0]


async def execute_cells(
    ctx: Context,
    path: str,
    targets: list[CellTarget],
    *,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    python_executable: str | None = None,
    continue_on_error: bool = False,
) -> AsyncIterator[ExecutedCell]:
    """Run code cells in request order on one kernel. Validate all targets first and
    save once, including outputs collected before a failure. A timeout ends the
    batch and stops the kernel. The error includes the timed-out cell's bounded
    output preview. Only the first result can report `fresh_kernel`.

    Args:
        targets: Nonempty list of distinct code cells, each with one selector and its current source hash.
        timeout: Maximum execution time in seconds per cell.
        python_executable: Absolute path to the client's Python on the server.
        continue_on_error: Run later cells after a kernel-reported cell error.
    """
    if timeout <= 0:
        raise ValueError("Cell timeout must be a positive number of seconds")
    async with open_notebook_for_execution(path, targets) as (notebook_path, notebook, selected):
        pool = cast(KernelPool, ctx.lifespan_context["kernels"])
        async with pool.use_kernel(notebook_path, notebook, python_executable) as (client, started):
            client.use_notebook(notebook)
            client.timeout = timeout
            for offset, (index, cell) in enumerate(selected.items()):
                previous_outputs = cell.get("outputs")
                try:
                    executed = await client.async_execute_cell(cell, index)
                    failed = False
                except CellTimeoutError as error:
                    preview = cell_output_preview(cell)
                    details = {"index": index, "cell_id": cell["id"], **asdict(preview)}
                    encoded = dumps(details, ensure_ascii=False, separators=(",", ":"))
                    raise ToolError(f"{error}\nPartial output preview:\n{encoded}") from error
                except CellExecutionError:
                    # NBClient has already collected the outputs on the input cell.
                    executed = cell
                    failed = True
                # NBClient replaces outputs only when the cell runs.
                skipped = not failed and executed.get("outputs") is previous_outputs
                preview = cell_output_preview(executed)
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
    """Send an interrupt request to the notebook's kernel. `interrupted` reports delivery of the request."""
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    return InterruptedKernel(await pool.interrupt(notebook_path))
