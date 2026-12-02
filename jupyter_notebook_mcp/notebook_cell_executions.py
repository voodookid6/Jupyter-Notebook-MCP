from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from anyio.to_thread import run_sync
from fastmcp import Context
from nbclient.exceptions import CellExecutionError

from ._kernel_pool import KernelPool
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
    outputs: list[dict[str, Any]]
    outputs_truncated: bool
    fresh_kernel: bool
    skipped: bool
    failed: bool
    output_indices: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class StoppedKernel:
    stopped: bool


@dataclass(frozen=True)
class InterruptedKernel:
    interrupted: bool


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
    """Execute one code cell, save its outputs, and report whether the kernel was fresh.

    The kernel starts on demand and keeps its variables and imports across
    calls for this notebook. Provide the current hash and exactly one selector.

    Args:
        path: Path to an existing .ipynb file on the server.
        content_hash: Hash of the cell source to execute.
        index: Zero-based position of the code cell to execute.
        cell_id: ID of the code cell to execute.
        timeout: Maximum execution time in seconds for this cell. Defaults to 60.
        python_executable: Absolute path to the client's Python on the server.

    Returns:
        The cell's index, ID, text, errors, image descriptors, and execution flags. `output_indices`
        gives the original zero-based notebook index of each previewed output. `fresh_kernel`
        marks kernel startup, `skipped` marks a cell that did not run, and
        `failed` marks a kernel-reported error. Use read_cell for saved cell data.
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
    """Execute several code cells in request order on the same notebook kernel.

    Every target must select a distinct code cell by `index` or `cell_id` and
    supply its current `content_hash`. The server checks the whole batch before
    running any code. By default, the batch ends when the kernel reports a cell
    error. A timeout ends the batch and stops the kernel. The notebook is
    saved once at the end, including outputs collected before a failure.

    Args:
        path: Path to an existing .ipynb file on the server.
        targets: Nonempty list of code cell selectors and their source hashes.
        timeout: Maximum execution time in seconds for each cell. Defaults to 60.
        python_executable: Absolute path to the client's Python on the server.
        continue_on_error: Continue to later targets after a cell error. Defaults to false.

    Returns:
        Cell indices, IDs, text, errors, image descriptors, and execution flags in request order.
        Each result's `output_indices` maps its preview to the original notebook outputs.
        If the batch started the kernel, only the first result has
        `fresh_kernel` set to true.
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
                except CellExecutionError:
                    # NBClient has already collected the outputs on the input cell.
                    executed = cell
                    failed = True
                # NBClient replaces outputs only when the cell runs.
                skipped = not failed and executed.get("outputs") is previous_outputs
                outputs, output_indices, outputs_truncated = cell_output_preview(executed)
                yield ExecutedCell(
                    index=index,
                    cell_id=cast(str, executed["id"]),
                    outputs=outputs,
                    outputs_truncated=outputs_truncated,
                    fresh_kernel=started and offset == 0,
                    skipped=skipped,
                    failed=failed,
                    output_indices=output_indices,
                )
                if failed and not continue_on_error:
                    break


async def stop_kernel(ctx: Context, path: str) -> StoppedKernel:
    """Stop the notebook's kernel and discard its variables and imports.

    The next execution starts a fresh kernel on demand.

    Args:
        path: Path to the notebook whose kernel should stop.

    Returns:
        A result with `stopped` set to true if a kernel was stopped.
    """
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    async with notebook_lock(notebook_path):
        return StoppedKernel(await pool.stop(notebook_path))


async def interrupt_kernel(ctx: Context, path: str) -> InterruptedKernel:
    """Interrupt the notebook's running kernel without stopping it.

    Sends a SIGINT-style interrupt so the currently executing cell stops.
    Variables and imports are preserved.

    Args:
        path: Path to the notebook whose kernel should interrupt.

    Returns:
        A result with `interrupted` set to true if a kernel was interrupted.
    """
    notebook_path = await run_sync(Path(path).resolve)
    validate_notebook_path(notebook_path)
    pool = cast(KernelPool, ctx.lifespan_context["kernels"])
    return InterruptedKernel(await pool.interrupt(notebook_path))
