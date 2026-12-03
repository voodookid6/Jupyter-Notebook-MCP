from argparse import ArgumentParser
from dataclasses import asdict
from json import dumps
from os import getenv
from sys import argv

from fastmcp import FastMCP
from fastmcp.resources import ResourceSecurity
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from mcp.types import CallToolRequestParams, ToolAnnotations

from .kernel_management.kernel_pool import kernel_lifespan
from .notebook_data.cell_search import search_cells
from .notebook_data.file_store import CELL_URI_TEMPLATE
from .tools.execution_tools import (
    NotebookExecutionToolError,
    execute_cell,
    execute_cells,
    execute_code,
    interrupt_kernel,
    kernel_status,
    set_kernel_spec,
    stop_kernel,
)
from .tools.file_tools import (
    add_cell,
    clear_output,
    clear_outputs,
    create_notebook,
    edit_cell,
    move_cell,
    notebook_overview,
    read_cell,
    read_cell_audio,
    read_cell_image,
    read_cell_output,
    read_cells,
    remove_cell,
    remove_cells,
)

_INSTRUCTIONS = """Work with saved .ipynb files using paths on the server. Start with notebook_overview
for the notebook structure or search_cells to locate specific text. Use read_cell
or read_cells to inspect the full source of relevant cells.

Prefer cell IDs when positions may change. Pass the latest source content_hash
when editing, moving, removing, clearing outputs, or executing a cell. If the
hash is stale, reread the cell before retrying. edit_cell replaces the full source.

Use set_kernel_spec once per notebook path to choose a Python executable or
Jupyter kernelspec if needed. Supply only its name for a registered kernel, or
include argv to launch a kernel for any language directly. An explicit Python executable must pass an
ipykernel import check. Use execute_cell for one code cell or execute_cells to
run each selected cell once in first-occurrence order. A kernel starts on
demand and is reused for that notebook, so variables and imports persist while
it is alive. fresh_kernel signals a new session, so rerun prerequisite cells
if needed.

Prefer small, focused cells that perform one logical step.
Avoid unnecessarily long-running cells. Increase the
execution timeout explicitly when an operation requires it.

Execution timeouts attempt to
interrupt the kernel and return a tool error with structured details and a
partial output preview. If kernel_reset is true, the kernel was stopped and its
variables and imports were lost. Use kernel_status to inspect an existing kernel,
interrupt_kernel to interrupt running code, or stop_kernel to wait for execution
to finish and discard the kernel and its state.

Execution saves outputs and returns bounded previews. An output_count of zero
means there is nothing to retrieve. Use the original zero-based indices in
output_indices to fetch previewed outputs. A saved output omitted from the
preview can still be fetched if its index is below output_count.
If outputs_filtered is true, the preview may omit some representations.
Use read_cell_output to page through saved text and list its text_mime_types.
For search matches with a mime_type, pass it to read_cell_output along with
output_index."""


class _ExecutionTimeoutMiddleware(Middleware):
    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        try:
            return await call_next(context)
        except NotebookExecutionToolError as error:
            return ToolResult(content=str(error), structured_content=error.details, is_error=True)


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_CREATE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_ADD = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_IDEMPOTENT_DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False,
)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)
_EXECUTE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True)

mcp = FastMCP(
    "jupyter-notebook", instructions=_INSTRUCTIONS, lifespan=kernel_lifespan, middleware=[_ExecutionTimeoutMiddleware()],
)
mcp.tool(create_notebook, annotations=_CREATE)
mcp.tool(notebook_overview, annotations=_READ_ONLY)
mcp.tool(read_cell, annotations=_READ_ONLY)
mcp.tool(read_cells, annotations=_READ_ONLY)
mcp.tool(read_cell_output, annotations=_READ_ONLY)
mcp.tool(search_cells, annotations=_READ_ONLY)
mcp.tool(add_cell, annotations=_ADD)
mcp.tool(edit_cell, annotations=_IDEMPOTENT_DESTRUCTIVE)
mcp.tool(clear_output, annotations=_IDEMPOTENT_DESTRUCTIVE)
mcp.tool(clear_outputs, annotations=_IDEMPOTENT_DESTRUCTIVE)
mcp.tool(move_cell, annotations=_DESTRUCTIVE)
mcp.tool(remove_cell, annotations=_DESTRUCTIVE)
mcp.tool(remove_cells, annotations=_DESTRUCTIVE)
mcp.tool(set_kernel_spec, annotations=_IDEMPOTENT_DESTRUCTIVE)
executed_cell_schema = mcp.add_tool(Tool.from_function(execute_cell, annotations=_EXECUTE)).output_schema
assert executed_cell_schema is not None
# FastMCP consumes the generator into a list. Wrap it in an MCP structured result.
mcp.tool(execute_cells, annotations=_EXECUTE, output_schema={
    "type": "object",
    "properties": {
        "result": {
            "type": "array",
            "items": executed_cell_schema,
            "description": (
                "One result per processed cell, in first-occurrence order. "
                "Each cell result can contain multiple entries in `outputs`. "
                "If execution stops on a cell error, all later targets are omitted."
            ),
        },
    },
    "required": ["result"],
    "x-fastmcp-wrap-result": True,
})
mcp.tool(kernel_status, annotations=_READ_ONLY)
mcp.tool(interrupt_kernel, annotations=_DESTRUCTIVE)
mcp.tool(stop_kernel, annotations=_IDEMPOTENT_DESTRUCTIVE)


def _env_enabled(name: str) -> bool:
    return getenv(name, "").strip().lower() in {"1", "true"}


def _argv_enabled(flag: str) -> bool:
    return flag in argv


def _configure_optional_tools(*, allow_media: bool = False, allow_direct_execute: bool = False) -> None:
    instructions = _INSTRUCTIONS
    if allow_media:
        mcp.tool(read_cell_image, annotations=_READ_ONLY)
        mcp.tool(read_cell_audio, annotations=_READ_ONLY)
        instructions += (
            "\n\nTo retrieve media, use read_cell_image for descriptors in images or "
            "read_cell_audio for descriptors in audio. Pass the descriptor's MIME type and "
            "its output's original index."
        )
    if allow_direct_execute:
        mcp.tool(execute_code, annotations=_EXECUTE)
        instructions += (
            "\n\nUse execute_code to send source directly to a notebook's kernel. "
            "Its outputs are returned as a bounded preview and are held in memory only."
        )
    mcp.instructions = instructions


_configure_optional_tools(
    allow_media=(
        _env_enabled("JUPYTER_NOTEBOOK_MCP_ALLOW_MEDIA_TOOLS")
        or _argv_enabled("--allow-media-tools")
    ),
    allow_direct_execute=(
        _env_enabled("JUPYTER_NOTEBOOK_MCP_ALLOW_DIRECT_EXECUTE")
        or _argv_enabled("--allow-direct-execute")
    ),
)


@mcp.resource(
    CELL_URI_TEMPLATE,
    mime_type="application/json",
    security=ResourceSecurity(exempt_params={"path"}),
)
async def cell_resource(cell_id: str, path: str) -> str:
    """Read a notebook cell by ID, including its source hash for edits, removals, or execution."""
    return dumps(asdict(await read_cell(path, cell_id=cell_id)))


def main() -> None:
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--allow-direct-execute", action="store_true",
        help="Allow code to run in a notebook's kernel without adding a cell.",
    )
    parser.add_argument(
        "--allow-media-tools", action="store_true",
        help="Expose the tools that return native MCP image and audio content.",
    )
    parser.parse_args() # Validate CLI arguments; tools are configured at import time.
    mcp.run()
