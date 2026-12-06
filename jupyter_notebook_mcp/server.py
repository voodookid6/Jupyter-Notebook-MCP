from argparse import SUPPRESS, ArgumentParser
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from json import dumps
from os import getenv
from sys import argv

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.resources import ResourceSecurity
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from fastmcp.tools.tool_transform import ArgTransform, forward_raw
from mcp.types import CallToolRequestParams, ToolAnnotations

from .kernel_management.kernel_pool import kernel_lifespan
from .notebook_data.file_store import ExecutionCellTarget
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
    CELL_URI_TEMPLATE,
    add_cell,
    clear_output,
    clear_outputs,
    create_notebook,
    create_notebook_with_key,
    edit_cell,
    lock_cell_to_allow_hashless_execution,
    move_cell,
    notebook_overview,
    notebook_overview_with_locks,
    read_cell,
    read_cell_audio,
    read_cell_image,
    read_cell_output,
    read_cells,
    remove_cell,
    remove_cells,
    unlock_cell_and_disallow_hashless_execution,
)
from .tools.search_tools import search_cells

_ALLOW_DIRECT_EXECUTE_FLAG = "--allow-direct-execute"
_ALLOW_MEDIA_TOOLS_FLAG = "--allow-media-tools"
_ENABLE_CELL_LOCKING_FLAG = "--enable-cell-locking"
_LEGACY_REQUIRE_NOTEBOOK_KEY_FLAG = "--require-notebook-key"

_INSTRUCTIONS = """Work with saved .ipynb files using paths on the server. Start with notebook_overview
for the notebook structure or search_cells to locate specific text. Use read_cell
or read_cells to inspect the full source of relevant cells.

Prefer cell IDs when positions may change. Pass the latest source content_hash
when editing, moving, removing, or clearing outputs.
After reviewing a cell's source from read_cell or read_cells, use the literal
content_hash argument shown in its content_hash_hint. The hash changes when
the source changes. Reuse the new hash returned by edit_cell without rereading.
If the hash is stale, reread the cell before retrying. edit_cell replaces the full source.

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


def _env_enabled(name: str) -> bool:
    return getenv(name, "").strip().lower() in {"1", "true"}


def _configure_notebook_key(tool: Tool) -> Tool:
    if not _cell_locking_enabled:
        return Tool.from_tool(tool, transform_args={"notebook_key": ArgTransform(hide=True)})

    async def call_with_key(**arguments: object) -> ToolResult:
        key = arguments.get("notebook_key")
        if not isinstance(key, str) or not key:
            raise ToolError("notebook_overview returns the notebook_key.")
        return await forward_raw(**arguments)

    return Tool.from_tool(
        tool, transform_fn=call_with_key, output_schema=tool.output_schema,
        transform_args={"notebook_key": ArgTransform(
            type=str, required=True,
            description="Stable key returned by create_notebook or notebook_overview for this path.",
        )},
    )


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_IDEMPOTENT_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_ADD = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_IDEMPOTENT_DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False,
)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)
_EXECUTE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True)

_cell_locking_enabled = (
    _ENABLE_CELL_LOCKING_FLAG in argv
    or _LEGACY_REQUIRE_NOTEBOOK_KEY_FLAG in argv
    or _env_enabled("JUPYTER_NOTEBOOK_MCP_ENABLE_CELL_LOCKING")
    or _env_enabled("JUPYTER_NOTEBOOK_MCP_REQUIRE_NOTEBOOK_KEY")
)


mcp = FastMCP(
    "jupyter-notebook", instructions=_INSTRUCTIONS, lifespan=kernel_lifespan,
    middleware=[_ExecutionTimeoutMiddleware()],
)


def _register_write_tool(fn: Callable[..., Awaitable[object]], annotations: ToolAnnotations) -> None:
    tool = _configure_notebook_key(Tool.from_function(fn, annotations=annotations))
    if not _cell_locking_enabled and tool.name in {"execute_cell", "execute_cells"}:
        schema = tool.parameters
        if tool.name == "execute_cells":
            schema["properties"]["targets"]["description"] = (
                "Nonempty list of code cell targets, each with one selector and its current source hash."
            )
            schema = schema["$defs"][ExecutionCellTarget.__name__]
            schema["properties"]["content_hash"] = {"type": "string"}
        else:
            schema["properties"]["content_hash"] = {"type": "string", "description": "Current source hash."}
        schema.setdefault("required", []).append("content_hash")
    mcp.add_tool(tool)


if not _cell_locking_enabled:
    mcp.tool(create_notebook, annotations=_IDEMPOTENT_WRITE)
    mcp.tool(notebook_overview, annotations=_READ_ONLY)
else:
    mcp.tool(create_notebook_with_key, name="create_notebook", annotations=_IDEMPOTENT_WRITE)
    mcp.tool(notebook_overview_with_locks, name="notebook_overview", annotations=_IDEMPOTENT_WRITE)
mcp.tool(read_cell, annotations=_READ_ONLY)
mcp.tool(read_cells, annotations=_READ_ONLY)
mcp.tool(read_cell_output, annotations=_READ_ONLY)
mcp.tool(search_cells, annotations=_READ_ONLY)
_register_write_tool(add_cell, _ADD)
_register_write_tool(edit_cell, _IDEMPOTENT_DESTRUCTIVE)
_register_write_tool(clear_output, _IDEMPOTENT_DESTRUCTIVE)
_register_write_tool(clear_outputs, _IDEMPOTENT_DESTRUCTIVE)
_register_write_tool(move_cell, _DESTRUCTIVE)
_register_write_tool(remove_cell, _DESTRUCTIVE)
_register_write_tool(remove_cells, _DESTRUCTIVE)
_register_write_tool(set_kernel_spec, _IDEMPOTENT_DESTRUCTIVE)
_register_write_tool(execute_cell, _EXECUTE)
_register_write_tool(execute_cells, _EXECUTE)
mcp.tool(kernel_status, annotations=_READ_ONLY)
mcp.tool(interrupt_kernel, annotations=_DESTRUCTIVE)
mcp.tool(stop_kernel, annotations=_IDEMPOTENT_DESTRUCTIVE)


def _configure_optional_tools(*, allow_media: bool = False, allow_direct_execute: bool = False) -> None:
    instructions = _INSTRUCTIONS
    if _cell_locking_enabled:
        _register_write_tool(lock_cell_to_allow_hashless_execution, _IDEMPOTENT_DESTRUCTIVE)
        _register_write_tool(unlock_cell_and_disallow_hashless_execution, _IDEMPOTENT_DESTRUCTIVE)
        instructions += (
            "\n\nThe notebook key is a knowledge check. Use notebook_overview to understand what the notebook does "
            "and get its key. For a new notebook, get the key from create_notebook. "
            "Lock reviewed setup or validation cells for repeat runs or handoff. A valid lock lets you or the next "
            "agent run the cell without reading its source first. Start the cell with a short purpose comment so "
            "the overview shows what it does. "
            "Unlock a cell before editing, removing, or shifting it. If a lock goes stale, unlock the cell and review "
            "its source before locking it again."
        )
    if allow_media:
        mcp.tool(read_cell_image, annotations=_READ_ONLY)
        mcp.tool(read_cell_audio, annotations=_READ_ONLY)
        instructions += (
            "\n\nTo retrieve media, use read_cell_image for descriptors in images or "
            "read_cell_audio for descriptors in audio. Pass the descriptor's MIME type and "
            "its output's original index."
        )
    if allow_direct_execute:
        _register_write_tool(execute_code, _EXECUTE)
        instructions += (
            "\n\nUse execute_code to send source directly to a notebook's kernel. "
            "Its outputs are returned as a bounded preview and are held in memory only."
        )
    mcp.instructions = instructions


_configure_optional_tools(
    allow_media=(
        _env_enabled("JUPYTER_NOTEBOOK_MCP_ALLOW_MEDIA_TOOLS")
        or _ALLOW_MEDIA_TOOLS_FLAG in argv
    ),
    allow_direct_execute=(
        _env_enabled("JUPYTER_NOTEBOOK_MCP_ALLOW_DIRECT_EXECUTE")
        or _ALLOW_DIRECT_EXECUTE_FLAG in argv
    ),
)


@mcp.resource(
    CELL_URI_TEMPLATE,
    mime_type="application/json",
    security=ResourceSecurity(exempt_params={"path"}),
)
async def cell_resource(cell_id: str, path: str) -> str:
    """Read a notebook cell by ID, including its source and content_hash_hint."""
    return dumps(asdict(await read_cell(path, cell_id=cell_id)))


def main() -> None:
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        _ALLOW_DIRECT_EXECUTE_FLAG, action="store_true",
        help="Allow code to run in a notebook's kernel without adding a cell.",
    )
    parser.add_argument(
        _ALLOW_MEDIA_TOOLS_FLAG, action="store_true",
        help="Expose the tools that return native MCP image and audio content.",
    )
    parser.add_argument(
        _ENABLE_CELL_LOCKING_FLAG, action="store_true",
        help="Enable cell locking for hashless execution and require notebook keys.",
    )
    parser.add_argument(_LEGACY_REQUIRE_NOTEBOOK_KEY_FLAG, action="store_true", help=SUPPRESS)
    parser.parse_args() # Validate CLI arguments; tools are configured at import time.
    mcp.run()
