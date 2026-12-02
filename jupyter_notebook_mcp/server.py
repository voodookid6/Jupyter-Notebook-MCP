from dataclasses import asdict
from json import dumps

from fastmcp import FastMCP
from fastmcp.resources import ResourceSecurity

from ._kernel_pool import kernel_lifespan
from ._notebook_store import CELL_URI_TEMPLATE
from .notebook_cell_executions import (
    execute_cell,
    execute_cells,
    interrupt_kernel,
    stop_kernel,
)
from .notebook_file_tools import (
    add_cell,
    clear_output,
    clear_outputs,
    create_notebook,
    edit_cell,
    move_cell,
    notebook_overview,
    read_cell,
    read_cell_image,
    read_cell_output,
    read_cells,
    remove_cell,
    remove_cells
)

from ._cell_search import search_cells



mcp = FastMCP("jupyter-notebook", lifespan=kernel_lifespan)
mcp.tool(create_notebook)
mcp.tool(notebook_overview)
mcp.tool(read_cell)
mcp.tool(read_cells)
mcp.tool(read_cell_output)
mcp.tool(read_cell_image)
mcp.tool(search_cells)
mcp.tool(add_cell)
mcp.tool(edit_cell)
mcp.tool(clear_output)
mcp.tool(clear_outputs)
mcp.tool(move_cell)
mcp.tool(remove_cell)
mcp.tool(remove_cells)
executed_cell_schema = mcp.add_tool(execute_cell).output_schema
assert executed_cell_schema is not None
# FastMCP consumes the generator into a list. Wrap it in an MCP structured result.
mcp.tool(execute_cells, output_schema={
    "type": "object",
    "properties": {"result": {"type": "array", "items": executed_cell_schema}},
    "required": ["result"],
    "x-fastmcp-wrap-result": True,
})
mcp.tool(interrupt_kernel)
mcp.tool(stop_kernel)


@mcp.resource(
    CELL_URI_TEMPLATE,
    mime_type="application/json",
    security=ResourceSecurity(exempt_params={"path"}),
)
async def cell_resource(cell_id: str, path: str) -> str:
    """Read a notebook cell by ID, including its source hash for edits, removals, or execution."""
    return dumps(asdict(await read_cell(path, cell_id=cell_id)))


def main() -> None:
    mcp.run()
