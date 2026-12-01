from dataclasses import asdict
from json import dumps

from fastmcp import FastMCP
from fastmcp.resources import ResourceSecurity

from .notebook_cells import (
    CELL_URI_TEMPLATE,
    add_cell,
    edit_cell,
    read_cell,
    read_cells,
    remove_cell,
    remove_cells,
)

mcp = FastMCP("jupyter-notebook")
mcp.tool(read_cell)
mcp.tool(read_cells)
mcp.tool(add_cell)
mcp.tool(edit_cell)
mcp.tool(remove_cell)
mcp.tool(remove_cells)


@mcp.resource(
    CELL_URI_TEMPLATE,
    mime_type="application/json",
    security=ResourceSecurity(exempt_params={"path"}),
)
def cell_resource(cell_id: str, path: str) -> str:
    """Read a notebook cell by ID, including its source hash for edits or removals."""
    return dumps(asdict(read_cell(path, cell_id=cell_id)))


def main() -> None:
    mcp.run()
