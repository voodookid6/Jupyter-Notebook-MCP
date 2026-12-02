from base64 import b64decode, b64encode
from dataclasses import dataclass
from difflib import unified_diff
from typing import cast

from fastmcp.tools import ToolResult
from markdown_it import MarkdownIt
from mcp.types import ImageContent

from ._notebook_store import (
    DEFAULT_MAX_OUTPUT_CHARS,
    CellVersion,
    CellTarget,
    CellType,
    ReadCellOutput,
    ReadCellResult,
    cell_index,
    cell_output_at,
    cell_output_page,
    cell_version,
    checked_cell_index,
    checked_cells,
    create_notebook_file,
    notebook_format,
    open_cells,
    read_cell_result,
)


_markdown = MarkdownIt("commonmark")

cell_constructors = {
    "code": notebook_format.v4.new_code_cell,
    "markdown": notebook_format.v4.new_markdown_cell,
    "raw": notebook_format.v4.new_raw_cell,
}


@dataclass(frozen=True)
class CreatedNotebook:
    path: str


@dataclass(frozen=True)
class NotebookHeading:
    index: int
    level: int
    title: str


@dataclass(frozen=True)
class NotebookOverview:
    cell_count: int
    headings: list[NotebookHeading]
    description: str | None


@dataclass(frozen=True)
class EditedCell(CellVersion):
    diff: str


@dataclass(frozen=True)
class RemovedCell:
    index: int
    cell_id: str


@dataclass(frozen=True)
class MovedCell:
    old_index: int
    new_index: int
    cell_id: str


async def create_notebook(path: str) -> CreatedNotebook:
    """Create an empty Jupyter notebook and return its absolute path.

    The parent directory must exist. The requested filename must be unused.

    Args:
        path: Path for the new .ipynb file on the server.

    Returns:
        The absolute path of the created notebook.
    """
    return CreatedNotebook(str(await create_notebook_file(path)))


async def notebook_overview(path: str) -> NotebookOverview:
    """Return the total cell count and section headings of a Jupyter notebook.

    Include the first top-level heading from each Markdown cell in notebook
    order. Each entry includes the zero-based cell index, heading level, and
    title. The description is the full source of cell 0 if it is Markdown,
    otherwise null.

    Args:
        path: Path to an existing .ipynb file on the server.
    """
    async with open_cells(path) as (_, cells):
        description = None
        headings: list[NotebookHeading] = []
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "markdown":
                continue
            source = cast(str, cell["source"])
            if index == 0:
                description = source
            tokens = _markdown.parse(source)
            for position, token in enumerate(tokens):
                if token.type != "heading_open" or token.level != 0:
                    continue
                inline = tokens[position + 1]
                title = "".join(
                    " " if part.type in {"softbreak", "hardbreak"} else part.content
                    for part in inline.children or []
                    if part.type in {"text", "code_inline", "image", "softbreak", "hardbreak"}
                ).strip()
                headings.append(NotebookHeading(index, int(token.tag[1:]), title))
                break
        return NotebookOverview(len(cells), headings, description)


async def read_cell(
    path: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    include_outputs: bool = False,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellResult:
    """Read one cell from an existing Jupyter notebook.

    Provide exactly one of `index` or `cell_id`. The result includes the cell's
    index, ID, type, data, MCP resource URI, and source `content_hash` for
    `edit_cell` or `remove_cell`. Set `include_outputs` to include stored outputs.

    Args:
        path: Path to an existing .ipynb file on the server.
        index: Zero-based position of the cell to read.
        cell_id: ID of the cell to read, as returned by a previous tool call.
        include_outputs: Include text, errors, and image descriptors from saved outputs. Defaults to false.
        max_output_chars: Character budget for the compact output JSON, at least 2.
            Set a larger value to read more saved output.

    Returns:
        The cell data, index, ID, type, resource URI, and source hash. The
        `outputs_truncated` field indicates when the output preview was shortened.
        `output_indices` gives the original zero-based notebook index of each
        entry in `cell.outputs`. Use `read_cell_output` to page through one output
        or `read_cell_image` when the image itself is needed.
    """
    if max_output_chars < 2:
        raise ValueError("max_output_chars must be at least 2")
    async with open_cells(path) as (notebook_path, cells):
        position = cell_index(cells, index, cell_id)
        return read_cell_result(
            notebook_path, position, cells[position],
            include_outputs=include_outputs, max_output_chars=max_output_chars
        )


async def read_cells(
    path: str,
    indices: list[int] | None = None,
    cell_ids: list[str] | None = None,
    *,
    include_outputs: bool = False,
) -> list[ReadCellResult]:
    """Read several cells from the same notebook in the order requested.

    Provide either `indices` or `cell_ids`. Each result includes the cell's
    index, ID, type, data, resource URI, and source hash for edits or removals.

    Args:
        path: Path to an existing .ipynb file on the server.
        indices: Zero-based positions of the cells to read.
        cell_ids: IDs of the cells to read.
        include_outputs: Include text, errors, and image descriptors from saved outputs. Defaults to false.

    Returns:
        The cell data, selectors, resource URI, and source hash for each target, in request order.
        Included outputs use the default preview limit for each cell. Each result's
        `output_indices` maps its preview to the original notebook outputs.
    """
    if (indices is None) == (cell_ids is None):
        raise ValueError("Provide exactly one of indices or cell_ids")
    async with open_cells(path) as (notebook_path, cells):
        if indices is not None:
            positions = [cell_index(cells, index, None) for index in indices]
        else:
            positions = [cell_index(cells, None, cell_id) for cell_id in (cell_ids or [])]
        return [
            read_cell_result(notebook_path, position, cells[position], include_outputs=include_outputs)
            for position in positions
        ]


async def read_cell_output(
    path: str,
    output_index: int,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    offset: int = 0,
    length: int | None = None,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellOutput:
    """Read one saved output by its original index, with a bounded page of text.

    Provide exactly one cell selector. Images are represented by MIME descriptors.
    Errors are paged as text, starting with the error name and message, followed
    by the saved traceback. Each call reads the current saved output.

    Args:
        path: Path to an existing .ipynb file on the server.
        output_index: Zero-based position in the cell's saved outputs.
        index: Zero-based position of the cell.
        cell_id: ID of the cell.
        offset: Zero-based character position within the output text. Defaults to 0.
        length: Optional maximum number of text characters to return.
        max_output_chars: Budget for the compact output JSON. Defaults to 1,000.

    Returns:
        The cell and output identifiers, the output page, and `next_offset` for
        the next page. `next_offset` is null at the end. `output` is null when the
        saved output has neither plain text, an error, nor an image descriptor.
    """
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if length is not None and length < 1:
        raise ValueError("length must be positive")
    if max_output_chars < 2:
        raise ValueError("max_output_chars must be at least 2")
    async with open_cells(path) as (_, cells):
        position = cell_index(cells, index, cell_id)
        return cell_output_page(position, cells[position], output_index, offset, length, max_output_chars)


async def read_cell_image(
    path: str,
    output_index: int,
    mime_type: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> ToolResult:
    """Retrieve one saved image as native MCP image content. Call only when the image itself is needed.

    Provide exactly one cell selector. Use the original output index and the MIME
    type listed in the preview's image descriptor.

    Args:
        path: Path to an existing .ipynb file on the server.
        output_index: Zero-based position in the cell's saved outputs.
        mime_type: Exact image MIME type to retrieve, such as image/png.
        index: Zero-based position of the cell.
        cell_id: ID of the cell.
    """
    if not mime_type.startswith("image/"):
        raise ValueError("An image MIME type is required")
    async with open_cells(path) as (_, cells):
        cell = cells[cell_index(cells, index, cell_id)]
        image = cell_output_at(cell, output_index).get("data", {}).get(mime_type)
        if not isinstance(image, str) or not image:
            raise ValueError(f"Output {output_index} has no saved {mime_type} image")

    if mime_type == "image/svg+xml":
        encoded = b64encode(image.encode("utf-8")).decode("ascii")
    else:
        encoded = "".join(image.split())
        try:
            if not b64decode(encoded, validate=True):
                raise ValueError("Empty image data")
        except ValueError as error:
            raise ValueError(f"Output {output_index} has invalid base64 for {mime_type}") from error
    return ToolResult(content=[ImageContent(type="image", mime_type=mime_type, data=encoded)])


async def add_cell(
    path: str,
    source: str,
    cell_type: CellType = "code",
    index: int | None = None,
    cell_id: str | None = None,
) -> CellVersion:
    """Insert a cell into an existing Jupyter notebook and save it.

    Provide either `index` or `cell_id` to insert before a cell. Omit both to
    append. The result includes the new cell's index, ID, and source hash.

    Args:
        path: Path to an existing .ipynb file on the server.
        source: Full text of the new cell.
        cell_type: Cell kind. Use code, markdown, or raw. Defaults to code.
        index: Zero-based insertion position. Use the cell count to append.
        cell_id: ID of the existing cell to insert before.

    Returns:
        The new cell's index, ID, and source hash.
    """
    async with open_cells(path, write=True) as (_, cells):
        end = len(cells)
        if cell_id is None and (index is None or index == end):
            position = end
        else:
            position = cell_index(cells, index, cell_id)
        cell = cell_constructors[cell_type](source)
        cells.insert(position, cell)
        return cell_version(position, cell)


async def edit_cell(
    path: str,
    source: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> EditedCell:
    """Replace the full source of one existing cell and save the notebook.

    Provide exactly one of `index` or `cell_id` and the hash of the version
    your edit is based on. If the cell has changed, read it again before
    editing. The result includes the cell's new source hash.

    Args:
        path: Path to an existing .ipynb file on the server.
        source: Complete replacement text for the cell's source.
        content_hash: Hash of the cell source your edit is based on.
        index: Zero-based position of the cell to edit.
        cell_id: ID of the cell to edit, as returned by a previous tool call.

    Returns:
        The cell's index, ID, new source hash, and a source `diff`.
    """
    async with open_cells(path, write=True) as (_, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        cell = cells[position]
        old_source = cast(str, cell["source"])
        cell["source"] = source
        diff = "".join(
            unified_diff(
                old_source.splitlines(keepends=True),
                source.splitlines(keepends=True),
                fromfile=f"cell/{cell['id']}",
                tofile=f"cell/{cell['id']}",
                lineterm="",
            )
        )
        version = cell_version(position, cell)
        return EditedCell(version.index, version.cell_id, version.content_hash, diff)


async def clear_output(
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> CellVersion:
    """Clear one code cell's saved outputs and reset its execution count.

    Args:
        path: Path to an existing .ipynb file on the server.
        content_hash: Current hash of the cell source.
        index: Zero-based position of the cell. Provide this or cell_id.
        cell_id: ID of the cell. Provide this or index.
    """
    cleared = await clear_outputs(path, [CellTarget(content_hash, index=index, cell_id=cell_id)])
    return cleared[0]


async def clear_outputs(path: str, targets: list[CellTarget]) -> list[CellVersion]:
    """Clear saved outputs and reset execution counts for multiple code cells.

    Each target needs an index or cell ID and its current content hash.
    All targets are validated before any outputs are cleared. Cell indices, IDs,
    and source hashes are returned in request order.

    Args:
        path: Path to an existing .ipynb file on the server.
        targets: Nonempty list of distinct code cells and their source hashes.
    """
    async with open_cells(path, write=True) as (_, cells):
        selected = checked_cells(cells, targets)
        if any(cell["cell_type"] != "code" for cell in selected.values()):
            raise ValueError("Only code cell outputs can be cleared")
        for cell in selected.values():
            cell["outputs"] = []
            cell["execution_count"] = None
        return [cell_version(index, cell) for index, cell in selected.items()]


async def move_cell(
    path: str,
    content_hash: str,
    new_index: int,
    index: int | None = None,
    cell_id: str | None = None,
) -> MovedCell:
    """Move one cell to a new position and save the notebook.

    Provide exactly one of `index` or `cell_id` and the current source hash.
    The result contains the cell's ID and its former and new indices.

    Args:
        path: Path to an existing .ipynb file on the server.
        content_hash: Hash of the cell source your move is based on.
        new_index: Final zero-based position, from 0 through the cell count minus 1.
        index: Zero-based position of the cell to move.
        cell_id: ID of the cell to move, as returned by a previous tool call.

    Returns:
        The moved cell's ID, old index, and new index.
    """
    async with open_cells(path, write=True) as (_, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        destination = cell_index(cells, new_index, None)
        cell = cells.pop(position)
        cells.insert(destination, cell)
        return MovedCell(position, destination, cast(str, cell["id"]))


async def remove_cell(
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> RemovedCell:
    """Remove one cell and save the notebook.

    Provide exactly one of `index` or `cell_id` and the current source hash.
    The result contains the removed cell's ID and its former index.

    Args:
        path: Path to an existing .ipynb file on the server.
        content_hash: Hash of the cell source your removal is based on.
        index: Zero-based position of the cell to remove.
        cell_id: ID of the cell to remove, as returned by a previous tool call.

    Returns:
        The removed cell's ID and its original index.
    """
    removed = await remove_cells(path, [CellTarget(content_hash, index=index, cell_id=cell_id)])
    return removed[0]


async def remove_cells(path: str, targets: list[CellTarget]) -> list[RemovedCell]:
    """Remove several cells from the same notebook in one save.

    Each target needs an `index` or `cell_id` and its current `content_hash`.
    All targets must be distinct and valid for the batch to be saved. Results
    give the removed IDs and their original indices in request order.

    Args:
        path: Path to an existing .ipynb file on the server.
        targets: Nonempty list of cells to remove and their source hashes.

    Returns:
        Removed cell IDs and original indices, in request order.
    """
    if not targets:
        raise ValueError("Provide at least one cell to remove")
    async with open_cells(path, write=True) as (_, cells):
        selected = checked_cells(cells, targets)
        cells[:] = [cell for position, cell in enumerate(cells) if position not in selected]
        return [RemovedCell(position, cast(str, cell["id"])) for position, cell in selected.items()]
