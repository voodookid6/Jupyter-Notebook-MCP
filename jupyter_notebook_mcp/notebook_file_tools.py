from base64 import b64decode, b64encode
from dataclasses import dataclass, field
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
    index: int = field(metadata={"description": "Zero-based position of the Markdown cell."})
    level: int = field(metadata={"description": "Markdown heading level from 1 to 6."})
    title: str


@dataclass(frozen=True)
class NotebookOverview:
    cell_count: int
    headings: list[NotebookHeading]
    description: str | None = field(metadata={"description": "Full source of cell 0 if it is Markdown, otherwise null."})


@dataclass(frozen=True)
class EditedCell(CellVersion):
    diff: str = field(metadata={"description": "Unified diff from the previous source to the replacement source."})


@dataclass(frozen=True)
class RemovedCell:
    index: int = field(metadata={"description": "Zero-based cell position before removal."})
    cell_id: str


@dataclass(frozen=True)
class MovedCell:
    old_index: int = field(metadata={"description": "Zero-based cell position before the move."})
    new_index: int = field(metadata={"description": "Final zero-based cell position after the move."})
    cell_id: str


async def create_notebook(path: str) -> CreatedNotebook:
    """Create an empty notebook at an unused path and return its absolute path.

    Args:
        path: New .ipynb path in an existing directory.
    """
    return CreatedNotebook(str(await create_notebook_file(path)))


async def notebook_overview(path: str) -> NotebookOverview:
    """Return the cell count and first top-level heading per Markdown cell in notebook order.

    The description is the full source of cell 0 when it is Markdown.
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
    """Read a cell's full source and `content_hash`. Provide exactly one selector.

    `output_count` includes all saved outputs. Preview entries map to the
    original `output_indices`. `outputs_truncated` describes budget clipping,
    and `outputs_filtered` describes deliberate omissions from the preview.

    Args:
        index: Zero-based cell position.
        cell_id: Cell ID.
        include_outputs: Include saved text, errors, and image descriptors.
        max_output_chars: Compact output JSON character budget, at least 2.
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
    """Read full cell sources and hashes in request order. Provide either `indices` or `cell_ids`.

    Args:
        indices: Zero-based cell positions.
        cell_ids: Cell IDs.
        include_outputs: Include a bounded preview per cell with original output indices.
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
    mime_type: str | None = None,
    output_hash: str | None = None,
    offset: int = 0,
    length: int | None = None,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellOutput:
    """Page through one saved output. Provide exactly one cell selector.

    Pass `next_offset` as `offset` and reuse `output_hash` to detect changed
    output between pages. Error pages contain the name,
    message, and traceback in order. Images yield MIME descriptors. Each call
    reads the current saved output. `text_mime_types` lists representations that
    can be requested explicitly. `output` is null when no preview is available.

    Args:
        output_index: Original zero-based output position.
        index: Zero-based cell position.
        cell_id: Cell ID.
        mime_type: Exact representation from text_mime_types. Omit for the default preview.
        output_hash: Hash returned by an earlier page of the same output and MIME type.
        offset: Zero-based text character position.
        length: Maximum text characters to return, if set.
        max_output_chars: Compact output JSON character budget, at least 2.
    """
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if length is not None and length < 1:
        raise ValueError("length must be positive")
    if max_output_chars < 2:
        raise ValueError("max_output_chars must be at least 2")
    async with open_cells(path) as (_, cells):
        position = cell_index(cells, index, cell_id)
        return cell_output_page(
            position, cells[position], output_index, offset, length, max_output_chars,
            mime_type=mime_type, output_hash=output_hash,
        )


async def read_cell_image(
    path: str,
    output_index: int,
    mime_type: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> ToolResult:
    """Retrieve one native MCP image only when needed. Provide exactly one cell selector.

    Args:
        output_index: Original zero-based output position.
        mime_type: Exact MIME type from the image descriptor.
        index: Zero-based cell position.
        cell_id: Cell ID.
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
    """Insert a cell before one selector, or append when both selectors are omitted.

    Args:
        source: Full source of the new cell.
        index: Zero-based insertion position. The cell count appends.
        cell_id: ID of the anchor cell.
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
    """Replace a cell's full source and return its new hash and diff. Provide exactly one selector.

    Args:
        source: Complete replacement source.
        content_hash: Hash of the source your edit is based on.
        index: Zero-based cell position.
        cell_id: Cell ID.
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
    """Clear a code cell's saved outputs and reset its execution count. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    cleared = await clear_outputs(path, [CellTarget(content_hash, index=index, cell_id=cell_id)])
    return cleared[0]


async def clear_outputs(path: str, targets: list[CellTarget]) -> list[CellVersion]:
    """Clear saved outputs and reset execution counts in one save after validating every target.

    Results follow request order.

    Args:
        targets: Nonempty list of distinct code cells, each with one selector and its current source hash.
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
    """Move one cell and return its old and new positions. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        new_index: Final zero-based position, from 0 through the cell count minus 1.
        index: Zero-based cell position.
        cell_id: Cell ID.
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
    """Remove one cell and return its ID and former position. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    removed = await remove_cells(path, [CellTarget(content_hash, index=index, cell_id=cell_id)])
    return removed[0]


async def remove_cells(path: str, targets: list[CellTarget]) -> list[RemovedCell]:
    """Remove cells in one save after validating every target. Results follow request order.

    Args:
        targets: Nonempty list of distinct cells, each with one selector and its current source hash.
    """
    if not targets:
        raise ValueError("Provide at least one cell to remove")
    async with open_cells(path, write=True) as (_, cells):
        selected = checked_cells(cells, targets)
        cells[:] = [cell for position, cell in enumerate(cells) if position not in selected]
        return [RemovedCell(position, cast(str, cell["id"])) for position, cell in selected.items()]
