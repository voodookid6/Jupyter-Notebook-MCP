import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import unified_diff
from json import dumps
from typing import cast

from markdown_it import MarkdownIt
from nbformat import NotebookNode

from ._notebook_store import (
    DEFAULT_MAX_OUTPUT_CHARS,
    CellResult,
    CellTarget,
    CellType,
    cell_index,
    cell_result,
    checked_cell_index,
    checked_cells,
    create_notebook_file,
    notebook_format,
    open_cells,
)


_markdown = MarkdownIt("commonmark")
_MAX_SEARCH_MATCHES = 100
_MAX_SEARCH_LINE_LENGTH = 500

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
class CellSearchMatch:
    index: int
    cell_id: str
    line_number: int
    line: str
    output_index: int | None
    line_truncated: bool


@dataclass(frozen=True)
class CellSearchResult:
    matches: list[CellSearchMatch]
    truncated: bool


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
) -> CellResult:
    """Read one cell from an existing Jupyter notebook.

    Provide exactly one of `index` or `cell_id`. The result includes the cell's
    index, ID, type, data, MCP resource URI, and source `content_hash` for
    `edit_cell` or `remove_cell`. Set `include_outputs` to include stored outputs.

    Args:
        path: Path to an existing .ipynb file on the server.
        index: Zero-based position of the cell to read.
        cell_id: ID of the cell to read, as returned by a previous tool call.
        include_outputs: Include stored code cell outputs. Defaults to false.
        max_output_chars: Character budget for the compact output JSON, at least 2.
            Set a larger value to read more saved output.

    Returns:
        The cell data, index, ID, type, resource URI, and source hash. The
        `outputs_truncated` field indicates when the output preview was shortened.
    """
    if max_output_chars < 2:
        raise ValueError("max_output_chars must be at least 2")
    async with open_cells(path) as (notebook_path, cells):
        position = cell_index(cells, index, cell_id)
        return cell_result(
            notebook_path, position, cells[position],
            include_outputs=include_outputs, max_output_chars=max_output_chars,
        )


async def read_cells(
    path: str,
    indices: list[int] | None = None,
    cell_ids: list[str] | None = None,
    *,
    include_outputs: bool = False,
) -> list[CellResult]:
    """Read several cells from the same notebook in the order requested.

    Provide either `indices` or `cell_ids`. Each result includes the cell's
    index, ID, type, data, resource URI, and source hash for edits or removals.

    Args:
        path: Path to an existing .ipynb file on the server.
        indices: Zero-based positions of the cells to read.
        cell_ids: IDs of the cells to read.
        include_outputs: Include stored code cell outputs. Defaults to false.

    Returns:
        The cell data, selectors, resource URI, and source hash for each target, in request order.
        Included outputs use the default preview limit for each cell.
    """
    if (indices is None) == (cell_ids is None):
        raise ValueError("Provide exactly one of indices or cell_ids")
    async with open_cells(path) as (notebook_path, cells):
        if indices is not None:
            positions = [cell_index(cells, index, None) for index in indices]
        else:
            positions = [cell_index(cells, None, cell_id) for cell_id in (cell_ids or [])]
        return [
            cell_result(notebook_path, position, cells[position], include_outputs=include_outputs)
            for position in positions
        ]


def _output_search_text(output: NotebookNode) -> str:
    if output["output_type"] == "stream":
        return cast(str, output["text"])
    if output["output_type"] == "error":
        traceback = cast(list[str], output["traceback"])
        return "\n".join([f"{output['ename']}: {output['evalue']}", *traceback])

    parts: list[str] = []
    for mime_type, value in cast(dict[str, object], output.get("data", {})).items():
        if mime_type == "application/json" or mime_type.endswith("+json"):
            parts.append(dumps(value, ensure_ascii=False, indent=2))
        elif mime_type.startswith("text/") and isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def _cell_search_text(cell: NotebookNode, search_outputs: bool) -> Iterator[tuple[int | None, str]]:
    yield None, cast(str, cell["source"])
    if search_outputs:
        for output_index, output in enumerate(cast(list[NotebookNode], cell.get("outputs", []))):
            yield output_index, _output_search_text(output)


async def search_cells(
    path: str,
    query: str,
    *,
    indices: list[int] | None = None,
    cell_ids: list[str] | None = None,
    search_outputs: bool = False,
    limit: int = 20,
    regex: bool = False,
    case_sensitive: bool = False,
) -> CellSearchResult:
    """Find lines matching literal text or a regular expression in a notebook.

    Search is case-insensitive by default. Results are ordered by cell, with source
    lines before saved outputs for each cell. Line numbers are one-based
    within the source or output text. Output indices are zero-based and
    null for source matches. Long lines are clipped around the match. Provide
    either indices or cell IDs to restrict the search. Omit both to search all
    cells. An empty list selects no cells.

    Args:
        path: Path to an existing .ipynb file on the server.
        query: Nonempty text or a Python regular expression to match within a line.
        indices: Zero-based positions of the cells to search.
        cell_ids: IDs of the cells to search.
        search_outputs: Also search saved stream, error, text, and JSON output. Defaults to false.
        limit: Maximum matching lines to return, from 1 to 100. Defaults to 20.
        regex: Interpret the query as a regular expression. Defaults to false.
        case_sensitive: Match letter case. Defaults to false.

    Returns:
        Matches with cell indices and IDs. `truncated` indicates additional matching lines.
    """
    if not query:
        raise ValueError("Search query must not be empty")
    if not 1 <= limit <= _MAX_SEARCH_MATCHES:
        raise ValueError(f"Search limit must be between 1 and {_MAX_SEARCH_MATCHES}")

    if indices is not None and cell_ids is not None:
        raise ValueError("Provide either indices or cell_ids")

    try:
        pattern = re.compile(query if regex else re.escape(query), 0 if case_sensitive else re.IGNORECASE)
    except re.error as error:
        raise ValueError(f"Invalid regular expression: {error}") from error
    matches: list[CellSearchMatch] = []
    async with open_cells(path) as (_, cells):
        positions: Sequence[int] = range(len(cells))
        if indices is not None:
            positions = sorted({cell_index(cells, index, None) for index in indices})
        elif cell_ids is not None:
            positions = sorted({cell_index(cells, None, cell_id) for cell_id in cell_ids})
        for index in positions:
            cell = cells[index]
            cell_id = cast(str, cell["id"])
            for output_index, text in _cell_search_text(cell, search_outputs):
                for line_number, line in enumerate(text.splitlines(), start=1):
                    hit = pattern.search(line)
                    if hit is None:
                        continue
                    if len(matches) == limit:
                        return CellSearchResult(matches, truncated=True)
                    line_truncated = len(line) > _MAX_SEARCH_LINE_LENGTH
                    if line_truncated:
                        context = max(0, (_MAX_SEARCH_LINE_LENGTH - len(hit[0])) // 2)
                        start = min(max(0, hit.start() - context), len(line) - _MAX_SEARCH_LINE_LENGTH)
                        line = line[start:start + _MAX_SEARCH_LINE_LENGTH]
                    matches.append(CellSearchMatch(index, cell_id, line_number, line, output_index, line_truncated))
    return CellSearchResult(matches, truncated=False)


async def add_cell(
    path: str,
    source: str,
    cell_type: CellType = "code",
    index: int | None = None,
    cell_id: str | None = None,
) -> CellResult:
    """Insert a cell into an existing Jupyter notebook and save it.

    Provide either `index` or `cell_id` to insert before a cell. Omit both to
    append. The result includes the new cell's index, ID, type, data, MCP
    resource URI, and source `content_hash` for `edit_cell` or `remove_cell`.

    Args:
        path: Path to an existing .ipynb file on the server.
        source: Full text of the new cell.
        cell_type: Cell kind. Use code, markdown, or raw. Defaults to code.
        index: Zero-based insertion position. Use the cell count to append.
        cell_id: ID of the existing cell to insert before.

    Returns:
        The new cell data, index, ID, type, resource URI, and source hash.
    """
    async with open_cells(path, write=True) as (notebook_path, cells):
        end = len(cells)
        if cell_id is None and (index is None or index == end):
            position = end
        else:
            position = cell_index(cells, index, cell_id)
        cell = cell_constructors[cell_type](source)
        cells.insert(position, cell)
        return cell_result(notebook_path, position, cell)


async def edit_cell(
    path: str,
    source: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> CellResult:
    """Replace the full source of one existing cell and save the notebook.

    Provide exactly one of `index` or `cell_id` and the hash of the version
    your edit is based on. If the cell has changed, read it again before
    editing. The result includes the updated cell and its new hash.

    Args:
        path: Path to an existing .ipynb file on the server.
        source: Complete replacement text for the cell's source.
        content_hash: Hash of the cell source your edit is based on.
        index: Zero-based position of the cell to edit.
        cell_id: ID of the cell to edit, as returned by a previous tool call.

    Returns:
        The updated cell data, index, ID, type, resource URI, and new source hash,
        plus a `diff` of old vs new source.
    """
    async with open_cells(path, write=True) as (notebook_path, cells):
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
        return cell_result(notebook_path, position, cell, diff=diff)


async def clear_output(
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
) -> CellResult:
    """Clear one code cell's saved outputs and reset its execution count.

    Args:
        path: Path to an existing .ipynb file on the server.
        content_hash: Current hash of the cell source.
        index: Zero-based position of the cell. Provide this or cell_id.
        cell_id: ID of the cell. Provide this or index.
    """
    cleared = await clear_outputs(path, [CellTarget(content_hash, index=index, cell_id=cell_id)])
    return cleared[0]


async def clear_outputs(path: str, targets: list[CellTarget]) -> list[CellResult]:
    """Clear saved outputs and reset execution counts for multiple code cells.

    Each target needs an index or cell ID and its current content hash.
    All targets are validated before any outputs are cleared. The updated
    cells are returned in request order.

    Args:
        path: Path to an existing .ipynb file on the server.
        targets: Nonempty list of distinct code cells and their source hashes.
    """
    async with open_cells(path, write=True) as (notebook_path, cells):
        selected = checked_cells(cells, targets)
        if any(cell["cell_type"] != "code" for cell in selected.values()):
            raise ValueError("Only code cell outputs can be cleared")
        for cell in selected.values():
            cell["outputs"] = []
            cell["execution_count"] = None
        return [
            cell_result(notebook_path, index, cell, include_outputs=True)
            for index, cell in selected.items()
        ]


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
        new_index: Zero-based position to move the cell to.
        index: Zero-based position of the cell to move.
        cell_id: ID of the cell to move, as returned by a previous tool call.

    Returns:
        The moved cell's ID, old index, and new index.
    """
    async with open_cells(path, write=True) as (notebook_path, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        if not 0 <= new_index <= len(cells):
            raise ValueError(f"Cell index out of range: {new_index}")
        cell = cells.pop(position)
        cells.insert(new_index, cell)
        return MovedCell(position, new_index, cast(str, cell["id"]))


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
