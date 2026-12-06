from base64 import b64decode, b64encode
from dataclasses import dataclass, field
from difflib import unified_diff
from io import StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from urllib.parse import quote

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from markdown_it import MarkdownIt
from mcp.types import AudioContent, ImageContent, TextContent
from nbformat import NotebookNode

from ..notebook_data.file_store import (
    EXECUTION_LOCK_METADATA_KEY,
    NOTEBOOK_KEY_METADATA_KEY,
    CellLockHeader,
    CellReference,
    CellTarget,
    CellType,
    CellVersion,
    HashlessExecutableCell,
    LockedCell,
    cell_identifier,
    cell_index,
    cell_lock_header,
    cell_source,
    cell_version,
    cells_executable_without_hash,
    checked_cell_index,
    checked_cells,
    create_notebook_file,
    new_notebook_key,
    notebook_cells,
    notebook_format,
    open_cells,
    open_notebook,
    record_execution_lock,
    remove_execution_lock,
)
from ..notebook_data.output_formatting import (
    DEFAULT_MAX_OUTPUT_CHARS,
    CellOutputPreview,
    ReadCellOutput,
    cell_output_at,
    cell_output_page,
    cell_output_preview,
    cell_outputs,
    saved_audio_data,
)

CELL_URI_TEMPLATE = "notebook://notebooks/{path}/cells/{cell_id}"
_markdown = MarkdownIt("commonmark")

_CELL_CONSTRUCTORS = MappingProxyType({
    "code": notebook_format.v4.new_code_cell,
    "markdown": notebook_format.v4.new_markdown_cell,
    "raw": notebook_format.v4.new_raw_cell,
})


@dataclass(frozen=True)
class CreatedNotebook:
    path: str


@dataclass(frozen=True)
class KeyedNotebook(CreatedNotebook):
    notebook_key: str = field(metadata={
        "description": "Stable key returned by create_notebook or notebook_overview for this path.",
    })


@dataclass(frozen=True)
class NotebookHeading:
    index: int = field(metadata={"description": "Zero-based position of the Markdown cell."})
    level: int = field(metadata={"description": "Markdown heading level from 1 to 6."})
    title: str


@dataclass(frozen=True)
class NotebookOverview:
    cell_count: int
    headings: list[NotebookHeading] = field(metadata={
        "description": "At most one entry per Markdown cell, for its first top-level heading. Entries are in notebook order.",
    })
    description: str | None = field(metadata={"description": "Full source of cell 0 if it is Markdown, otherwise null."})


@dataclass(frozen=True)
class NotebookOverviewWithLocks(KeyedNotebook, NotebookOverview):
    path: str = field(metadata={"description": "Absolute notebook path."})
    cells_executable_without_hash: list[HashlessExecutableCell] = field(metadata={
        "description": "Cells with valid execution locks. Execute these by cell_id without content_hash.",
    })
    cell_header: CellLockHeader | None = field(metadata={
        "description": "Cell ID and first-line purpose comment for the selected code cell, if it has a valid comment.",
    })


@dataclass(frozen=True)
class UnlockedCell:
    cell_id: str
    unlocked: bool


@dataclass(frozen=True)
class ReadCellResult(CellReference):
    content_hash_hint: str = field(metadata={
        "description": "Literal content_hash argument to pass after reviewing the cell source.",
    })
    cell_type: CellType
    cell: dict[str, object] = field(metadata={"description": "Cell data with full source and any requested output previews."})
    uri: str = field(metadata={"description": "MCP resource URI for this cell."})
    outputs_truncated: bool = field(
        default=False, metadata={"description": "True if the preview budget clipped or omitted an output."},
    )
    output_indices: list[int] = field(
        default_factory=list, metadata={"description": "Original zero-based index of each entry in cell.outputs, in preview order."},
    )
    output_count: int = field(default=0, metadata={"description": "Total number of saved outputs, including omitted outputs."})
    outputs_filtered: bool = field(
        default=False, metadata={"description": "True if the preview deliberately omitted MIME payloads or other output data."},
    )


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
    return CreatedNotebook(await _create_notebook(path))


async def create_notebook_with_key(path: str) -> KeyedNotebook:
    """Create an empty notebook at an unused path and return its absolute path.

    Args:
        path: New .ipynb path in an existing directory.
    """
    key = new_notebook_key()
    return KeyedNotebook(await _create_notebook(path, notebook_key=key), key)


async def _create_notebook(path: str, *, notebook_key: str | None = None) -> str:
    try:
        notebook_path = await create_notebook_file(path, notebook_key=notebook_key)
    except FileNotFoundError as error:
        raise ToolError(str(error)) from error
    return str(notebook_path)


async def notebook_overview(path: str) -> NotebookOverview:
    """Return the cell count and first top-level heading per Markdown cell in notebook order."""
    async with open_cells(path) as (_, cells):
        return _notebook_structure(cells)


async def notebook_overview_with_locks(
    path: str, *, index: int | None = None, cell_id: str | None = None,
) -> NotebookOverviewWithLocks:
    """Return notebook structure and cells that can execute without a hash. Optionally include one cell header.

    Save a notebook key on the first overview if the notebook has no key yet.

    Args:
        index: Zero-based position of the cell whose header to include.
        cell_id: ID of the cell whose header to include.
    """
    async with open_notebook(path, ensure_key=True) as (notebook_path, notebook):
        cells = notebook_cells(notebook)
        structure = _notebook_structure(cells)
        header = None
        if index is not None or cell_id is not None:
            position = cell_index(cells, index, cell_id)
            header = cell_lock_header(cells[position])
        return NotebookOverviewWithLocks(
            structure.cell_count, structure.headings, structure.description,
            path=str(notebook_path), notebook_key=notebook["metadata"][NOTEBOOK_KEY_METADATA_KEY],
            cells_executable_without_hash=cells_executable_without_hash(notebook), cell_header=header,
        )


def _notebook_structure(cells: list[NotebookNode]) -> NotebookOverview:
    description = None
    headings: list[NotebookHeading] = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "markdown":
            continue
        source = cell_source(cell)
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


async def lock_cell_to_allow_hashless_execution(
    path: str, cell_header: CellLockHeader, content_hash: str, *, notebook_key: str | None = None,
) -> LockedCell:
    """Lock a code cell's source and position so it can run by cell_id without a content_hash.

    The cell must start with a purpose comment such as `# validation`.
    Edits, removals, and operations that shift its index require unlocking the cell first.

    Args:
        cell_header: Cell ID and purpose comment from notebook_overview for the selected cell.
        content_hash: Current source hash. Use the hint from read_cell after reviewing the cell, or the hash from add_cell or edit_cell for source you supplied.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        return record_execution_lock(cells, cell_header, content_hash)


async def unlock_cell_and_disallow_hashless_execution(
    path: str, content_hash: str, index: int | None = None, cell_id: str | None = None,
    *, notebook_key: str | None = None,
) -> UnlockedCell:
    """Remove an execution lock so the cell can be edited, removed, or moved. Provide exactly one selector.

    Args:
        content_hash: Current source hash. If stale, call read_cell and retry with the hash in content_hash_hint.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        cell = cells[position]
        return UnlockedCell(cell_identifier(cell), remove_execution_lock(cell))


def _read_cell_result(
    path: Path,
    index: int,
    cell: NotebookNode,
    *,
    include_outputs: bool = False,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellResult:
    version = cell_version(index, cell)
    data: dict[str, object] = dict(cell)
    metadata: dict[str, object] = dict(cell["metadata"])
    metadata.pop(EXECUTION_LOCK_METADATA_KEY, None)
    data["metadata"] = metadata
    data.pop("attachments", None)
    if include_outputs and "outputs" in data:
        preview = cell_output_preview(cell, max_output_chars)
        data["outputs"] = preview.outputs
    else:
        data.pop("outputs", None)
        preview = CellOutputPreview([], [], len(cell_outputs(cell)))
    uri = CELL_URI_TEMPLATE.format(path=quote(str(path), safe=""), cell_id=quote(version.cell_id, safe=""))
    cell_type: CellType = cell["cell_type"]
    hint = f'After reviewing the cell source, pass `content_hash="{version.content_hash}"` as a literal argument.'
    return ReadCellResult(
        index, version.cell_id, hint, cell_type, data, uri,
        outputs_truncated=preview.outputs_truncated, output_indices=preview.output_indices,
        output_count=preview.output_count, outputs_filtered=preview.outputs_filtered,
    )


async def read_cell(
    path: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    include_outputs: bool = False,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellResult:
    """Read a cell's full source and `content_hash_hint`. Provide exactly one selector.

    Args:
        index: Zero-based cell position.
        cell_id: Cell ID.
        include_outputs: Include saved text and errors plus descriptors for images and audio.
        max_output_chars: Compact output JSON character budget, at least 2.
    """
    if max_output_chars < 2:
        raise ValueError("max_output_chars must be at least 2")
    async with open_cells(path) as (notebook_path, cells):
        position = cell_index(cells, index, cell_id)
        return _read_cell_result(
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
    """Read full cell sources and `content_hash_hint` values in request order. Provide either `indices` or `cell_ids`.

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
            _read_cell_result(notebook_path, position, cells[position], include_outputs=include_outputs)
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

    Continue with `next_offset` as `offset` and the previous `output_hash`.

    Args:
        output_index: Original zero-based index in the cell's saved outputs. Check output_count before requesting an index.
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
        output_index: Original zero-based index from output_indices for a saved image descriptor.
        mime_type: Exact MIME type from the image descriptor.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    encoded, _ = await _read_media_data(path, output_index, mime_type, index, cell_id, "image")
    return ToolResult(content=[ImageContent(type="image", mime_type=mime_type, data=encoded)])


async def read_cell_audio(
    path: str,
    output_index: int,
    mime_type: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    clip_index: int = 0,
) -> ToolResult:
    """Retrieve one saved audio clip as native MCP audio. Provide exactly one cell selector.

    Supports saved audio MIME payloads and embedded HTML audio. Use clip_index
    to select a clip when the output contains multiple clips of that MIME type.

    Args:
        output_index: Original zero-based index from output_indices for a saved audio descriptor.
        mime_type: Exact MIME type from the audio descriptor.
        index: Zero-based cell position.
        cell_id: Cell ID.
        clip_index: Zero-based clip index for this MIME type within the output.
            A saved MIME payload comes first, followed by embedded clips in HTML order.
    """
    encoded, clip_count = await _read_media_data(
        path, output_index, mime_type, index, cell_id, "audio", clip_index=clip_index,
    )
    content: list[AudioContent | TextContent] = [AudioContent(type="audio", mime_type=mime_type, data=encoded)]
    if clip_count > 1:
        content.append(TextContent(
            type="text",
            text=f"Clip {clip_index + 1} of {clip_count} for {mime_type}. "
                 f"Use clip_index from 0 to {clip_count - 1} to select a clip in this output.",
        ))
    return ToolResult(content=content)


async def _read_media_data(
    path: str,
    output_index: int,
    mime_type: str,
    index: int | None,
    cell_id: str | None,
    media_type: Literal["image", "audio"],
    *,
    clip_index: int = 0,
) -> tuple[str, int]:
    if not mime_type.startswith(f"{media_type}/"):
        raise ValueError(f"An {media_type} MIME type is required")
    async with open_cells(path) as (_, cells):
        position = cell_index(cells, index, cell_id)
        data: dict[str, object] = cell_output_at(cells[position], position, output_index).get("data", {})
        if media_type == "audio":
            clips = saved_audio_data(data).get(mime_type, [])
            clip_count = len(clips)
            if clip_count and not 0 <= clip_index < clip_count:
                raise ValueError(
                    f"Clip index out of range: {clip_index}. For {mime_type} in output {output_index}, "
                    f"valid indices satisfy 0 <= clip_index < {clip_count}."
                )
            payload = clips[clip_index] if clips else None
        else:
            payload = data.get(mime_type)
            clip_count = 1
        if not isinstance(payload, str) or not payload:
            raise ValueError(f"Output {output_index} has no saved {mime_type} {media_type}")

    if mime_type == "image/svg+xml":
        return b64encode(payload.encode("utf-8")).decode("ascii"), clip_count
    encoded = "".join(payload.split())
    try:
        if not b64decode(encoded, validate=True):
            raise ValueError(f"Empty {media_type} data")
    except ValueError as error:
        raise ValueError(f"Output {output_index} has invalid base64 for {mime_type}") from error
    return encoded, clip_count


async def add_cell(
    path: str,
    source: str,
    cell_type: CellType = "code",
    index: int | None = None,
    cell_id: str | None = None,
    *,
    notebook_key: str | None = None,
) -> CellVersion:
    """Insert a cell before one selector, or append when both selectors are omitted.

    Args:
        source: Full source of the new cell.
        index: Zero-based insertion position. The cell count appends.
        cell_id: ID of the anchor cell.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        end = len(cells)
        if cell_id is None and (index is None or index == end):
            position = end
        else:
            position = cell_index(cells, index, cell_id)
        cell = _CELL_CONSTRUCTORS[cell_type](source)
        cells.insert(position, cell)
        return cell_version(position, cell)


async def edit_cell(
    path: str,
    source: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    notebook_key: str | None = None,
) -> EditedCell:
    """Replace a cell's full source and return its new hash and diff. Provide exactly one selector.

    Args:
        source: Complete replacement source.
        content_hash: Hash of the source your edit is based on.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        cell = cells[position]
        old_source = cell_source(cell)
        cell["source"] = source
        filename = f"cell/{cell['id']}"
        lines = unified_diff(
            list(StringIO(old_source)),
            list(StringIO(source)),
            fromfile=filename,
            tofile=filename,
        )
        diff = "".join(
            line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
            for line in lines
        )
        version = cell_version(position, cell)
        return EditedCell(version.index, version.cell_id, version.content_hash, diff)


async def clear_output(
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    notebook_key: str | None = None,
) -> CellReference:
    """Clear saved outputs, reset the execution count, and return the cell's ID and position. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    cleared = await clear_outputs(path, [CellTarget(content_hash, index=index, cell_id=cell_id)], notebook_key=notebook_key)
    return cleared[0]


async def clear_outputs(
    path: str, targets: list[CellTarget], *, notebook_key: str | None = None,
) -> list[CellReference]:
    """Clear saved outputs and reset execution counts in one save after validating every target.

    Return cell IDs and positions in request order.

    Args:
        targets: Nonempty list of distinct code cells, each with one selector and its current source hash.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        selected = checked_cells(cells, targets)
        if any(cell["cell_type"] != "code" for cell in selected.values()):
            raise ValueError("Only code cell outputs can be cleared")
        for cell in selected.values():
            cell["outputs"] = []
            cell["execution_count"] = None
        return [CellReference(index, cell_identifier(cell)) for index, cell in selected.items()]


async def move_cell(
    path: str,
    content_hash: str,
    new_index: int,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    notebook_key: str | None = None,
) -> MovedCell:
    """Move one cell and return its old and new positions. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        new_index: Final zero-based position, from 0 through the cell count minus 1.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        position = checked_cell_index(cells, index, cell_id, content_hash)
        destination = cell_index(cells, new_index, None)
        cell = cells.pop(position)
        cells.insert(destination, cell)
        return MovedCell(position, destination, cell_identifier(cell))


async def remove_cell(
    path: str,
    content_hash: str,
    index: int | None = None,
    cell_id: str | None = None,
    *,
    notebook_key: str | None = None,
) -> RemovedCell:
    """Remove one cell and return its ID and former position. Provide exactly one selector.

    Args:
        content_hash: Current source hash.
        index: Zero-based cell position.
        cell_id: Cell ID.
    """
    removed = await remove_cells(path, [CellTarget(content_hash, index=index, cell_id=cell_id)], notebook_key=notebook_key)
    return removed[0]


async def remove_cells(
    path: str, targets: list[CellTarget], *, notebook_key: str | None = None,
) -> list[RemovedCell]:
    """Remove cells in one save after validating every target. Results follow request order.

    Args:
        targets: Nonempty list of distinct cells, each with one selector and its current source hash.
    """
    async with open_cells(path, write=True, notebook_key=notebook_key) as (_, cells):
        selected = checked_cells(cells, targets)
        cells[:] = [cell for position, cell in enumerate(cells) if position not in selected]
        return [RemovedCell(position, cell_identifier(cell)) for position, cell in selected.items()]
