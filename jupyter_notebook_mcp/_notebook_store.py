import logging
import re
from asyncio import CancelledError, Lock, create_task
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import blake2s
from html.parser import HTMLParser
from json import JSONEncoder, dumps
from os import fstat, fsync
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Literal, Protocol
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5
from weakref import WeakValueDictionary

import nbformat
from anyio.to_thread import run_sync
from nbformat import NotebookNode

from ._async_utils import wait_for_task


class NotebookFormatV4(Protocol):
    def new_notebook(self) -> NotebookNode: ...
    def new_code_cell(self, source: str, /) -> NotebookNode: ...
    def new_markdown_cell(self, source: str, /) -> NotebookNode: ...
    def new_raw_cell(self, source: str, /) -> NotebookNode: ...


class NotebookWriter(Protocol):
    def write(self, text: str, /) -> int: ...


class NotebookFormat(Protocol):
    @property
    def NO_CONVERT(self) -> object: ...

    @property
    def v4(self) -> NotebookFormatV4: ...

    def reads(self, text: str, as_version: object, /) -> NotebookNode: ...
    def convert(self, notebook: NotebookNode, version: int, /) -> NotebookNode: ...
    def write(self, notebook: NotebookNode, stream: NotebookWriter, /) -> None: ...


# nbformat exposes these functions with partially typed signatures.
notebook_format: NotebookFormat = nbformat
_logger = logging.getLogger(__name__)
_notebook_locks: WeakValueDictionary[Path, Lock] = WeakValueDictionary()
CellType = Literal["code", "markdown", "raw"]
CELL_URI_TEMPLATE = "notebook://notebooks/{path}/cells/{cell_id}"
DEFAULT_MAX_OUTPUT_CHARS = 1000
_output_encoder = JSONEncoder(ensure_ascii=False, separators=(",", ":"))
_audio_tag = re.compile(r"<audio(?=[\s/>])", re.IGNORECASE)
_audio_data_uri = re.compile(r"data:(audio/[^;,\s]+);base64,", re.IGNORECASE)


@dataclass(frozen=True)
class CellReference:
    index: int = field(metadata={"description": "Zero-based cell position in the notebook."})
    cell_id: str


@dataclass(frozen=True)
class CellVersion(CellReference):
    content_hash: str = field(metadata={"description": "Source hash to pass when changing or executing this cell."})


@dataclass(frozen=True)
class ReadCellResult(CellVersion):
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
class ReadCellOutput(CellReference):
    output_index: int = field(metadata={"description": "Original zero-based position in the saved outputs."})
    output: dict[str, object] | None = field(
        metadata={"description": "Text, error text, and image or audio descriptors. Null if no preview is available."},
    )
    offset: int = field(metadata={"description": "Requested zero-based text character offset before JSON escaping."})
    next_offset: int | None = field(metadata={"description": "Offset for the next page, or null at the end of the text."})
    text_mime_types: list[str] = field(
        default_factory=list, metadata={"description": "Saved textual MIME types available for explicit retrieval."},
    )
    output_hash: str | None = field(
        default=None, metadata={"description": "Hash of the selected output text. Pass it when continuing a page."},
    )


@dataclass(frozen=True)
class CellOutputPreview:
    outputs: list[dict[str, object]]
    output_indices: list[int]
    output_count: int
    outputs_truncated: bool = False
    outputs_filtered: bool = False


@dataclass(frozen=True)
class CellTarget:
    content_hash: str
    index: int | None = None
    cell_id: str | None = None


def notebook_lock(path: Path) -> Lock:
    lock = _notebook_locks.get(path)
    if lock is None:
        lock = Lock()
        _notebook_locks[path] = lock
    return lock


def validate_notebook_path(path: Path) -> None:
    if path.suffix.lower() != ".ipynb":
        raise ValueError("Expected an .ipynb path")


def _load_notebook(path: Path) -> tuple[NotebookNode, int]:
    validate_notebook_path(path)
    with path.open(encoding="utf-8") as stream:
        original_mtime_ns = fstat(stream.fileno()).st_mtime_ns
        contents = stream.read()
    notebook = notebook_format.reads(contents, notebook_format.NO_CONVERT)
    major_version: int = notebook["nbformat"]
    legacy = major_version < 4
    notebook = notebook_format.convert(notebook, 4)
    for index, cell in enumerate(notebook_cells(notebook)):
        if legacy or "id" not in cell:
            cell["id"] = uuid5(NAMESPACE_URL, f"{path.as_uri()}#{index}").hex
    minor_version: int = notebook["nbformat_minor"]
    notebook["nbformat_minor"] = max(minor_version, 5)
    return notebook, original_mtime_ns


def _save_notebook(path: Path, notebook: NotebookNode, original_mtime_ns: int | None) -> None:
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            notebook_format.write(notebook, stream)
            stream.flush()
            fsync(stream.fileno())
        if original_mtime_ns is None:
            # Publish the completed file atomically, failing if the name already exists.
            try:
                path.hardlink_to(temp_path)
            except FileExistsError as error:
                raise ValueError(f"Notebook already exists: {path}") from error
            return
        # Concurrent path resolution can briefly hold the destination open on Windows.
        for attempt in range(4):
            try:
                unchanged = path.stat().st_mtime_ns == original_mtime_ns
            except FileNotFoundError:
                unchanged = False
            if not unchanged:
                raise ValueError("Notebook changed on disk. Read it again before retrying.")
            try:
                if path.exists():
                    copymode(path, temp_path)

                temp_path.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32) or attempt == 3:
                    raise
                sleep(0.01)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


async def _write_notebook(path: Path, notebook: NotebookNode, original_mtime_ns: int | None) -> None:
    task = create_task(run_sync(_save_notebook, path, notebook, original_mtime_ns))
    await wait_for_task(task, logger=_logger, failure_message=f"Notebook write failed during cancellation: {path}")


@asynccontextmanager
async def _locked_notebook(path: str) -> AsyncGenerator[tuple[Path, NotebookNode, int], None]:
    notebook_path = await run_sync(Path(path).resolve)
    async with notebook_lock(notebook_path):
        notebook, original_mtime_ns = await run_sync(_load_notebook, notebook_path)
        yield notebook_path, notebook, original_mtime_ns


@asynccontextmanager
async def open_notebook(
    path: str, *, write: bool = False
) -> AsyncGenerator[tuple[Path, NotebookNode], None]:
    """Hold the notebook lock through the operation and save successful writes."""
    async with _locked_notebook(path) as (notebook_path, notebook, original_mtime_ns):
        yield notebook_path, notebook
        if write:
            await _write_notebook(notebook_path, notebook, original_mtime_ns)


@asynccontextmanager
async def open_notebook_for_execution(
    path: str, targets: Sequence[CellTarget]
) -> AsyncGenerator[tuple[Path, NotebookNode, dict[int, NotebookNode]], None]:
    """Validate an execution batch and save its results when execution ends."""
    async with _locked_notebook(path) as (notebook_path, notebook, original_mtime_ns):
        selected = checked_cells(notebook_cells(notebook), targets, allow_duplicates=True)
        if any(cell["cell_type"] != "code" for cell in selected.values()):
            raise ValueError("Only code cells can be executed")

        execution_error: BaseException | None = None
        try:
            yield notebook_path, notebook, selected
        except BaseException as error:
            execution_error = error
            raise
        finally:
            try:
                await _write_notebook(notebook_path, notebook, original_mtime_ns)
            except (Exception, CancelledError) as save_error:
                if execution_error is None or isinstance(execution_error, GeneratorExit):
                    raise
                execution_error.add_note(f"Could not save notebook: {save_error}")


@asynccontextmanager
async def open_cells(
    path: str, *, write: bool = False
) -> AsyncGenerator[tuple[Path, list[NotebookNode]], None]:
    async with open_notebook(path, write=write) as (notebook_path, notebook):
        yield notebook_path, notebook_cells(notebook)


def notebook_cells(notebook: NotebookNode) -> list[NotebookNode]:
    return notebook["cells"]


def cell_identifier(cell: NotebookNode) -> str:
    return cell["id"]


def cell_source(cell: NotebookNode) -> str:
    return cell["source"]


def cell_outputs(cell: NotebookNode) -> list[NotebookNode]:
    return cell.get("outputs", [])


def cell_index(
    cells: Sequence[NotebookNode], index: int | None, cell_id: str | None
) -> int:
    if (index is None) == (cell_id is None):
        raise ValueError("Provide exactly one of index or cell_id")
    if index is not None:
        if 0 <= index < len(cells):
            return index
        raise ValueError(f"Cell index out of range: {index}")
    for index, cell in enumerate(cells):
        if cell["id"] == cell_id:
            return index
    raise ValueError(f"Cell ID not found: {cell_id}")


def _content_hash(cell: NotebookNode) -> str:
    source = cell_source(cell)
    digest = blake2s(source.encode("utf-8"), digest_size=16).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def checked_cell_index(
    cells: Sequence[NotebookNode], index: int | None, cell_id: str | None, content_hash: str
) -> int:
    position = cell_index(cells, index, cell_id)
    if content_hash != _content_hash(cells[position]):
        raise ValueError("Cell version mismatch. Read it again and use the returned content_hash.")
    return position


def checked_cells(
    cells: Sequence[NotebookNode], targets: Sequence[CellTarget], *, allow_duplicates: bool = False,
) -> dict[int, NotebookNode]:
    if not targets:
        raise ValueError("Provide at least one cell target")
    selected: dict[int, NotebookNode] = {}
    for target in targets:
        position = checked_cell_index(cells, target.index, target.cell_id, target.content_hash)
        if not allow_duplicates and position in selected:
            raise ValueError(f"Cell selected more than once: {position}")
        selected[position] = cells[position]
    return selected


def _clip_output_text(text: str, limit: int) -> str:
    low, high = 0, min(len(text), limit)
    while low < high:
        middle = (low + high + 1) // 2
        if len(_output_encoder.encode(text[:middle])) - 2 <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def cell_output_at(cell: NotebookNode, index: int, output_index: int) -> NotebookNode:
    outputs = cell_outputs(cell)
    count = len(outputs)
    if not 0 <= output_index < count:
        if not outputs:
            raise ValueError(
                f"Output index out of range: {output_index}. Cell at index {index} has no saved outputs."
            )
        raise ValueError(
            f"Output index out of range: {output_index}. For cell at index {index}, "
            f"the saved output count is {count}. Valid output indices satisfy 0 <= output_index < {count}. "
            "Use read_cell with include_outputs=true to check the current output_indices."
        )
    return outputs[output_index]


def error_output_text(output: NotebookNode) -> str:
    traceback: list[str] = output["traceback"]
    return "\n".join([f"{output['ename']}: {output['evalue']}", *traceback])


def _is_json_mime(mime_type: str) -> bool:
    return mime_type == "application/json" or (
        mime_type.endswith("+json") and not mime_type.startswith(("image/", "audio/", "video/"))
    )


def textual_output_mime_types(data: dict[str, object]) -> list[str]:
    return [
        mime for mime, value in data.items()
        if _is_json_mime(mime) or (mime.startswith("text/") and isinstance(value, str))
    ]


def textual_output_mime(mime_type: str, value: object) -> str:
    if _is_json_mime(mime_type):
        return dumps(value, ensure_ascii=False, indent=2)
    if isinstance(value, str):
        return value
    raise ValueError(f"Expected text for MIME type {mime_type!r}")


class _EmbeddedAudioParser(HTMLParser):
    def __init__(self, audio: dict[str, list[str]]) -> None:
        super().__init__()
        self.audio = audio
        self.in_audio = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "audio":
            self.in_audio = True
        if self.in_audio and tag in {"audio", "source"}:
            src = dict(attrs).get("src") or ""
            match = _audio_data_uri.match(src)
            if match and len(src) > match.end():
                self.audio.setdefault(match[1].lower(), []).append(src[match.end():])

    def handle_endtag(self, tag: str) -> None:
        if tag == "audio":
            self.in_audio = False


def saved_audio_data(data: dict[str, object]) -> dict[str, list[str]]:
    audio = {
        mime: [value] for mime, value in data.items()
        if mime.startswith("audio/") and isinstance(value, str) and value
    }
    # IPython.display.Audio wraps an embedded clip in HTML.
    html = data.get("text/html")
    if isinstance(html, str) and _audio_tag.search(html):
        parser = _EmbeddedAudioParser(audio)
        try:
            parser.feed(html)
            parser.close()
        except AssertionError:
            # Older HTMLParser versions can reject malformed declarations.
            pass
    return audio


def _previewable_output(output: NotebookNode, mime_type: str | None = None) -> dict[str, object] | None:
    output_type = output["output_type"]
    if output_type == "stream":
        return {"output_type": output_type, "name": output["name"], "text": output["text"]}
    if output_type == "error":
        return {
            "output_type": output_type, "ename": output["ename"],
            "evalue": output["evalue"], "traceback": output["traceback"],
        }
    if output_type not in {"display_data", "execute_result"}:
        return None

    data: dict[str, object] = output["data"]
    media: dict[str, object] = {}
    if mime_type is None:
        mime_type = "text/plain"
        text = data.get(mime_type)
        images = [
            {"mime_type": mime} for mime, value in data.items()
            if mime.startswith("image/") and isinstance(value, str) and value
        ]
        if images:
            media["images"] = images
        audio = saved_audio_data(data)
        if audio:
            media["audio"] = [
                {"mime_type": mime, "clip_count": len(clips)} if len(clips) > 1 else {"mime_type": mime}
                for mime, clips in audio.items()
            ]
    else:
        text = textual_output_mime(mime_type, data[mime_type])
    if not isinstance(text, str) and not media:
        return None
    preview: dict[str, object] = {
        "output_type": output_type,
        "data": {mime_type: text} if isinstance(text, str) else {},
        "metadata": {},
    }
    if output_type == "execute_result":
        preview["execution_count"] = output["execution_count"]
    preview.update(media)
    return preview


def cell_output_page(
    index: int,
    cell: NotebookNode,
    output_index: int,
    offset: int,
    length: int | None,
    max_output_chars: int,
    mime_type: str | None = None,
    output_hash: str | None = None,
) -> ReadCellOutput:
    output = cell_output_at(cell, index, output_index)
    data: dict[str, object] = output.get("data", {})
    text_mime_types = textual_output_mime_types(data)
    if mime_type is not None and mime_type not in text_mime_types:
        raise ValueError(f"Output {output_index} has no saved textual representation for {mime_type!r}")
    preview = _previewable_output(output, mime_type)
    cell_id = cell_identifier(cell)
    stale_message = "Saved output changed. Read it again from offset 0."
    if preview is None:
        if output_hash is not None:
            raise ValueError(stale_message)
        return ReadCellOutput(
            index=index,
            cell_id=cell_id,
            output_index=output_index,
            output=None,
            offset=offset,
            next_offset=None,
            text_mime_types=text_mime_types,
        )

    output_type = preview["output_type"]
    if output_type == "error":
        preview = {"output_type": output_type, "text": error_output_text(output)}
        fields, key = preview, "text"
    elif output_type == "stream":
        fields, key = preview, "text"
    else:
        fields = preview["data"]
        assert isinstance(fields, dict)
        key = mime_type or "text/plain"

    text = fields.get(key)
    assert text is None or isinstance(text, str)
    current_hash = None
    if text is not None:
        fields[key] = ""
        identity = _output_encoder.encode([cell_id, output_index, mime_type, preview])
        digest = blake2s(identity.encode("utf-8"), digest_size=16)
        digest.update(text.encode("utf-8"))
        current_hash = digest.hexdigest()
    if output_hash is not None and output_hash != current_hash:
        raise ValueError(stale_message)
    available = max_output_chars - len(_output_encoder.encode(preview))
    if available < 0:
        raise ValueError("max_output_chars is too small for the output preview")

    next_offset = None
    if text is not None:
        window = available if length is None else min(length, available)
        page = _clip_output_text(text[offset:offset + window], available)
        fields[key] = page
        end = offset + len(page)
        if end < len(text):
            if not page:
                raise ValueError("max_output_chars is too small to include any output text")
            next_offset = end
    return ReadCellOutput(
        index=index,
        cell_id=cell_id,
        output_index=output_index,
        output=preview,
        offset=offset,
        next_offset=next_offset,
        text_mime_types=text_mime_types,
        output_hash=current_hash,
    )


def _output_preview(output: dict[str, object], limit: int) -> dict[str, object] | None:
    output_type = output["output_type"]
    preview: dict[str, object]
    fields: dict[str, object]
    if output_type == "stream":
        preview = {"output_type": output_type, "name": output["name"], "text": ""}
        fields, key, text = preview, "text", output["text"]
    elif output_type == "error":
        preview = {"output_type": output_type, "ename": output["ename"], "evalue": "", "traceback": []}
        fields, key, text = preview, "evalue", output["evalue"]
    else:
        data = output["data"]
        assert isinstance(data, dict)
        key = "text/plain"
        text = data.get(key)
        if not isinstance(text, str):
            return None
        fields = {key: ""}
        preview = {**output, "data": fields}

    available = limit - len(_output_encoder.encode(preview))
    if available < 0:
        return None
    assert isinstance(text, str)
    fields[key] = _clip_output_text(text, available)
    if output_type == "error":
        remaining = limit - len(_output_encoder.encode(preview))
        frames: list[str] = []
        traceback = output["traceback"]
        assert isinstance(traceback, list)
        for frame in reversed(traceback):
            separator = 1 if frames else 0
            budget = remaining - separator - 2  # The frame's quotation marks.
            if budget < 0:
                break
            clipped = _clip_output_text(frame, budget)
            if frame and not clipped:
                break
            frames.append(clipped)
            remaining -= len(_output_encoder.encode(clipped)) + separator
            if clipped != frame:
                break
        preview["traceback"] = frames[::-1]
    return preview


def _output_size(output: dict[str, object], limit: int) -> int:
    size = 0
    for part in _output_encoder.iterencode(output):
        size += len(part)
        if size > limit:
            break
    return size


def _fit_output(
    output: dict[str, object], size: int, budget: int
) -> tuple[dict[str, object] | None, int]:
    if size < budget:
        return deepcopy(output), size + 1
    preview = _output_preview(output, budget - 1)
    if preview is None:
        return None, 0
    return preview, len(_output_encoder.encode(preview)) + 1


def _limit_outputs(
    outputs: list[dict[str, object]], max_output_chars: int
) -> tuple[list[dict[str, object]], list[int], bool]:
    if not outputs:
        return [], [], False

    # Charge each output for a comma. The first output's unused comma covers one bracket.
    remaining = max_output_chars - 1
    sizes = [_output_size(output, remaining) for output in outputs]
    final_output, final_size = outputs[-1], sizes[-1]
    final_budget = remaining
    if final_output["output_type"] != "error":
        # Reserve up to a quarter for all earlier outputs combined.
        earlier_size = sum(size + 1 for size in sizes[:-1])
        final_budget -= min(earlier_size, remaining // 4)
    final_preview, final_cost = _fit_output(final_output, final_size, final_budget)
    remaining -= final_cost

    order = sorted(range(len(outputs) - 1), key=sizes.__getitem__)
    previews: list[dict[str, object] | None] = [None] * len(outputs)
    truncated = False
    for offset, index in enumerate(order):
        # Give any unused share of a smaller output to the outputs that follow.
        budget = remaining // (len(order) - offset)
        previews[index], cost = _fit_output(outputs[index], sizes[index], budget)
        remaining -= cost
        truncated |= cost != sizes[index] + 1

    if remaining and final_cost != final_size + 1:
        final_preview, final_cost = _fit_output(final_output, final_size, final_cost + remaining)
    previews[-1] = final_preview
    retained: list[dict[str, object]] = []
    output_indices: list[int] = []
    for index, preview in enumerate(previews):
        if preview is not None:
            retained.append(preview)
            output_indices.append(index)
    return retained, output_indices, truncated or final_cost != final_size + 1


def cell_version(index: int, cell: NotebookNode) -> CellVersion:
    return CellVersion(index, cell_identifier(cell), _content_hash(cell))


def cell_output_preview(
    cell: NotebookNode, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
) -> CellOutputPreview:
    outputs = cell_outputs(cell)
    candidates: list[dict[str, object]] = []
    original_indices: list[int] = []
    filtered = False
    for index, output in enumerate(outputs):
        candidate = _previewable_output(output)
        filtered |= candidate != output
        if candidate is not None:
            candidates.append(candidate)
            original_indices.append(index)
    previews, indices, truncated = _limit_outputs(candidates, max_output_chars)
    return CellOutputPreview(previews, [original_indices[index] for index in indices], len(outputs), truncated, filtered)


def read_cell_result(
    path: Path,
    index: int,
    cell: NotebookNode,
    *,
    include_outputs: bool = False,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ReadCellResult:
    version = cell_version(index, cell)
    data: dict[str, object] = dict(cell)
    data.pop("attachments", None)
    if include_outputs and "outputs" in data:
        preview = cell_output_preview(cell, max_output_chars)
        data["outputs"] = preview.outputs
    else:
        data.pop("outputs", None)
        preview = CellOutputPreview([], [], len(cell_outputs(cell)))
    uri = CELL_URI_TEMPLATE.format(path=quote(str(path), safe=""), cell_id=quote(version.cell_id, safe=""))
    cell_type: CellType = cell["cell_type"]
    return ReadCellResult(
        index, version.cell_id, version.content_hash, cell_type, data, uri,
        outputs_truncated=preview.outputs_truncated, output_indices=preview.output_indices,
        output_count=preview.output_count, outputs_filtered=preview.outputs_filtered,
    )

async def create_notebook_file(path: str) -> Path:
    requested_path = Path(path)
    validate_notebook_path(requested_path)
    parent = await run_sync(requested_path.parent.resolve)
    notebook_path = parent / requested_path.name
    async with notebook_lock(notebook_path):
        await _write_notebook(notebook_path, notebook_format.v4.new_notebook(), None)
    return notebook_path
