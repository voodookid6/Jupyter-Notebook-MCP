import logging
from asyncio import CancelledError, Lock, create_task
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import blake2s
from os import fstat, fsync
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Literal, Protocol
from uuid import NAMESPACE_URL, uuid5
from weakref import WeakValueDictionary

import nbformat
from anyio.to_thread import run_sync
from nbformat import NotebookNode
from nbformat.reader import parse_json

from .._async_utils import wait_for_task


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


@dataclass(frozen=True)
class CellReference:
    index: int = field(metadata={"description": "Zero-based cell position in the notebook."})
    cell_id: str


@dataclass(frozen=True)
class CellVersion(CellReference):
    content_hash: str = field(metadata={
        "description": (
            "Hash of the current cell source. Changes when the source changes. "
            "Pass the latest returned hash when changing or executing this cell."
        ),
    })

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


def _read_notebook_contents(path: Path) -> tuple[str, int]:
    validate_notebook_path(path)
    with path.open(encoding="utf-8") as stream:
        original_mtime_ns = fstat(stream.fileno()).st_mtime_ns
        return stream.read(), original_mtime_ns


def _parse_notebook(contents: str, path: Path) -> NotebookNode:
    notebook = notebook_format.reads(contents, notebook_format.NO_CONVERT)
    major_version: int = notebook["nbformat"]
    legacy = major_version < 4
    notebook = notebook_format.convert(notebook, 4)
    for index, cell in enumerate(notebook_cells(notebook)):
        if legacy or "id" not in cell:
            cell["id"] = uuid5(NAMESPACE_URL, f"{path.as_uri()}#{index}").hex
    minor_version: int = notebook["nbformat_minor"]
    notebook["nbformat_minor"] = max(minor_version, 5)
    return notebook


def _load_notebook(path: Path) -> tuple[NotebookNode, int]:
    contents, original_mtime_ns = _read_notebook_contents(path)
    return _parse_notebook(contents, path), original_mtime_ns


def _load_markdown_sources(path: Path) -> tuple[int, list[tuple[int, str]]]:
    contents, _ = _read_notebook_contents(path)
    notebook = parse_json(contents)
    if notebook.get("nbformat") != 4:
        cells = notebook_cells(_parse_notebook(contents, path))
    else:
        # The overview only needs disk-format cell types and Markdown sources.
        cells = notebook["cells"]

    sources = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "markdown":
            source = cell["source"]
            sources.append((index, "".join(source) if isinstance(source, list) else source))
    return len(cells), sources


async def read_markdown_sources(path: str) -> tuple[int, list[tuple[int, str]]]:
    """Read a snapshot of the Markdown sources and the total cell count."""
    notebook_path = await run_sync(Path(path).resolve)
    async with notebook_lock(notebook_path):
        return await run_sync(_load_markdown_sources, notebook_path)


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
    except FileNotFoundError as error:
        if original_mtime_ns is None and temp_path is None:
            raise FileNotFoundError(
                f"Notebook parent directory does not exist: {path.parent}. "
                "Create it first or choose a path in an existing directory."
            ) from error
        raise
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


_CELL_VERSION_MISMATCH = "Cell version mismatch. Call read_cell again and use the hash in content_hash_hint."


def checked_cell_index(
    cells: Sequence[NotebookNode], index: int | None, cell_id: str | None, content_hash: str
) -> int:
    position = cell_index(cells, index, cell_id)
    if content_hash != _content_hash(cells[position]):
        raise ValueError(_CELL_VERSION_MISMATCH)
    return position


def checked_cells(
    cells: Sequence[NotebookNode], targets: Sequence[CellTarget], *, allow_duplicates: bool = False,
) -> dict[int, NotebookNode]:
    if not targets:
        raise ValueError("Provide at least one cell target")
    selected: dict[int, NotebookNode] = {}
    mismatched: dict[int, NotebookNode] = {}
    for target in targets:
        position = cell_index(cells, target.index, target.cell_id)
        if target.content_hash != _content_hash(cells[position]):
            mismatched[position] = cells[position]
        if not allow_duplicates and position in selected:
            raise ValueError(f"Cell selected more than once: {position}")
        selected[position] = cells[position]
    if mismatched:
        failed_cells = "; ".join(
            f"index={index}, cell_id={cell_identifier(cell)}" for index, cell in mismatched.items()
        )
        raise ValueError(f"{_CELL_VERSION_MISMATCH}\nFailed cells: {failed_cells}")
    return selected


def cell_version(index: int, cell: NotebookNode) -> CellVersion:
    return CellVersion(index, cell_identifier(cell), _content_hash(cell))


async def create_notebook_file(path: str) -> Path:
    requested_path = Path(path)
    validate_notebook_path(requested_path)
    parent = await run_sync(requested_path.parent.resolve)
    notebook_path = parent / requested_path.name
    async with notebook_lock(notebook_path):
        await _write_notebook(notebook_path, notebook_format.v4.new_notebook(), None)
    return notebook_path
