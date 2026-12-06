import logging
from asyncio import CancelledError, Lock, create_task
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from hashlib import blake2s
from os import fstat, fsync
from pathlib import Path
from re import match
from secrets import token_urlsafe
from shutil import copymode
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Literal, Protocol
from uuid import NAMESPACE_URL, uuid5
from weakref import WeakValueDictionary

import nbformat
from anyio.to_thread import run_sync
from nbformat import NotebookNode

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
EXECUTION_LOCK_METADATA_KEY = "jupyter_notebook_mcp_execution_lock"
NOTEBOOK_KEY_METADATA_KEY = "jupyter_notebook_mcp_notebook_key"
_READ_CELL_HASH_HINT = "Call read_cell to review the source, then pass the hash shown in content_hash_hint."
_STALE_CONTENT_HASH_MESSAGE = f"Cell version mismatch. {_READ_CELL_HASH_HINT}"
_UNLOCK_CELL_HINT = (
    "Call read_cell for that cell and use the hash in content_hash_hint with unlock_cell_and_disallow_hashless_execution."
)
_STALE_LOCK_HINT = (
    f"{_UNLOCK_CELL_HINT} Review the current source before retrying. "
    "Get the current header from notebook_overview if you want to lock this cell again."
)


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


@dataclass(frozen=True)
class ExecutionCellTarget:
    content_hash: str | None = field(default=None, metadata={
        "description": "Current source hash. Omit only when executing a locked cell by cell_id.",
    })
    index: int | None = None
    cell_id: str | None = None


@dataclass(frozen=True)
class CellLockHeader:
    cell_id: str
    comment: str = field(metadata={"description": "First-line purpose comment, including the leading #."})


@dataclass(frozen=True)
class HashlessExecutableCell(CellReference):
    comment: str = field(metadata={"description": "First-line purpose comment, including the leading #."})


@dataclass(frozen=True)
class LockedCell:
    cell_id: str
    index: int = field(metadata={"description": "Current zero-based cell position."})
    can_execute_without_hash: bool = field(metadata={
        "description": "True when the saved code and position still match the lock. Execute by cell_id.",
    })


def notebook_lock(path: Path) -> Lock:
    lock = _notebook_locks.get(path)
    if lock is None:
        lock = Lock()
        _notebook_locks[path] = lock
    return lock


def validate_notebook_path(path: Path) -> None:
    if path.suffix.lower() != ".ipynb":
        raise ValueError("Expected an .ipynb path")


def new_notebook_key() -> str:
    return token_urlsafe(6)


def _load_notebook(path: Path) -> tuple[NotebookNode, int]:
    validate_notebook_path(path)
    with path.open(encoding="utf-8") as stream:
        original_mtime_ns = fstat(stream.fileno()).st_mtime_ns
        contents = stream.read()
    notebook = notebook_format.reads(contents, notebook_format.NO_CONVERT)
    major_version: int = notebook["nbformat"]
    legacy = major_version < 4
    notebook = notebook_format.convert(notebook, 4)
    old_locks = notebook["metadata"].pop("jupyter_notebook_mcp_execution_locks", {})
    for index, cell in enumerate(notebook_cells(notebook)):
        if legacy or "id" not in cell:
            cell["id"] = uuid5(NAMESPACE_URL, f"{path.as_uri()}#{index}").hex
        if isinstance(old_locks, dict) and cell["id"] in old_locks:
            cell["metadata"].setdefault(EXECUTION_LOCK_METADATA_KEY, old_locks[cell["id"]])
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
async def _locked_notebook(
    path: str, *, notebook_key: str | None = None,
) -> AsyncGenerator[tuple[Path, NotebookNode, int], None]:
    notebook_path = await run_sync(Path(path).resolve)
    async with notebook_lock(notebook_path):
        notebook, original_mtime_ns = await run_sync(_load_notebook, notebook_path)
        if notebook_key is not None and notebook_key != notebook["metadata"].get(NOTEBOOK_KEY_METADATA_KEY):
            raise ValueError("notebook_key does not match path. Confirm the target notebook, then call notebook_overview for its key.")
        yield notebook_path, notebook, original_mtime_ns


@asynccontextmanager
async def open_notebook(
    path: str, *, write: bool = False, notebook_key: str | None = None, ensure_key: bool = False,
) -> AsyncGenerator[tuple[Path, NotebookNode], None]:
    """Hold the notebook lock through the operation and save successful writes."""
    async with _locked_notebook(path, notebook_key=notebook_key) as (notebook_path, notebook, original_mtime_ns):
        if ensure_key:
            metadata = notebook["metadata"]
            key = metadata.get(NOTEBOOK_KEY_METADATA_KEY)
            if not isinstance(key, str) or not key:
                metadata[NOTEBOOK_KEY_METADATA_KEY] = new_notebook_key()
                write = True
        before = _locked_cell_versions(notebook) if write and notebook_key is not None else []
        yield notebook_path, notebook
        if write:
            if before:
                cells = notebook_cells(notebook)
                for version in before:
                    if version.index >= len(cells) or cell_version(version.index, cells[version.index]) != version:
                        raise ValueError(f"Operation would edit, remove, or shift locked cell {version.cell_id}. {_UNLOCK_CELL_HINT}")
            await _write_notebook(notebook_path, notebook, original_mtime_ns)


@asynccontextmanager
async def open_notebook_for_execution(
    path: str, targets: Sequence[CellTarget | ExecutionCellTarget], *, notebook_key: str | None = None,
) -> AsyncGenerator[tuple[Path, NotebookNode, dict[int, NotebookNode]], None]:
    """Validate an execution batch and save its results when execution ends."""
    async with _locked_notebook(path, notebook_key=notebook_key) as (notebook_path, notebook, original_mtime_ns):
        selected = checked_cells(notebook_cells(notebook), targets, execute=True, locking_enabled=notebook_key is not None)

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
    path: str, *, write: bool = False, notebook_key: str | None = None,
) -> AsyncGenerator[tuple[Path, list[NotebookNode]], None]:
    async with open_notebook(path, write=write, notebook_key=notebook_key) as (notebook_path, notebook):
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


def checked_cell_index(
    cells: Sequence[NotebookNode], index: int | None, cell_id: str | None, content_hash: str
) -> int:
    position = cell_index(cells, index, cell_id)
    if content_hash != _content_hash(cells[position]):
        raise ValueError(_STALE_CONTENT_HASH_MESSAGE)
    return position


def checked_cells(
    cells: Sequence[NotebookNode], targets: Sequence[CellTarget | ExecutionCellTarget], *, execute: bool = False,
    locking_enabled: bool = False,
) -> dict[int, NotebookNode]:
    if not targets:
        raise ValueError("Provide at least one cell target")
    selected: dict[int, NotebookNode] = {}
    for target in targets:
        position = cell_index(cells, target.index, target.cell_id)
        cell = cells[position]
        version = cell_version(position, cell)
        locked = locking_enabled and has_execution_lock(cell)
        if locked and not _execution_lock_matches(cell, version):
            raise ValueError(f"Lock for cell {version.cell_id} is stale. {_STALE_LOCK_HINT}")
        if target.content_hash is not None and target.content_hash != version.content_hash:
            raise ValueError(_STALE_CONTENT_HASH_MESSAGE)
        if execute and cell["cell_type"] != "code":
            raise ValueError("Only code cells can be executed")
        if target.content_hash is None:
            _check_hashless_target(cell, version, target, locking_enabled=locking_enabled, locked=locked)
        if not execute and position in selected:
            raise ValueError(f"Cell selected more than once: {position}")
        selected[position] = cell
    return selected


def _check_hashless_target(
    cell: NotebookNode, version: CellVersion, target: CellTarget | ExecutionCellTarget, *,
    locking_enabled: bool, locked: bool,
) -> None:
    if not locked:
        lock_hint = (
            "For hashless execution of this cell, get its header from notebook_overview "
            "and call lock_cell_to_allow_hashless_execution after reviewing the source."
            if locking_enabled else "For hashless execution, ask the user to enable --enable-cell-locking."
        )
        raise ValueError(f"Cell at index {version.index} requires content_hash. {_READ_CELL_HASH_HINT} {lock_hint}")
    if _purpose_comment(cell) is None:
        raise ValueError(
            f"Cell {version.cell_id} needs a first-line purpose comment for hashless execution. {_READ_CELL_HASH_HINT} "
            "To restore hashless execution, use that hash to unlock the cell, add a purpose comment, and lock it again."
        )
    if target.cell_id is None:
        raise ValueError(f"Cell at index {version.index} is locked. Retry with cell_id={version.cell_id!r} to run this cell without a hash.")


def cell_version(index: int, cell: NotebookNode) -> CellVersion:
    return CellVersion(index, cell_identifier(cell), _content_hash(cell))


def has_execution_lock(cell: NotebookNode) -> bool:
    return EXECUTION_LOCK_METADATA_KEY in cell["metadata"]


def _execution_lock_matches(cell: NotebookNode, version: CellVersion) -> bool:
    return cell["metadata"].get(EXECUTION_LOCK_METADATA_KEY) == asdict(version)


def _purpose_comment(cell: NotebookNode) -> str | None:
    if cell["cell_type"] != "code":
        return None
    comment = cell_source(cell).partition("\n")[0].strip()
    if not comment.startswith("#") or comment.startswith("#!"):
        return None
    text = comment.lstrip("# \t")
    if not any(character.isalnum() for character in text) or match(r"^(?:-\*-\s*)?coding\s*[:=]", text):
        return None
    return comment


def cell_lock_header(cell: NotebookNode) -> CellLockHeader | None:
    comment = _purpose_comment(cell)
    if comment is None:
        return None
    return CellLockHeader(cell_identifier(cell), comment)


def _locked_cell_versions(notebook: NotebookNode) -> list[CellVersion]:
    return [
        cell_version(index, cell)
        for index, cell in enumerate(notebook_cells(notebook))
        if has_execution_lock(cell)
    ]


def cells_executable_without_hash(notebook: NotebookNode) -> list[HashlessExecutableCell]:
    result: list[HashlessExecutableCell] = []
    for index, cell in enumerate(notebook_cells(notebook)):
        if not has_execution_lock(cell):
            continue
        comment = _purpose_comment(cell)
        if comment is not None and _execution_lock_matches(cell, cell_version(index, cell)):
            result.append(HashlessExecutableCell(index, cell_identifier(cell), comment))
    return result


def record_execution_lock(cells: Sequence[NotebookNode], header: CellLockHeader, content_hash: str) -> LockedCell:
    position = checked_cell_index(cells, None, header.cell_id, content_hash)
    cell = cells[position]
    version = cell_version(position, cell)
    if has_execution_lock(cell) and not _execution_lock_matches(cell, version):
        raise ValueError(f"Lock for cell {header.cell_id} is stale. {_STALE_LOCK_HINT}")
    if cell["cell_type"] != "code":
        raise ValueError("Only code cells can be locked for execution")
    comment = _purpose_comment(cell)
    if comment is None:
        raise ValueError(
            "Start the cell with a purpose comment such as '# validation', then get its header from notebook_overview."
        )
    if header.comment != comment:
        raise ValueError("The purpose comment does not match the first line. Get this cell's current header from notebook_overview.")
    cell["metadata"][EXECUTION_LOCK_METADATA_KEY] = asdict(version)
    return LockedCell(header.cell_id, position, True)


def remove_execution_lock(cell: NotebookNode) -> bool:
    if not has_execution_lock(cell):
        return False
    del cell["metadata"][EXECUTION_LOCK_METADATA_KEY]
    return True


async def create_notebook_file(path: str, *, notebook_key: str | None = None) -> Path:
    requested_path = Path(path)
    validate_notebook_path(requested_path)
    parent = await run_sync(requested_path.parent.resolve)
    notebook_path = parent / requested_path.name
    notebook = notebook_format.v4.new_notebook()
    if notebook_key is not None:
        notebook["metadata"][NOTEBOOK_KEY_METADATA_KEY] = notebook_key
    async with notebook_lock(notebook_path):
        await _write_notebook(notebook_path, notebook, None)
    return notebook_path
