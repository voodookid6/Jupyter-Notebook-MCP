from _thread import LockType
from base64 import urlsafe_b64encode
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import blake2s
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import sleep
from typing import Literal, Protocol, cast
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5
from weakref import WeakValueDictionary

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode


class NotebookFormatV4(Protocol):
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

    def read(self, path: Path, as_version: object, /) -> NotebookNode: ...
    def convert(self, notebook: NotebookNode, version: int, /) -> NotebookNode: ...
    def write(self, notebook: NotebookNode, stream: NotebookWriter, /) -> None: ...


# nbformat exposes these functions with partially typed signatures.
notebook_format = cast(NotebookFormat, nbformat)
notebook_locks: WeakValueDictionary[Path, LockType] = WeakValueDictionary()
lock_registry_guard = Lock()
CellType = Literal["code", "markdown", "raw"]
CELL_URI_TEMPLATE = "notebook://notebooks/{path}/cells/{cell_id}"
cell_constructors = {
    "code": notebook_format.v4.new_code_cell,
    "markdown": notebook_format.v4.new_markdown_cell,
    "raw": notebook_format.v4.new_raw_cell,
}


@dataclass(frozen=True)
class CellResult:
    index: int
    cell_id: str
    cell_type: CellType
    cell: dict[str, object]
    uri: str
    content_hash: str


@dataclass(frozen=True)
class RemovedCell:
    index: int
    cell_id: str


@dataclass(frozen=True)
class CellRemoval:
    content_hash: str
    index: int | None = None
    cell_id: str | None = None


def _notebook_lock(path: Path) -> LockType:
    with lock_registry_guard:
        lock = notebook_locks.get(path)
        if lock is None:
            lock = Lock()
            notebook_locks[path] = lock
        return lock


def _load_notebook(path: Path) -> NotebookNode:
    if path.suffix.lower() != ".ipynb":
        raise ValueError("Expected an .ipynb path")
    notebook = notebook_format.read(path, notebook_format.NO_CONVERT)
    legacy = cast(int, notebook["nbformat"]) < 4
    notebook = notebook_format.convert(notebook, 4)
    for index, cell in enumerate(cast(list[NotebookNode], notebook["cells"])):
        if legacy or "id" not in cell:
            cell["id"] = uuid5(NAMESPACE_URL, f"{path.as_uri()}#{index}").hex
    notebook["nbformat_minor"] = max(cast(int, notebook["nbformat_minor"]), 5)
    return NotebookClient(notebook).nb


def _save_notebook(path: Path, notebook: NotebookNode) -> None:
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            notebook_format.write(notebook, stream)
        # Concurrent path resolution can briefly hold the destination open on Windows.
        for attempt in range(4):
            try:
                temp_path.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32) or attempt == 3:
                    raise
                sleep(0.01)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@contextmanager
def _open_cells(
    path: str, *, write: bool = False
) -> Generator[tuple[Path, list[NotebookNode]], None, None]:
    """Hold the notebook lock through the operation and save successful writes."""
    notebook_path = Path(path).resolve()
    with _notebook_lock(notebook_path):
        notebook = _load_notebook(notebook_path)
        yield notebook_path, cast(list[NotebookNode], notebook["cells"])
        if write:
            _save_notebook(notebook_path, notebook)


def _cell_index(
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
    source = cast(str, cell["source"])
    digest = blake2s(source.encode("utf-8"), digest_size=16).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _checked_cell_index(
    cells: Sequence[NotebookNode], index: int | None, cell_id: str | None, content_hash: str
) -> int:
    position = _cell_index(cells, index, cell_id)
    if content_hash != _content_hash(cells[position]):
        raise ValueError("Cell version mismatch. Read it again and use the returned content_hash.")
    return position


def _cell_result(
    path: Path, index: int, cell: NotebookNode, *, include_outputs: bool = True
) -> CellResult:
    cell_id = cast(str, cell["id"])
    cell_type = cast(CellType, cell["cell_type"])
    data = cast(dict[str, object], cell)
    if not include_outputs and "outputs" in data:
        data = data.copy()
        del data["outputs"]
    uri = CELL_URI_TEMPLATE.format(path=quote(str(path), safe=""), cell_id=quote(cell_id, safe=""))
    return CellResult(index, cell_id, cell_type, data, uri, _content_hash(cell))


def read_cell(
    path: str, index: int | None = None, cell_id: str | None = None, *, include_outputs: bool = False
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
    """
    with _open_cells(path) as (notebook_path, cells):
        position = _cell_index(cells, index, cell_id)
        return _cell_result(notebook_path, position, cells[position], include_outputs=include_outputs)


def read_cells(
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
    """
    if (indices is None) == (cell_ids is None):
        raise ValueError("Provide exactly one of indices or cell_ids")
    with _open_cells(path) as (notebook_path, cells):
        if indices is not None:
            positions = [_cell_index(cells, index, None) for index in indices]
        else:
            positions = [_cell_index(cells, None, cell_id) for cell_id in (cell_ids or [])]
        return [
            _cell_result(notebook_path, position, cells[position], include_outputs=include_outputs)
            for position in positions
        ]


def add_cell(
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
    """
    with _open_cells(path, write=True) as (notebook_path, cells):
        end = len(cells)
        if cell_id is None and (index is None or index == end):
            position = end
        else:
            position = _cell_index(cells, index, cell_id)
        cell = cell_constructors[cell_type](source)
        cells.insert(position, cell)
        return _cell_result(notebook_path, position, cell)


def edit_cell(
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
    """
    with _open_cells(path, write=True) as (notebook_path, cells):
        position = _checked_cell_index(cells, index, cell_id, content_hash)
        cell = cells[position]
        cell["source"] = source
        return _cell_result(notebook_path, position, cell)


def remove_cell(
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
    """
    return remove_cells(path, [CellRemoval(content_hash, index=index, cell_id=cell_id)])[0]


def remove_cells(path: str, targets: list[CellRemoval]) -> list[RemovedCell]:
    """Remove several cells from the same notebook in one save.

    Each target needs an `index` or `cell_id` and its current `content_hash`.
    All targets must be distinct and valid for the batch to be saved. Results
    give the removed IDs and their original indices in request order.

    Args:
        path: Path to an existing .ipynb file on the server.
        targets: Nonempty list of cells to remove and their source hashes.
    """
    if not targets:
        raise ValueError("Provide at least one cell to remove")
    with _open_cells(path, write=True) as (_, cells):
        removed: dict[int, RemovedCell] = {}
        for target in targets:
            position = _checked_cell_index(cells, target.index, target.cell_id, target.content_hash)
            if position in removed:
                raise ValueError(f"Cell selected more than once: {position}")
            removed[position] = RemovedCell(position, cast(str, cells[position]["id"]))
        cells[:] = [cell for position, cell in enumerate(cells) if position not in removed]
        return list(removed.values())
