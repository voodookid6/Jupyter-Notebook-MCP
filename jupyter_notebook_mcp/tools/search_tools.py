from collections import OrderedDict
from dataclasses import asdict
from json import dumps
from pathlib import Path

from anyio.to_thread import run_sync

from ..notebook_data.cell_search import CellSearchMatch, CellSearchResult, run_search
from ..notebook_data.file_store import notebook_lock

_MAX_SEARCH_MATCHES = 100
_MAX_SEARCH_CHECKPOINTS = 128

_NotebookRevision = tuple[int, int, int, int, int]
_search_checkpoints: OrderedDict[tuple[str, int], tuple[_NotebookRevision, CellSearchMatch]] = OrderedDict()


def _notebook_revision(path: Path) -> _NotebookRevision | None:
    try:
        stat = path.stat()
    except OSError:
        # Let the worker report notebook access errors through the usual path.
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


async def search_cells(
    path: str,
    query: str,
    *,
    indices: list[int] | None = None,
    cell_ids: list[str] | None = None,
    search_outputs: bool = False,
    limit: int = 20,
    offset: int = 0,
    regex: bool = False,
    case_sensitive: bool = False,
) -> CellSearchResult:
    """Find matching lines in cell sources and optionally saved outputs.

    Resume with `next_offset` and the same query and filters. Restart at offset 0 if the continuation expires.

    Args:
        query: Nonempty literal text or Python regular expression.
        indices: Zero-based cell positions. Provide either indices or cell_ids, or omit both for all cells. An empty list selects no cells.
        cell_ids: Cell IDs.
        search_outputs: Include saved stream, error, text, and JSON output.
        limit: Maximum matching lines to return, from 1 to 100.
        offset: Cached continuation offset, or 0 to start over.
        regex: Treat the query as a regular expression.
        case_sensitive: Match letter case.
    """
    if not query:
        raise ValueError("Search query must not be empty")
    if not 1 <= limit <= _MAX_SEARCH_MATCHES:
        raise ValueError(f"Search limit must be between 1 and {_MAX_SEARCH_MATCHES}")
    if offset < 0:
        raise ValueError("Search offset must be non-negative")

    if indices is not None and cell_ids is not None:
        raise ValueError("Provide either indices or cell_ids")

    notebook_path = await run_sync(Path(path).resolve)
    search = {
        "path": str(notebook_path), "query": query, "indices": indices, "cell_ids": cell_ids,
        "search_outputs": search_outputs, "regex": regex, "case_sensitive": case_sensitive,
    }
    search_key = dumps(search)
    checkpoint_key = (search_key, offset)
    async with notebook_lock(notebook_path):
        revision = await run_sync(_notebook_revision, notebook_path)
        resume = None
        if offset:
            checkpoint = _search_checkpoints.get(checkpoint_key)
            if checkpoint is None or checkpoint[0] != revision:
                raise ValueError("Search continuation is unavailable. Restart the search with offset 0.")
            _search_checkpoints.move_to_end(checkpoint_key)
            resume = asdict(checkpoint[1])

        request = {**search, "limit": limit, "offset": offset, "resume": resume}
        response = await run_search(dumps(request).encode("utf-8"))
        next_match = response["next_match"] if "result" in response else None
        if resume is not None or next_match is not None:
            # The lock serializes MCP calls in this process. Other editors can write during the search.
            current_revision = await run_sync(_notebook_revision, notebook_path)
            if revision is None or revision != current_revision:
                raise ValueError("Notebook changed during search. Restart the search with offset 0.")
        if next_match is not None and revision is not None and "result" in response:
            next_offset = response["result"]["next_offset"]
            assert next_offset is not None
            next_key = (search_key, next_offset)
            _search_checkpoints[next_key] = (revision, CellSearchMatch(**next_match))
            _search_checkpoints.move_to_end(next_key)
            if len(_search_checkpoints) > _MAX_SEARCH_CHECKPOINTS:
                _search_checkpoints.popitem(last=False)
    if "error" in response:
        raise ValueError(response["error"])
    result = response["result"]
    return CellSearchResult(
        matches=[CellSearchMatch(**match) for match in result["matches"]],
        truncated=result["truncated"],
        next_offset=result["next_offset"],
    )
