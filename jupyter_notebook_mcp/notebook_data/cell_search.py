import asyncio
import logging
import re
import subprocess
from asyncio import create_subprocess_exec
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice
from json import JSONDecodeError, dumps, load, loads
from pathlib import Path
from sys import executable, stdin, stdout
from typing import TypedDict, cast

from anyio.to_thread import run_sync
from nbformat import NotebookNode

from .._async_utils import wait_for_task
from .file_store import (
    cell_identifier,
    cell_index,
    cell_source,
    notebook_lock,
    open_cells,
)
from .output_formatting import (
    cell_outputs,
    error_output_text,
    textual_output_mime,
    textual_output_mime_types,
)

_logger = logging.getLogger(__name__)
_MAX_SEARCH_MATCHES = 100
_MAX_SEARCH_LINE_LENGTH = 500
_SEARCH_TIMEOUT_SECONDS = 5
_MAX_WORKER_DIAGNOSTIC_BYTES = 2000
_MAX_SEARCH_CHECKPOINTS = 128


@dataclass(frozen=True)
class CellSearchMatch:
    index: int = field(metadata={"description": "Zero-based cell position in the notebook."})
    cell_id: str
    line_number: int = field(metadata={"description": "One-based line number within the source or matched output representation."})
    line: str
    output_index: int | None = field(metadata={"description": "Original zero-based output position, or null for a source match."})
    line_truncated: bool = field(metadata={"description": "True if the returned line was clipped around the match."})
    mime_type: str | None = field(
        default=None, metadata={"description": "Exact MIME type to pass to read_cell_output. Null for source, stream, and error matches."},
    )


@dataclass(frozen=True)
class CellSearchResult:
    matches: list[CellSearchMatch]
    truncated: bool = field(metadata={"description": "True if more matching lines are available."})
    next_offset: int | None = field(
        default=None, metadata={"description": "Cached offset for the next page of the same search, or null on the last page."},
    )


class _MatchPayload(TypedDict):
    index: int
    cell_id: str
    line_number: int
    line: str
    output_index: int | None
    line_truncated: bool
    mime_type: str | None


class _ResultPayload(TypedDict):
    matches: list[_MatchPayload]
    truncated: bool
    next_offset: int | None


class _SearchSuccess(TypedDict):
    result: _ResultPayload
    next_match: _MatchPayload | None


class _SearchError(TypedDict):
    error: str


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
        response = await _run_search(dumps(request).encode("utf-8"))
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


async def _run_search(request: bytes) -> _SearchSuccess | _SearchError:
    # A backtracking regex can hold the GIL, so a worker thread cannot isolate it.
    process = await create_subprocess_exec(
        executable, "-m", "jupyter_notebook_mcp.notebook_data.cell_search",
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    communication = asyncio.create_task(process.communicate(request))

    async def stop_worker() -> None:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await asyncio.gather(communication, return_exceptions=True)
        await process.wait()

    try:
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS):
            output, stderr = await asyncio.shield(communication)
    except BaseException as error:
        await wait_for_task(
            asyncio.create_task(stop_worker()), logger=_logger,
            failure_message="Notebook search worker failed during cancellation",
        )
        if isinstance(error, TimeoutError):
            raise TimeoutError("Notebook search timed out. Narrow the query or select fewer cells.") from error
        raise
    diagnostic = stderr[-_MAX_WORKER_DIAGNOSTIC_BYTES:].decode("utf-8", errors="replace").strip()
    detail = f"\n{diagnostic}" if diagnostic else ""
    if process.returncode != 0:
        raise RuntimeError(f"Notebook search worker failed (exit code {process.returncode}){detail}")
    try:
        # The worker and parent run the same module and share this response format.
        return cast(_SearchSuccess | _SearchError, loads(output))
    except (JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"Notebook search worker returned an invalid response{detail}") from error


def _output_search_text(output: NotebookNode, start_mime_type: str | None) -> Iterator[tuple[str | None, str]]:
    if output["output_type"] == "stream":
        text: str = output["text"]
        yield None, text
    elif output["output_type"] == "error":
        yield None, error_output_text(output)
    else:
        data: dict[str, object] = output.get("data", {})
        mime_types = textual_output_mime_types(data)
        if start_mime_type is not None:
            mime_types = mime_types[mime_types.index(start_mime_type):]
        for mime_type in mime_types:
            yield mime_type, textual_output_mime(mime_type, data[mime_type])


def _cell_search_text(
    cell: NotebookNode, search_outputs: bool, checkpoint: CellSearchMatch | None,
) -> Iterator[tuple[int | None, str | None, str]]:
    start_output = checkpoint.output_index if checkpoint is not None else None
    if start_output is None:
        yield None, None, cell_source(cell)
    if search_outputs:
        outputs = cell_outputs(cell)
        for output_index in range(start_output or 0, len(outputs)):
            start_mime_type = checkpoint.mime_type if checkpoint is not None and output_index == start_output else None
            for mime_type, text in _output_search_text(outputs[output_index], start_mime_type):
                yield output_index, mime_type, text


async def _search_saved_notebook(
    path: str,
    query: str,
    indices: list[int] | None,
    cell_ids: list[str] | None,
    search_outputs: bool,
    limit: int,
    offset: int,
    regex: bool,
    case_sensitive: bool,
    resume: CellSearchMatch | None,
) -> tuple[CellSearchResult, CellSearchMatch | None]:
    try:
        pattern = re.compile(query if regex else re.escape(query), 0 if case_sensitive else re.IGNORECASE)
    except re.error as error:
        raise ValueError(f"Invalid regular expression: {error}") from error
    matches = [resume] if resume is not None else []
    async with open_cells(path) as (_, cells):
        positions: Sequence[int] = range(len(cells))
        if indices is not None:
            positions = sorted({cell_index(cells, index, None) for index in indices})
        elif cell_ids is not None:
            positions = sorted({cell_index(cells, None, cell_id) for cell_id in cell_ids})
        if resume is not None:
            positions = positions[bisect_left(positions, resume.index):]
        for index in positions:
            cell = cells[index]
            cell_id = cell_identifier(cell)
            checkpoint = resume if resume is not None and index == resume.index else None
            for output_index, mime_type, text in _cell_search_text(cell, search_outputs, checkpoint):
                skipped_lines = 0
                if checkpoint is not None and (output_index, mime_type) == (checkpoint.output_index, checkpoint.mime_type):
                    skipped_lines = checkpoint.line_number
                lines = islice(text.splitlines(), skipped_lines, None)
                for line_number, line in enumerate(lines, start=skipped_lines + 1):
                    hit = pattern.search(line)
                    if hit is None:
                        continue
                    line_truncated = len(line) > _MAX_SEARCH_LINE_LENGTH
                    if line_truncated:
                        context = max(0, (_MAX_SEARCH_LINE_LENGTH - len(hit[0])) // 2)
                        start = min(max(0, hit.start() - context), len(line) - _MAX_SEARCH_LINE_LENGTH)
                        line = line[start:start + _MAX_SEARCH_LINE_LENGTH]
                    match = CellSearchMatch(index, cell_id, line_number, line, output_index, line_truncated, mime_type)
                    if len(matches) == limit:
                        # The lookahead match is already known and starts the next page.
                        return CellSearchResult(matches, truncated=True, next_offset=offset + len(matches)), match
                    matches.append(match)
    return CellSearchResult(matches, truncated=False), None


def _worker_main() -> None:
    request = load(stdin.buffer)
    if request["resume"] is not None:
        request["resume"] = CellSearchMatch(**request["resume"])
    try:
        result, next_match = asyncio.run(_search_saved_notebook(**request))
    except (OSError, ValueError) as error:
        response = {"error": str(error)}
    else:
        response = {"result": asdict(result), "next_match": asdict(next_match) if next_match is not None else None}
    stdout.buffer.write(dumps(response).encode("utf-8"))


if __name__ == "__main__":
    _worker_main()
