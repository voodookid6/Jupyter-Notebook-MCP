import asyncio
import logging
import re
import subprocess
from asyncio import create_subprocess_exec
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice
from json import JSONDecodeError, dumps, load, loads
from sys import executable, flags, stdin, stdout
from typing import TypedDict, cast

from nbformat import NotebookNode

from .._async_utils import wait_for_task
from .file_store import (
    cell_identifier,
    cell_index,
    cell_source,
    open_cells,
)
from .output_formatting import (
    cell_outputs,
    error_output_text,
    textual_output_mime,
    textual_output_mime_types,
)

_logger = logging.getLogger(__name__)
_MAX_SEARCH_LINE_LENGTH = 500
_SEARCH_TIMEOUT_SECONDS = 5
_MAX_WORKER_DIAGNOSTIC_BYTES = 2000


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


async def run_search(request: bytes) -> _SearchSuccess | _SearchError:
    # A backtracking regex can hold the GIL, so a worker thread cannot isolate it.
    python_flags = ("-P",) if flags.safe_path else ()
    process = await create_subprocess_exec(
        executable, *python_flags, "-m", "jupyter_notebook_mcp.notebook_data.cell_search",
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
