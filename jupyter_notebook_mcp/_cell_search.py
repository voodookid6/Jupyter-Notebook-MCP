import asyncio
import logging
import re
import subprocess
from asyncio import create_subprocess_exec
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from json import JSONDecodeError, dumps, load, loads
from pathlib import Path
from sys import executable, stdin, stdout
from typing import Any, cast

from anyio.to_thread import run_sync
from nbformat import NotebookNode

from ._async_utils import wait_for_task
from ._notebook_store import cell_index, notebook_lock, open_cells

_logger = logging.getLogger(__name__)
_MAX_SEARCH_MATCHES = 100
_MAX_SEARCH_LINE_LENGTH = 500
_SEARCH_TIMEOUT_SECONDS = 5
_MAX_WORKER_DIAGNOSTIC_BYTES = 2000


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
    cells. An empty list selects no cells. The search holds the notebook lock
    while the worker reads and scans the saved notebook. The worker times out
    after five seconds.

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

    notebook_path = await run_sync(Path(path).resolve)
    request = dumps({
        "path": str(notebook_path), "query": query, "indices": indices, "cell_ids": cell_ids,
        "search_outputs": search_outputs, "limit": limit, "regex": regex,
        "case_sensitive": case_sensitive,
    }).encode("utf-8")
    async with notebook_lock(notebook_path):
        response = await _run_search(request)
    if "error" in response:
        raise ValueError(response["error"])
    result = response["result"]
    return CellSearchResult(
        matches=[CellSearchMatch(**match) for match in result["matches"]],
        truncated=result["truncated"],
    )


async def _run_search(request: bytes) -> dict[str, Any]:
    # A backtracking regex can hold the GIL, so a worker thread cannot isolate it.
    process = await create_subprocess_exec(
        executable, "-m", "jupyter_notebook_mcp._cell_search",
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
        return cast(dict[str, Any], loads(output))
    except (JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"Notebook search worker returned an invalid response{detail}") from error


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


async def _search_saved_notebook(
    path: str,
    query: str,
    indices: list[int] | None,
    cell_ids: list[str] | None,
    search_outputs: bool,
    limit: int,
    regex: bool,
    case_sensitive: bool,
) -> CellSearchResult:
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


def _worker_main() -> None:
    request = load(stdin.buffer)
    try:
        result = asyncio.run(_search_saved_notebook(**request))
    except (OSError, ValueError) as error:
        response = {"error": str(error)}
    else:
        response = {"result": asdict(result)}
    stdout.buffer.write(dumps(response).encode("utf-8"))


if __name__ == "__main__":
    _worker_main()
