import json
import sys
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory
from typing import Literal, TypeVar
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from fastmcp import Client
from fastmcp.client.transports import ClientTransport, StdioTransport

from jupyter_notebook_mcp.tools.file_tools import ReadCellResult

Transport = TypeVar("Transport", bound=ClientTransport)
ResultT = TypeVar("ResultT", bound=object)


def hash_from_hint(result: ReadCellResult) -> str:
    match = fullmatch(
        r'After reviewing the cell source, pass `content_hash="([A-Za-z0-9_-]+)"` as a literal argument\.',
        result.content_hash_hint,
    )
    assert match is not None, result.content_hash_hint
    return match[1]


class ReadCellWithHash(ReadCellResult):
    @property
    def content_hash(self) -> str:
        return hash_from_hint(self)


def media_client() -> Client[StdioTransport]:
    return Client(StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp", "--allow-media-tools"], keep_alive=False))


def write_notebook(
    path: Path,
    *,
    source: str = "print(1)",
    output: str = "1\n",
    execution_count: int = 1,
    legacy: bool = False,
) -> None:
    cell: dict[str, object] = {
        "cell_type": "code",
        "execution_count": execution_count,
        "metadata": {"tags": [f"run-{execution_count}"]},
        "outputs": [{"output_type": "stream", "name": "stdout", "text": output}],
        "source": source,
    }
    if not legacy:
        cell["id"] = "existing"
    path.write_text(
        json.dumps({"nbformat": 4, "nbformat_minor": 4 if legacy else 5, "metadata": {}, "cells": [cell]}),
        encoding="utf-8",
    )


async def call_cell(
    client: Client[Transport], name: Literal["read_cell"], path: Path, **args: str | int | bool
) -> ReadCellWithHash:
    return await call_tool_as(client, name, path, ReadCellWithHash, **args)


def output_previews(result: ReadCellResult) -> list[dict[str, object]]:
    outputs = result.cell["outputs"]
    assert isinstance(outputs, list)
    previews: list[dict[str, object]] = []
    for output in outputs:
        assert isinstance(output, dict)
        previews.append(output)
    return previews


async def call_tool_as(
    client: Client[Transport],
    name: str,
    path: Path,
    result_type: type[ResultT],
    **args: str | int | bool,
) -> ResultT:
    result = await client.call_tool(name, {"path": str(path), **args})
    assert result.structured_content is not None
    return result_type(**result.structured_content)


class NotebookTestCase(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict("os.environ", {"JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE": sys.executable}))
        self.directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path = self.directory / "my notebook #.ipynb"
        write_notebook(self.path)
