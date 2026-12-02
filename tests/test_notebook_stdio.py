import json
import sys
from dataclasses import asdict
from urllib.parse import quote

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from mcp.types import TextResourceContents

from tests._support import NotebookTestCase, call_cell, write_notebook


class NotebookStdioTests(NotebookTestCase):
    async def test_stdio_resources_include_the_notebook_path(self) -> None:
        other = self.directory / "another notebook %.ipynb"
        write_notebook(other, source="print(2)")
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp"],
            keep_alive=False, log_file=self.directory / "server.log",
        )

        async with Client(transport) as client:
            tools = await client.list_tools()
            self.assertEqual(
                {tool.name for tool in tools},
                {
                    "create_notebook", "notebook_overview", "read_cell", "read_cells", "read_cell_image", "read_cell_output",
                    "search_cells",
                    "add_cell", "edit_cell",
                    "clear_output", "clear_outputs", "move_cell", "remove_cell", "remove_cells", "execute_cell",
                    "execute_cells", "interrupt_kernel", "stop_kernel",
                },
            )
            overview = await client.call_tool("notebook_overview", {"path": str(self.path)})
            self.assertEqual(overview.structured_content, {"cell_count": 1, "headings": [], "description": None})
            search = await client.call_tool("search_cells", {"path": str(self.path), "query": "print"})
            assert search.structured_content is not None
            [match] = search.structured_content["matches"]
            self.assertEqual(match["line"], "print(1)")
            templates = await client.list_resource_templates()
            self.assertEqual(
                [item.uri_template for item in templates], ["notebook://notebooks/{path}/cells/{cell_id}"]
            )
            for path in (self.path, other):
                expected = await call_cell(client, "read_cell", path, cell_id="existing")
                uri = f"notebook://notebooks/{quote(str(path.resolve()), safe='')}/cells/existing"
                self.assertEqual(expected.uri, uri)
                [resource] = await client.read_resource(uri)
                assert isinstance(resource, TextResourceContents)
                self.assertEqual(resource.mime_type, "application/json")
                self.assertEqual(json.loads(resource.text), asdict(expected))

            cell = await call_cell(client, "read_cell", self.path, index=0)
            executed = await client.call_tool(
                "execute_cell", {"path": str(self.path), "index": 0, "content_hash": cell.content_hash, "python_executable": sys.executable},
            )
            assert executed.structured_content is not None
            self.assertIs(executed.structured_content["fresh_kernel"], True)
            self.assertEqual(executed.structured_content["outputs"][0]["text"], "1\n")
            stopped = await client.call_tool("stop_kernel", {"path": str(self.path)})
            self.assertEqual(stopped.structured_content, {"stopped": True})
