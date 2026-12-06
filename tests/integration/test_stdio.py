import asyncio
import json
import sys
from dataclasses import asdict
from urllib.parse import quote

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from mcp.types import TextContent, TextResourceContents

from tests._support import NotebookTestCase, call_cell, media_client, write_notebook


class NotebookStdioTests(NotebookTestCase):
    async def test_require_notebook_key_gates_writes_and_execution(self) -> None:
        command = ["-m", "jupyter_notebook_mcp"]
        path = self.directory / "keyed notebook.ipynb"
        transport = StdioTransport(
            sys.executable, [*command, "--enable-cell-locking", "--allow-direct-execute"], keep_alive=False,
        )
        async with Client(transport) as client:
            assert client.instructions is not None
            self.assertIn("The notebook key is a knowledge check", client.instructions)
            self.assertIn("run the cell without reading its source first", client.instructions)
            tools = {tool.name: tool for tool in await client.list_tools()}
            unkeyed_tools = {"create_notebook", "notebook_overview", "interrupt_kernel", "stop_kernel"}
            for tool in tools.values():
                assert tool.annotations is not None
                keyed = not tool.annotations.read_only_hint and tool.name not in unkeyed_tools
                self.assertEqual("notebook_key" in tool.input_schema["properties"], keyed, tool.name)
                self.assertEqual("notebook_key" in tool.input_schema.get("required", []), keyed, tool.name)
            for name in ("create_notebook", "notebook_overview"):
                schema = tools[name].output_schema
                assert schema is not None
                self.assertTrue({"path", "notebook_key"} <= set(schema["required"]))

            created = await client.call_tool("create_notebook", {"path": str(path)})
            keys = created.structured_content
            assert keys is not None
            self.assertEqual(keys["path"], str(path))
            self.assertIsInstance(keys["notebook_key"], str)
            self.assertEqual(len(keys["notebook_key"]), 8)
            initial = path.read_bytes()
            metadata_key = "jupyter_notebook_mcp_notebook_key"
            self.assertEqual(json.loads(initial)["metadata"][metadata_key], keys["notebook_key"])
            other_initial = self.path.read_bytes()
            for args, message in (
                ({"path": str(path)}, "notebook_overview returns the notebook_key"),
                ({**keys, "path": str(self.path)}, "notebook_key does not match path"),
                ({**keys, "path": str(self.directory / "missing notebook.ipynb")}, r"missing notebook\.ipynb"),
            ):
                with self.assertRaisesRegex(ToolError, message):
                    await client.call_tool("add_cell", {**args, "source": "print(42)"})
            self.assertEqual(path.read_bytes(), initial)
            self.assertEqual(self.path.read_bytes(), other_initial)

            overviews = await asyncio.gather(*(
                client.call_tool("notebook_overview", {"path": str(self.path)}) for _ in range(2)
            ))
            saved_key = json.loads(self.path.read_bytes())["metadata"][metadata_key]
            self.assertEqual(len(saved_key), 8)
            self.assertNotEqual(saved_key, keys["notebook_key"])
            for overview in overviews:
                assert overview.structured_content is not None
                self.assertEqual(overview.structured_content["notebook_key"], saved_key)

            source = "# validation\nprint(42)"
            added = await client.call_tool("add_cell", {**keys, "source": source})
            assert added.structured_content is not None
            cell_id = added.structured_content["cell_id"]
            with self.assertRaisesRegex(ToolError, "index 0.*read_cell.*content_hash_hint.*notebook_overview.*lock_cell"):
                await client.call_tool("execute_cells", {**keys, "targets": [{"cell_id": cell_id}]})
            read = await call_cell(client, "read_cell", path, cell_id=cell_id)
            self.assertEqual(read.cell["source"], source)
            with self.assertRaises(ToolError):
                await client.call_tool("execute_code", {"path": str(path), "code": "print(42)"})
            with self.assertRaisesRegex(ToolError, "Cell version mismatch"):
                await client.call_tool("execute_cell", {**keys, "cell_id": cell_id, "content_hash": "stale"})
            discovery = await client.call_tool("notebook_overview", {"path": str(path), "cell_id": cell_id})
            assert discovery.structured_content is not None
            header = discovery.structured_content["cell_header"]
            self.assertEqual(header, {"cell_id": cell_id, "comment": "# validation"})
            await client.call_tool(
                "lock_cell_to_allow_hashless_execution", {**keys, "cell_header": header, "content_hash": read.content_hash},
            )
            await client.call_tool("set_kernel_spec", {**keys, "python_executable": sys.executable})
            executed_cell = await client.call_tool("execute_cell", {**keys, "cell_id": cell_id})
            assert executed_cell.structured_content is not None
            self.assertEqual(executed_cell.structured_content["outputs"][0]["text"], "42\n")
            executed = await client.call_tool("execute_cells", {**keys, "targets": [{"cell_id": cell_id}]})
            assert executed.structured_content is not None
            self.assertEqual(executed.structured_content["result"][0]["outputs"][0]["text"], "42\n")
            renamed_path = path.with_name("renamed notebook.ipynb")
            path.rename(renamed_path)
            path_arg = {"path": str(path)}
            interrupted = await client.call_tool("interrupt_kernel", path_arg)
            self.assertEqual(interrupted.structured_content, {"interrupted": False})
            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": True})
            renamed_path.rename(path)

        enabled_transport = StdioTransport(
            sys.executable, command, env={"JUPYTER_NOTEBOOK_MCP_ENABLE_CELL_LOCKING": "true"}, keep_alive=False,
        )
        async with Client(enabled_transport) as client:
            alias = path.parent / ".." / path.parent.name / path.name
            initial = path.read_bytes()
            overview = await client.call_tool("notebook_overview", {"path": str(alias)})
            assert overview.structured_content is not None
            self.assertEqual(overview.structured_content["path"], keys["path"])
            self.assertEqual(overview.structured_content["notebook_key"], keys["notebook_key"])
            self.assertEqual(overview.structured_content["cell_count"], 1)
            self.assertEqual(overview.structured_content["cells_executable_without_hash"], [
                {"cell_id": cell_id, "index": 0, "comment": "# validation"},
            ])
            self.assertEqual(path.read_bytes(), initial)

        transport = StdioTransport(
            sys.executable, command, env={"JUPYTER_NOTEBOOK_MCP_ENABLE_CELL_LOCKING": "0"}, keep_alive=False,
        )
        async with Client(transport) as client:
            unkeyed = {"path": str(path), "cell_id": cell_id}
            for name, args in (
                ("execute_cell", unkeyed),
                ("execute_cells", {"path": str(path), "targets": [{"cell_id": cell_id}]}),
            ):
                with self.subTest(tool=name):
                    with self.assertRaisesRegex(ToolError, "read_cell.*content_hash_hint.*ask the user to enable --enable-cell-locking"):
                        await client.call_tool(name, args)
            edited = await client.call_tool(
                "edit_cell", {**unkeyed, "content_hash": read.content_hash, "source": "# validation\nprint(43)"},
            )
            assert edited.structured_content is not None
            current_hash = edited.structured_content["content_hash"]

        async with Client(enabled_transport) as client:
            overview = await client.call_tool("notebook_overview", {"path": str(path)})
            assert overview.structured_content is not None
            self.assertEqual(overview.structured_content["cells_executable_without_hash"], [])
            target = {**keys, "cell_id": cell_id}
            with self.assertRaisesRegex(ToolError, "is stale"):
                await client.call_tool("execute_cell", target)
            with self.assertRaises(ToolError):
                await client.call_tool("execute_cell", {**target, "content_hash": current_hash})
            await client.call_tool(
                "unlock_cell_and_disallow_hashless_execution", {**keys, "cell_id": cell_id, "content_hash": current_hash},
            )
            reviewed = await call_cell(client, "read_cell", path, cell_id=cell_id)
            self.assertEqual(reviewed.cell["source"], "# validation\nprint(43)")
            await client.call_tool("lock_cell_to_allow_hashless_execution", {
                **keys, "cell_header": {"cell_id": cell_id, "comment": "# validation"}, "content_hash": reviewed.content_hash,
            })
            await client.call_tool("set_kernel_spec", {**keys, "python_executable": sys.executable})
            executed = await client.call_tool("execute_cell", {**keys, "cell_id": cell_id})
            assert executed.structured_content is not None
            self.assertEqual(executed.structured_content["outputs"][0]["text"], "43\n")

    async def test_cli_flags_enable_optional_tools_with_instructions(self) -> None:
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp", "--allow-direct-execute", "--allow-media-tools"],
            env={"JUPYTER_NOTEBOOK_MCP_ALLOW_DIRECT_EXECUTE": "0", "JUPYTER_NOTEBOOK_MCP_ALLOW_MEDIA_TOOLS": "0"},
            keep_alive=False,
        )
        async with Client(transport) as client:
            instructions = client.instructions
            assert instructions is not None
            tools = {tool.name for tool in await client.list_tools()}
            for name in ("execute_code", "read_cell_image", "read_cell_audio"):
                self.assertIn(name, tools)
                self.assertIn(name, instructions)

    async def test_execute_code_env_enables_tool(self) -> None:
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp"],
            env={"JUPYTER_NOTEBOOK_MCP_ALLOW_DIRECT_EXECUTE": "1"}, keep_alive=False,
        )
        async with Client(transport) as client:
            self.assertIn("execute_code", {tool.name for tool in await client.list_tools()})

    async def test_allow_media_tools_enables_both_read_only_tools(self) -> None:
        async with media_client() as client:
            instructions = client.instructions
            assert instructions is not None
            tools = {tool.name: tool for tool in await client.list_tools()}
            for name in ("read_cell_image", "read_cell_audio"):
                self.assertIn(name, instructions)
                annotations = tools[name].annotations
                assert annotations is not None
                self.assertIs(annotations.read_only_hint, True)

    async def test_media_tools_env_enables_both_tools(self) -> None:
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp"],
            env={"JUPYTER_NOTEBOOK_MCP_ALLOW_MEDIA_TOOLS": " True "}, keep_alive=False,
        )
        async with Client(transport) as client:
            tools = {tool.name for tool in await client.list_tools()}
            self.assertTrue({"read_cell_image", "read_cell_audio"} <= tools)

    async def test_stdio_resources_include_the_notebook_path(self) -> None:
        other = self.directory / "another notebook %.ipynb"
        write_notebook(other, source="print(2)")
        transport = StdioTransport(
            sys.executable, ["-m", "jupyter_notebook_mcp"],
            keep_alive=False, log_file=self.directory / "server.log",
        )

        async with Client(transport) as client:
            instructions = client.instructions
            assert instructions is not None
            for term in (
                "notebook_overview", "search_cells", "read_cells", "content_hash", "edit_cell", "fresh_kernel",
                "output_count", "output_indices", "outputs_filtered", "text_mime_types", "kernel_reset", "set_kernel_spec",
            ):
                self.assertIn(term, instructions)
            self.assertNotIn("read_cell_audio", instructions)
            self.assertNotIn("read_cell_image", instructions)

            tools = await client.list_tools()
            self.assertEqual(
                {tool.name for tool in tools},
                {
                    "create_notebook", "notebook_overview", "read_cell", "read_cells", "read_cell_output",
                    "search_cells",
                    "add_cell", "edit_cell",
                    "clear_output", "clear_outputs", "move_cell", "remove_cell", "remove_cells", "execute_cell",
                    "execute_cells", "set_kernel_spec", "kernel_status", "interrupt_kernel", "stop_kernel",
                },
            )
            read_only = {
                "notebook_overview", "read_cell", "read_cells", "read_cell_output", "search_cells",
                "kernel_status",
            }
            additive = {"create_notebook", "add_cell"}
            idempotent_writes = {
                "create_notebook", "edit_cell", "clear_output", "clear_outputs", "set_kernel_spec", "stop_kernel",
            }
            for tool in tools:
                with self.subTest(tool=tool.name):
                    self.assertTrue(tool.description)
                    hints = tool.annotations
                    assert hints is not None
                    self.assertIs(hints.read_only_hint, tool.name in read_only)
                    self.assertIs(hints.destructive_hint, tool.name not in read_only | additive)
                    self.assertIs(hints.idempotent_hint, tool.name in read_only | idempotent_writes)
                    self.assertIs(hints.open_world_hint, tool.name in {"execute_cell", "execute_cells"})

            tools_by_name = {tool.name: tool for tool in tools}
            self.assertNotIn("notebook_key", tools_by_name["add_cell"].input_schema["properties"])
            for name in ("execute_cell", "execute_cells"):
                self.assertNotIn("python_executable", tools_by_name[name].input_schema["properties"])
                self.assertNotIn("kernelspec", tools_by_name[name].input_schema["properties"])
            selection_fields = tools_by_name["set_kernel_spec"].input_schema["properties"]
            self.assertIn("ipykernel_launcher", selection_fields["python_executable"]["description"])
            [kernelspec_schema] = [
                schema for schema in selection_fields["kernelspec"]["anyOf"] if schema["type"] == "object"
            ]
            self.assertEqual(kernelspec_schema["required"], ["name"])
            self.assertIn({"type": "array", "items": {"type": "string"}},
                          kernelspec_schema["properties"]["argv"]["anyOf"])
            overview_schema = tools_by_name["notebook_overview"].output_schema
            assert overview_schema is not None
            headings_description = overview_schema["properties"]["headings"]["description"]
            self.assertIn("At most one entry per Markdown cell", headings_description)
            self.assertIn("first top-level heading", headings_description)
            read_schema = tools_by_name["read_cells"].output_schema
            assert read_schema is not None
            read_fields = read_schema["properties"]["result"]["items"]["properties"]
            self.assertIn("preview order", read_fields["output_indices"]["description"])
            single_cell_schema = tools_by_name["read_cell"].output_schema
            assert single_cell_schema is not None
            for fields in (single_cell_schema["properties"], read_fields):
                self.assertIn("content_hash_hint", fields)
                self.assertNotIn("content_hash", fields)

            execution_schema = tools_by_name["execute_cells"].output_schema
            assert execution_schema is not None
            execution_result = execution_schema["properties"]["result"]
            self.assertIn("One result per processed cell, in first-occurrence order", execution_result["description"])
            self.assertIn("multiple entries in `outputs`", execution_result["description"])
            self.assertIn("all later targets are omitted", execution_result["description"])
            execution_fields = execution_result["items"]["properties"]
            self.assertIn("May contain multiple", execution_fields["outputs"]["description"])
            self.assertIn("first result", execution_fields["fresh_kernel"]["description"])
            self.assertIn("saved outputs", execution_fields["skipped"]["description"])

            search_schema = tools_by_name["search_cells"].output_schema
            assert search_schema is not None
            self.assertIn("last page", search_schema["properties"]["next_offset"]["description"])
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

            await client.call_tool("set_kernel_spec", {"path": str(self.path), "python_executable": sys.executable})
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})
            cell = await call_cell(client, "read_cell", self.path, index=0)
            executed = await client.call_tool(
                "execute_cell", {"path": str(self.path), "index": 0, "content_hash": cell.content_hash},
            )
            assert executed.structured_content is not None
            self.assertIs(executed.structured_content["fresh_kernel"], True)
            self.assertEqual(executed.structured_content["outputs"][0]["text"], "1\n")
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": True, "busy": False})
            stopped = await client.call_tool("stop_kernel", {"path": str(self.path)})
            self.assertEqual(stopped.structured_content, {"stopped": True})
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})

    async def test_execution_timeout_returns_structured_details_over_stdio(self) -> None:
        write_notebook(self.path, source="import time\nprint('partial', flush=True)\nwhile True:\n    time.sleep(0.05)")
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp"], keep_alive=False)
        async with Client(transport) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool("set_kernel_spec", {"path": str(self.path), "python_executable": sys.executable})
            result = await client.call_tool("execute_cell", {
                "path": str(self.path), "cell_id": cell.cell_id, "content_hash": cell.content_hash, "timeout": 2,
            }, timeout=15, raise_on_error=False)

            self.assertTrue(result.is_error)
            details = result.structured_content
            assert details is not None
            self.assertEqual(details["error"], "execution_timeout")
            self.assertEqual(details["cell_id"], cell.cell_id)
            self.assertIsInstance(details["kernel_reset"], bool)
            self.assertEqual(details["outputs"][0]["text"], "partial\n")

    async def test_unexpected_kernel_exit_reports_bounded_runtime_stderr(self) -> None:
        # Keep file descriptor 2 attached to the process stderr pipe during execution.
        launcher = self.directory / "ipykernel_launcher.py"
        launcher.write_text(
            "from ipykernel.kernelapp import IPKernelApp\nIPKernelApp.launch_instance(capture_fd_output=False)\n",
            encoding="utf-8",
        )
        write_notebook(self.path, source=(
            "import os\n"
            "os.write(2, b'early runtime stderr\\n' + b'x' * (1024 * 1024) + b'\\nruntime crash marker\\n')\n"
            "os._exit(17)\n"
        ))
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp"], keep_alive=False)
        async with Client(transport) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool("set_kernel_spec", {"path": str(self.path), "python_executable": sys.executable})
            result = await client.call_tool("execute_cell", {
                "path": str(self.path), "index": 0, "content_hash": cell.content_hash,
            }, timeout=15, raise_on_error=False)
            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Kernel died", error.text)
            self.assertIn("Kernel stderr:\n", error.text)
            stderr = error.text.split("Kernel stderr:\n", 1)[1]
            self.assertIn("runtime crash marker", stderr)
            self.assertNotIn("early runtime stderr", stderr)
            self.assertLessEqual(len(stderr.encode("utf-8")), 4096)
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})

    async def test_kernel_startup_stderr_is_bounded_and_keeps_stdio_responsive(self) -> None:
        # The kernel's working directory is first on sys.path for python -m.
        launcher = self.directory / "ipykernel_launcher.py"
        launcher.write_text(
            "import sys\n"
            "print('kernel startup stdout', flush=True)\n"
            "sys.stderr.write('early stderr\\n' + 'x' * (1024 * 1024) + '\\nstartup failure marker\\n')\n"
            "sys.stderr.flush()\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp"], keep_alive=False)
        async with Client(transport) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool("set_kernel_spec", {"path": str(self.path), "python_executable": sys.executable})
            result = await client.call_tool("execute_cell", {
                "path": str(self.path), "index": 0, "content_hash": cell.content_hash,
            }, timeout=10, raise_on_error=False)
            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Kernel startup stderr:\n", error.text)
            stderr = error.text.split("Kernel startup stderr:\n", 1)[1]
            self.assertIn("startup failure marker", stderr)
            self.assertNotIn("early stderr", stderr)
            self.assertNotIn("kernel startup stdout", error.text)
            self.assertLessEqual(len(stderr.encode("utf-8")), 4096)
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})

    async def test_kernel_starts_after_writing_more_stderr_than_a_pipe_can_hold(self) -> None:
        launcher = self.directory / "ipykernel_launcher.py"
        launcher.write_text(
            "import sys\n"
            "from ipykernel.kernelapp import IPKernelApp\n"
            "sys.stderr.buffer.write(b'x' * (2 * 1024 * 1024))\n"
            "sys.stderr.flush()\n"
            "IPKernelApp.launch_instance()\n",
            encoding="utf-8",
        )
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp"], keep_alive=False)
        async with Client(transport) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool("set_kernel_spec", {"path": str(self.path), "python_executable": sys.executable})
            result = await client.call_tool("execute_cell", {
                "path": str(self.path), "index": 0, "content_hash": cell.content_hash,
            }, timeout=20)
            assert result.structured_content is not None
            self.assertIs(result.structured_content["fresh_kernel"], True)
            self.assertEqual(result.structured_content["outputs"], [
                {"output_type": "stream", "name": "stdout", "text": "1\n"},
            ])

    async def test_kernel_status_remains_responsive_during_execution(self) -> None:
        started = self.directory / "cell-started"
        release = self.directory / "release-cell"
        write_notebook(self.path, source=(
            "from pathlib import Path\n"
            "from time import sleep\n"
            f"Path({str(started)!r}).touch()\n"
            f"while not Path({str(release)!r}).is_file():\n"
            "    sleep(0.05)\n"
            "print('finished')\n"
        ))
        transport = StdioTransport(sys.executable, ["-m", "jupyter_notebook_mcp"], keep_alive=False)
        async with Client(transport) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            path_args = {"path": str(self.path)}
            await client.call_tool("set_kernel_spec", {**path_args, "python_executable": sys.executable})
            async with asyncio.TaskGroup() as tasks:
                execution = tasks.create_task(client.call_tool("execute_cell", {
                    **path_args, "index": 0, "content_hash": cell.content_hash,
                    "timeout": 30,
                }, timeout=35))
                try:
                    async with asyncio.timeout(15):
                        while not started.is_file():
                            if execution.done():
                                await execution
                                self.fail("Cell execution completed before writing the start marker")
                            await asyncio.sleep(0.05)
                    status = await client.call_tool("kernel_status", path_args, timeout=3)
                    self.assertEqual(status.structured_content, {"alive": True, "busy": True})
                    self.assertFalse(execution.done())
                finally:
                    release.touch()

            result = execution.result()
            assert result.structured_content is not None
            self.assertEqual(result.structured_content["outputs"], [
                {"output_type": "stream", "name": "stdout", "text": "finished\n"},
            ])
            status = await client.call_tool("kernel_status", path_args, timeout=3)
            self.assertEqual(status.structured_content, {"alive": True, "busy": False})
