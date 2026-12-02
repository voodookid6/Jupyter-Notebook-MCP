import asyncio
import json
from os import environ, name
from pathlib import Path
from sys import executable
from sysconfig import get_path
from typing import Any
from unittest.mock import patch
from venv import EnvBuilder

from fastmcp import Client
from mcp.types import TextContent
from nbclient import NotebookClient
from nbformat import NotebookNode

from jupyter_notebook_mcp._notebook_store import DEFAULT_MAX_OUTPUT_CHARS, CellVersion
from jupyter_notebook_mcp.notebook_cell_executions import ExecutedCell
from jupyter_notebook_mcp.notebook_file_tools import EditedCell
from jupyter_notebook_mcp.server import mcp
from tests._support import NotebookTestCase, call_cell, call_tool_as, write_notebook


class NotebookExecutionTests(NotebookTestCase):
    async def test_execution_uses_the_client_python(self) -> None:
        environment = self.directory / "client environment"
        await asyncio.to_thread(EnvBuilder(with_pip=False).create, environment)
        python = environment / ("Scripts/python.exe" if name == "nt" else "bin/python")
        write_notebook(self.path, source="import sys\nprint(sys.executable + '\\n' + sys.prefix)")
        jupyter_data = self.directory / "jupyter"

        # Make the test's ipykernel available without installing packages into the client venv.
        with patch.dict(environ, {"PYTHONPATH": get_path("purelib"), "JUPYTER_PATH": str(jupyter_data)}):
            environ.pop("JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE", None)
            async with Client(mcp) as client:
                cell = await call_cell(client, "read_cell", self.path, index=0)
                args = {"path": str(self.path), "index": 0, "content_hash": cell.content_hash}
                unconfigured = await client.call_tool("execute_cell", args, raise_on_error=False)
                self.assertTrue(unconfigured.is_error)

                first = await client.call_tool("execute_cell", {**args, "python_executable": str(python)})
                assert first.structured_content is not None
                lines = first.structured_content["outputs"][0]["text"].splitlines()
                self.assertEqual([Path(line) for line in lines], [python, environment])
                self.assertIs(first.structured_content["fresh_kernel"], True)

                changed = await client.call_tool(
                    "execute_cell", {**args, "python_executable": executable}, raise_on_error=False,
                )
                self.assertTrue(changed.is_error)
                reused = await client.call_tool("execute_cell", args)
                assert reused.structured_content is not None
                self.assertIs(reused.structured_content["fresh_kernel"], False)

                await client.call_tool("stop_kernel", {"path": str(self.path)})
                meta = {"display_name": "Client Python", "language": "python"}
                spec = jupyter_data / "kernels" / "client-python"
                spec.mkdir(parents=True)
                (spec / "kernel.json").write_text(json.dumps({
                    **meta, "argv": [str(python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                }), encoding="utf-8")
                notebook = json.loads(self.path.read_text(encoding="utf-8"))
                notebook["metadata"]["kernelspec"] = {**meta, "name": "client-python"}
                self.path.write_text(json.dumps(notebook), encoding="utf-8")
                configured = await client.call_tool("execute_cell", args)
                assert configured.structured_content is not None
                lines = configured.structured_content["outputs"][0]["text"].splitlines()
                self.assertEqual([Path(line) for line in lines], [python, environment])

    async def test_execute_checks_hash_and_reuses_kernel_until_stopped(self) -> None:
        write_notebook(self.path, source="value = 42")
        async with Client(mcp) as client:
            initial = await call_cell(client, "read_cell", self.path, index=0)
            runner = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(value)")
            path_arg = {"path": str(self.path)}
            initial_args = {**path_arg, "index": 0, "content_hash": initial.content_hash}
            runner_args = {**path_arg, "cell_id": runner.cell_id, "content_hash": runner.content_hash}
            before = self.path.read_bytes()
            stale = await client.call_tool(
                "execute_cell", {**initial_args, "content_hash": "stale"}, raise_on_error=False,
            )
            self.assertTrue(stale.is_error)
            self.assertEqual(self.path.read_bytes(), before)
            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": False})

            first = await client.call_tool("execute_cell", initial_args)
            second = await client.call_tool("execute_cell", runner_args)
            assert first.structured_content is not None and second.structured_content is not None
            self.assertIs(first.structured_content["fresh_kernel"], True)
            self.assertIs(second.structured_content["fresh_kernel"], False)

            saved = await call_cell(client, "read_cell", self.path, cell_id=runner.cell_id, include_outputs=True)
            self.assertEqual(saved.content_hash, runner.content_hash)
            self.assertEqual(saved.cell["outputs"], [{"output_type": "stream", "name": "stdout", "text": "42\n"}])
            self.assertEqual(second.structured_content["outputs"], saved.cell["outputs"])

            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": True})
            restarted = await client.call_tool("execute_cell", runner_args)
            assert restarted.structured_content is not None
            self.assertIs(restarted.structured_content["fresh_kernel"], True)
            self.assertEqual(restarted.structured_content["outputs"][0]["ename"], "NameError")

    async def test_execution_truncates_responses_and_saves_full_output(self) -> None:
        output_length = 2 * DEFAULT_MAX_OUTPUT_CHARS
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>plot</text></svg>'
        source = (
            "from IPython.display import display\n"
            f"display({{'text/html': 'y' * {output_length}}}, raw=True)\n"
            f"display({{'text/plain': 'plot', 'image/svg+xml': {svg!r}}}, raw=True)\n"
            f"print('x' * {output_length})"
        )
        write_notebook(self.path, source=source)
        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source=source)
            path = {"path": str(self.path)}
            single = await client.call_tool("execute_cell", {**path, "index": 0, "content_hash": cell.content_hash})
            batch = await client.call_tool(
                "execute_cells", {**path, "targets": [{"index": 1, "content_hash": second.content_hash}]},
            )
            assert single.structured_content is not None and batch.structured_content is not None
            for call_result in (single, batch):
                self.assertTrue(all(isinstance(item, TextContent) for item in call_result.content))
            for result in (single.structured_content, *batch.structured_content["result"]):
                self.assertTrue(result["outputs_truncated"])
                self.assertTrue(result["outputs_filtered"])
                self.assertEqual(result["output_count"], 3)
                self.assertEqual(result["output_indices"], [1, 2])
                outputs = result["outputs"]
                self.assertLessEqual(len(json.dumps(outputs, separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS)
                descriptor, preview = outputs
                self.assertEqual(descriptor["data"], {"text/plain": "plot"})
                self.assertEqual(descriptor["images"], [{"mime_type": "image/svg+xml"}])
                self.assertTrue(preview["text"])
                saved = await call_cell(
                    client, "read_cell", self.path, index=result["index"],
                    include_outputs=True, max_output_chars=5 * DEFAULT_MAX_OUTPUT_CHARS,
                )
                self.assertFalse(saved.outputs_truncated)
                self.assertTrue(saved.outputs_filtered)
                self.assertEqual(saved.output_count, 3)
                self.assertEqual(saved.output_indices, [1, 2])
                display, stream = saved.cell["outputs"]
                self.assertEqual(display, descriptor)
                self.assertEqual(stream["text"], "x" * output_length + "\n")
                stored = json.loads(self.path.read_bytes())["cells"][result["index"]]["outputs"]
                self.assertEqual("".join(stored[0]["data"]["text/html"]), "y" * output_length)
                self.assertEqual("".join(stored[1]["data"]["image/svg+xml"]), svg)

    async def test_execution_prioritizes_the_last_display_over_all_earlier_displays(self) -> None:
        output_length = 2 * DEFAULT_MAX_OUTPUT_CHARS
        full_texts = ["x" * output_length, "y" * output_length, "z" * output_length]
        write_notebook(
            self.path,
            source=(
                "from IPython.display import display\n"
                f"display({{'text/plain': 'x' * {output_length}}}, raw=True)\n"
                f"display({{'text/plain': 'y' * {output_length}}}, raw=True)\n"
                f"display({{'text/plain': 'z' * {output_length}}}, raw=True)"
            ),
        )
        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            result = await call_tool_as(
                client, "execute_cell", self.path, ExecutedCell, index=0, content_hash=cell.content_hash,
            )
            self.assertTrue(result.outputs_truncated)
            self.assertFalse(result.outputs_filtered)
            self.assertEqual(result.output_count, 3)
            outputs = result.outputs
            self.assertLessEqual(len(json.dumps(outputs, separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS)
            self.assertEqual([output["output_type"] for output in outputs], ["display_data"] * 3)
            previews = [output["data"]["text/plain"] for output in outputs]
            for full_text, preview in zip(full_texts, previews, strict=True):
                self.assertTrue(preview)
                self.assertTrue(full_text.startswith(preview))
                self.assertLess(len(preview), len(full_text))
            sizes = [len(json.dumps(output, separators=(",", ":"))) + 1 for output in outputs]
            self.assertLessEqual(abs(sizes[0] - sizes[1]), 1)
            self.assertLessEqual(abs(sizes[-1] - 3 * sum(sizes[:-1])), 3)

            saved = await call_cell(
                client, "read_cell", self.path, index=0, include_outputs=True,
                max_output_chars=7 * DEFAULT_MAX_OUTPUT_CHARS,
            )
            self.assertFalse(saved.outputs_truncated)
            self.assertEqual([output["data"]["text/plain"] for output in saved.cell["outputs"]], full_texts)

    async def test_execution_timeout_applies_to_each_cell(self) -> None:
        output_length = 2 * DEFAULT_MAX_OUTPUT_CHARS
        write_notebook(
            self.path, source=f"from time import sleep\nprint('partial ' + 'x' * {output_length}, flush=True)\nsleep(5)",
        )
        full_output = "partial " + "x" * output_length + "\n"
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            slow = await call_cell(client, "read_cell", self.path, index=0)
            quick = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('quick')")
            slow_target = {"index": 0, "content_hash": slow.content_hash}
            quick_target = {"cell_id": quick.cell_id, "content_hash": quick.content_hash}

            for tool, args in (
                ("execute_cell", slow_target),
                ("execute_cells", {"targets": [quick_target, slow_target]}),
            ):
                with self.subTest(tool=tool):
                    timed_out = await client.call_tool(tool, {**path_arg, **args, "timeout": 1}, raise_on_error=False)
                    self.assertTrue(timed_out.is_error)
                    error = timed_out.content[0]
                    assert isinstance(error, TextContent)
                    self.assertIn("timed out", error.text)
                    self.assertIn("sleep(5)", error.text)
                    preview = json.loads(error.text.rsplit("\nPartial output preview:\n", 1)[1])
                    self.assertEqual((preview["index"], preview["cell_id"]), (0, slow.cell_id))
                    self.assertEqual(preview["output_count"], 1)
                    self.assertEqual(preview["output_indices"], [0])
                    self.assertTrue(preview["outputs_truncated"])
                    self.assertFalse(preview["outputs_filtered"])
                    self.assertLessEqual(
                        len(json.dumps(preview["outputs"], separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS,
                    )
                    [output] = preview["outputs"]
                    self.assertTrue(output["text"].startswith("partial "))
                    self.assertTrue(full_output.startswith(output["text"]))
                    timed_out_cell = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
                    saved_output = await client.call_tool("read_cell_output", {
                        **path_arg, "index": 0, "output_index": 0, "max_output_chars": 3 * DEFAULT_MAX_OUTPUT_CHARS,
                    })
                    assert saved_output.structured_content is not None
                    self.assertEqual(saved_output.structured_content["output"]["text"], full_output)
                    self.assertEqual(timed_out_cell.cell["outputs"], preview["outputs"])
                    if tool == "execute_cells":
                        saved = await call_cell(client, "read_cell", self.path, cell_id=quick.cell_id, include_outputs=True)
                        self.assertEqual(saved.cell["outputs"][0]["text"], "quick\n")
                    stopped = await client.call_tool("stop_kernel", path_arg)
                    self.assertEqual(stopped.structured_content, {"stopped": False})

    async def test_iopub_timeout_after_execute_reply_stops_batch_and_preserves_partial_output(self) -> None:
        write_notebook(self.path, source="print('partial', flush=True)")
        process_message = NotebookClient.process_message

        def drop_idle(
            client: NotebookClient, message: dict[str, Any], cell: NotebookNode, cell_index: int,
        ) -> NotebookNode | None:
            if cell_index == 0 and message["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
                return None
            return process_message(client, message, cell, cell_index)

        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            later = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('later')")
            args = {
                "path": str(self.path),
                "targets": [
                    {"cell_id": cell.cell_id, "content_hash": cell.content_hash}
                    for cell in (first, later)
                ],
                "continue_on_error": True,
            }
            with patch.object(NotebookClient, "process_message", new=drop_idle):
                result = await client.call_tool("execute_cells", args, raise_on_error=False)

            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Timeout waiting for IOPub output", error.text)
            preview = json.loads(error.text.rsplit("\nPartial output preview:\n", 1)[1])
            self.assertEqual((preview["index"], preview["cell_id"]), (0, first.cell_id))
            self.assertFalse(preview["outputs_truncated"])
            partial = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(preview["outputs"], [{"output_type": "stream", "name": "stdout", "text": "partial\n"}])
            self.assertEqual(partial.cell["outputs"], preview["outputs"])
            untouched = await call_cell(client, "read_cell", self.path, cell_id=later.cell_id, include_outputs=True)
            self.assertEqual(untouched.cell["outputs"], [])
            self.assertIsNone(untouched.cell["execution_count"])
            stopped = await client.call_tool("stop_kernel", {"path": str(self.path)})
            self.assertEqual(stopped.structured_content, {"stopped": False})

    async def test_idle_kernel_expires(self) -> None:
        write_notebook(self.path, source="print('fresh' if 'used' not in globals() else 'reused'); used = True")
        settings = {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.25"}
        with patch.dict("os.environ", settings):
            async with Client(mcp) as client:
                cell = await call_cell(client, "read_cell", self.path, index=0)
                args = {"path": str(self.path), "index": 0, "content_hash": cell.content_hash}
                await client.call_tool("execute_cell", args)
                await asyncio.sleep(0.5)
                stopped = await client.call_tool("stop_kernel", {"path": str(self.path)})
                self.assertEqual(stopped.structured_content, {"stopped": False})
                restarted = await client.call_tool("execute_cell", args)
                assert restarted.structured_content is not None
                self.assertIs(restarted.structured_content["fresh_kernel"], True)
                self.assertEqual(restarted.structured_content["outputs"][0]["text"], "fresh\n")

    async def test_failed_kernel_start_leaves_no_kernel_to_reuse(self) -> None:
        async def fail_to_connect(_client: NotebookClient) -> None:
            raise RuntimeError("failed to connect to the new kernel")

        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            args = {**path_arg, "index": 0, "content_hash": cell.content_hash}
            with patch.object(NotebookClient, "async_start_new_kernel_client", new=fail_to_connect):
                failed = await client.call_tool("execute_cell", args, raise_on_error=False)
            self.assertTrue(failed.is_error)
            error = failed.content[0]
            assert isinstance(error, TextContent)
            self.assertIn("failed to connect to the new kernel", error.text)
            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": False})

            recovered = await client.call_tool("execute_cell", args)
            assert recovered.structured_content is not None
            self.assertIs(recovered.structured_content["fresh_kernel"], True)

    async def test_execution_serializes_one_notebook_and_leaves_other_requests_responsive(self) -> None:
        other = self.directory / "other.ipynb"
        write_notebook(other, source="print(2)")
        executing = asyncio.Event()
        release = asyncio.Event()

        async def pause_execution(_client: NotebookClient, cell: NotebookNode, _index: int) -> NotebookNode:
            executing.set()
            await release.wait()
            return cell

        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            args = {"path": str(self.path), "index": 0, "content_hash": cell.content_hash}
            with patch.object(NotebookClient, "async_execute_cell", new=pause_execution):
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(client.call_tool("execute_cell", args))
                    try:
                        await asyncio.wait_for(executing.wait(), timeout=15)
                        same = tasks.create_task(call_cell(client, "read_cell", self.path, index=0))
                        separate = await asyncio.wait_for(call_cell(client, "read_cell", other, index=0), timeout=5)
                        self.assertEqual(separate.cell["source"], "print(2)")
                        self.assertFalse(same.done())
                    finally:
                        release.set()
                self.assertEqual(same.result().cell_id, cell.cell_id)

    async def test_fresh_kernel_tracks_startup_even_when_nbclient_skips_a_cell(self) -> None:
        write_notebook(self.path, source="")
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            empty = await call_cell(client, "read_cell", self.path, index=0)
            first = await client.call_tool(
                "execute_cell", {**path_arg, "index": 0, "content_hash": empty.content_hash},
            )
            populated = await call_tool_as(client, "add_cell", self.path, CellVersion, source="pass")
            second = await client.call_tool(
                "execute_cell", {**path_arg, "cell_id": populated.cell_id, "content_hash": populated.content_hash},
            )
            assert first.structured_content is not None and second.structured_content is not None
            self.assertIs(first.structured_content["fresh_kernel"], True)
            self.assertIs(second.structured_content["fresh_kernel"], False)
            self.assertIs(first.structured_content["skipped"], True)
            self.assertIs(second.structured_content["skipped"], False)
            self.assertEqual(second.structured_content["outputs"], [])

    async def test_live_display_updates_follow_a_cell_across_calls(self) -> None:
        write_notebook(self.path, source="from IPython.display import display\nhandle = display('before', display_id=True)")
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool(
                "execute_cell", {**path_arg, "cell_id": original.cell_id, "content_hash": original.content_hash},
            )
            await call_tool_as(client, "add_cell", self.path, CellVersion, index=0, source="# Inserted", cell_type="markdown")
            updater = await call_tool_as(client, "add_cell", self.path, CellVersion, source="handle.update('after')")
            executed = await client.call_tool(
                "execute_cell", {**path_arg, "cell_id": updater.cell_id, "content_hash": updater.content_hash},
            )
            assert executed.structured_content is not None
            self.assertIs(executed.structured_content["fresh_kernel"], False)
            moved = await call_cell(client, "read_cell", self.path, cell_id=original.cell_id, include_outputs=True)
            self.assertEqual(moved.index, 1)
            self.assertEqual(moved.cell["outputs"], [{
                "output_type": "display_data", "data": {"text/plain": "'after'"}, "metadata": {},
            }])

    async def test_rerunning_a_cell_drops_obsolete_display_references(self) -> None:
        write_notebook(self.path, source="from IPython.display import display\nhandle = display('before', display_id=True)")
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            original = await call_cell(client, "read_cell", self.path, index=0)
            await client.call_tool(
                "execute_cell", {**path_arg, "index": 0, "content_hash": original.content_hash},
            )
            replacement = await call_tool_as(
                client, "edit_cell", self.path, EditedCell, index=0, source="pass", content_hash=original.content_hash,
            )
            updater = await call_tool_as(client, "add_cell", self.path, CellVersion, source="handle.update('after')")
            result = await client.call_tool("execute_cells", {**path_arg, "targets": [
                {"index": 0, "content_hash": replacement.content_hash},
                {"cell_id": updater.cell_id, "content_hash": updater.content_hash},
            ]})
            assert result.structured_content is not None
            rerun, update = result.structured_content["result"]
            self.assertEqual(rerun["outputs"], [])
            self.assertEqual(update["outputs"], [])

    async def test_execute_cells_continue_on_error_runs_later_targets_in_request_order(self) -> None:
        write_notebook(self.path, source="print(value)")
        async with Client(mcp) as client:
            reader = await call_cell(client, "read_cell", self.path, index=0)
            setup = await call_tool_as(client, "add_cell", self.path, CellVersion, source="value = 42")
            failing = await call_tool_as(client, "add_cell", self.path, CellVersion, source="raise ValueError('example')")
            path_arg = {"path": str(self.path)}
            setup_target = {"cell_id": setup.cell_id, "content_hash": setup.content_hash}
            reader_target = {"index": 0, "content_hash": reader.content_hash}
            failing_target = {"index": failing.index, "content_hash": failing.content_hash}
            before = self.path.read_bytes()
            rejected = await client.call_tool(
                "execute_cells", {**path_arg, "targets": [setup_target, {**reader_target, "content_hash": "stale"}]},
                raise_on_error=False,
            )
            self.assertTrue(rejected.is_error)
            self.assertEqual(self.path.read_bytes(), before)
            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": False})

            executed = await client.call_tool(
                "execute_cells",
                {**path_arg, "targets": [setup_target, failing_target, reader_target], "continue_on_error": True},
            )
            assert executed.structured_content is not None
            first, second, third = executed.structured_content["result"]
            self.assertEqual([first["index"], second["index"], third["index"]], [1, 2, 0])
            self.assertEqual([first["fresh_kernel"], second["fresh_kernel"], third["fresh_kernel"]], [True, False, False])
            self.assertEqual(second["outputs"][0]["ename"], "ValueError")
            self.assertEqual(third["outputs"][0]["text"], "42\n")
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(saved.cell["outputs"], third["outputs"])
            self.assertEqual(saved.content_hash, reader.content_hash)

    async def test_execute_cells_saves_once_when_the_batch_ends(self) -> None:
        write_notebook(self.path, source="print('first result')")
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(
                client, "add_cell", self.path, CellVersion,
                source=(
                    "import json\n"
                    "from pathlib import Path\n"
                    f"notebook = json.loads(Path({str(self.path)!r}).read_text(encoding='utf-8'))\n"
                    "print(''.join(notebook['cells'][0]['outputs'][0]['text']), end='')"
                ),
            )
            executed = await client.call_tool("execute_cells", {
                "path": str(self.path),
                "targets": [
                    {"cell_id": cell.cell_id, "content_hash": cell.content_hash}
                    for cell in (first, second)
                ],
            })
            assert executed.structured_content is not None
            _, reader = executed.structured_content["result"]
            self.assertEqual(reader["outputs"][0]["text"], "1\n")
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(saved.cell["outputs"][0]["text"], "first result\n")

    async def test_execute_cells_stops_after_the_first_cell_error_by_default(self) -> None:
        write_notebook(self.path, source="print('ran')", output="old output\n")
        execute_cell = NotebookClient.async_execute_cell

        async def append_late_output(client: NotebookClient, cell: NotebookNode, index: int) -> NotebookNode:
            try:
                return await execute_cell(client, cell, index)
            finally:
                if cell.outputs and cell.outputs[-1]["output_type"] == "error":
                    cell.outputs.append(NotebookNode(output_type="stream", name="stdout", text="after error\n"))

        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            failing = await call_tool_as(
                client, "add_cell", self.path, CellVersion,
                source="print('before error')\nraise ValueError('example')",
            )
            later = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('should not run')")
            before = await call_cell(client, "read_cell", self.path, cell_id=later.cell_id, include_outputs=True)

            with patch.object(NotebookClient, "async_execute_cell", new=append_late_output):
                executed = await client.call_tool("execute_cells", {
                    "path": str(self.path),
                    "targets": [
                        {"cell_id": cell.cell_id, "content_hash": cell.content_hash}
                        for cell in (first, failing, later)
                    ],
                })
            assert executed.structured_content is not None
            succeeded, failed = executed.structured_content["result"]
            self.assertEqual([succeeded["cell_id"], failed["cell_id"]], [first.cell_id, failing.cell_id])
            self.assertEqual(succeeded["outputs"][0]["text"], "ran\n")
            self.assertEqual(failed["outputs"][0]["text"], "before error\n")
            self.assertIs(failed["skipped"], False)
            self.assertEqual(failed["outputs"][-2]["ename"], "ValueError")
            self.assertEqual(failed["outputs"][-1]["text"], "after error\n")
            for result in (succeeded, failed):
                saved = await call_cell(
                    client, "read_cell", self.path, cell_id=result["cell_id"], include_outputs=True,
                )
                self.assertEqual(saved.cell["outputs"], result["outputs"])
            after = await call_cell(client, "read_cell", self.path, cell_id=later.cell_id, include_outputs=True)
            self.assertEqual(after.cell, before.cell)

    async def test_execute_cells_ignores_saved_error_output_on_skipped_cell(self) -> None:
        notebook = json.loads(self.path.read_bytes())
        skipped = notebook["cells"][0]
        skipped["metadata"]["tags"] = ["skip-execution"]
        skipped["outputs"] = [{
            "output_type": "error", "ename": "ValueError", "evalue": "previous run", "traceback": [],
        }]
        self.path.write_text(json.dumps(notebook), encoding="utf-8")
        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('ran')")
            executed = await client.call_tool("execute_cells", {
                "path": str(self.path),
                "targets": [
                    {"cell_id": cell.cell_id, "content_hash": cell.content_hash}
                    for cell in (first, second)
                ],
            })
            assert executed.structured_content is not None
            skipped_result, executed_result = executed.structured_content["result"]
            self.assertIs(skipped_result["skipped"], True)
            self.assertIs(executed_result["skipped"], False)
            self.assertEqual(skipped_result["outputs"], skipped["outputs"])
            self.assertEqual(executed_result["outputs"][0]["text"], "ran\n")

    async def test_interrupt_kernel_returns_false_with_no_kernel(self) -> None:
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            interrupted = await client.call_tool("interrupt_kernel", path_arg)
            self.assertEqual(interrupted.structured_content, {"interrupted": False})

    async def test_interrupt_kernel_interrupts_running_kernel(self) -> None:
        async with Client(mcp) as client:
            cell = await call_cell(
                client, "read_cell", self.path, index=0,
            )

            # Initialize the kernel and establish persistent state.
            edited = await call_tool_as(
                client, "edit_cell", self.path, EditedCell,
                cell_id=cell.cell_id,
                source="sentinel = 12345",
                content_hash=cell.content_hash,
            )

            initialized = await call_tool_as(
                client, "execute_cell", self.path,
                cell_id=edited.cell_id,
                content_hash=edited.content_hash,
                result_type=ExecutedCell
            )

            started = self.directory / "interrupt-cell-started"
            edited = await call_tool_as(
                client, "edit_cell", self.path, EditedCell,
                cell_id=initialized.cell_id,
                source=(
                    "from pathlib import Path\n"
                    f"Path({str(started)!r}).touch()\n"
                    "while True:\n"
                    "    pass"
                ),
                content_hash=edited.content_hash,
            )

            async with asyncio.TaskGroup() as tasks:
                execute_task = tasks.create_task(
                    client.call_tool(
                        "execute_cell",
                        {
                            "path": str(self.path),
                            "cell_id": edited.cell_id,
                            "content_hash": edited.content_hash,
                            "timeout": 30,
                        },
                    )
                )

                async with asyncio.timeout(10):
                    while not started.is_file():
                        if execute_task.done():
                            await execute_task
                            self.fail("Cell execution completed before writing the start marker")
                        await asyncio.sleep(0.05)

                status = await asyncio.wait_for(
                    client.call_tool("kernel_status", {"path": str(self.path)}), timeout=5,
                )
                self.assertEqual(status.structured_content, {"alive": True, "busy": True})
                interrupted = await asyncio.wait_for(
                    client.call_tool("interrupt_kernel", {"path": str(self.path)}),
                    timeout=5,
                )
                self.assertEqual(interrupted.structured_content, {"interrupted": True})
                result = await asyncio.wait_for(execute_task, timeout=10)

            assert result.structured_content is not None

            outputs = result.structured_content["outputs"]

            self.assertTrue(
                any(
                    output.get("ename") == "KeyboardInterrupt"
                    for output in outputs
                ),
                f"Expected KeyboardInterrupt, got {outputs!r}",
            )

            self.assertFalse(
                result.structured_content["fresh_kernel"],
            )

            # Read the updated cell to obtain its current content hash.
            cell = await call_cell(
                client, "read_cell", self.path, index=0,
            )

            # Verify that the original kernel and its state survived.
            edited = await call_tool_as(
                client, "edit_cell", self.path, EditedCell,
                cell_id=cell.cell_id,
                source="print(sentinel)",
                content_hash=cell.content_hash,
            )

            result = await client.call_tool(
                "execute_cell",
                {
                    "path": str(self.path),
                    "cell_id": edited.cell_id,
                    "content_hash": edited.content_hash,
                },
            )

            assert result.structured_content is not None

            self.assertFalse(
                result.structured_content["fresh_kernel"],
                "Kernel was restarted after interruption",
            )

            outputs = result.structured_content["outputs"]

            self.assertTrue(
                any(
                    output.get("output_type") == "stream"
                    and "12345" in output.get("text", "")
                    for output in outputs
                ),
                f"Kernel state was not preserved: {outputs!r}",
            )
