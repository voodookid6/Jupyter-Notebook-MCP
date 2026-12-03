import asyncio
import json
from base64 import b64decode
from collections import deque
from os import environ, name
from pathlib import Path
from sys import executable
from sysconfig import get_path
from unittest.mock import AsyncMock, patch
from venv import EnvBuilder

from fastmcp import Client
from jupyter_client.asynchronous.client import AsyncKernelClient
from jupyter_client.manager import AsyncKernelManager
from mcp.types import AudioContent, TextContent
from nbclient import NotebookClient
from nbformat import NotebookNode

from jupyter_notebook_mcp.notebook_data.file_store import CellVersion
from jupyter_notebook_mcp.notebook_data.output_formatting import (
    DEFAULT_MAX_OUTPUT_CHARS,
)
from jupyter_notebook_mcp.server import mcp
from jupyter_notebook_mcp.tools.execution_tools import (
    ExecutedCell,
    ExecutedCode,
    execute_code,
)
from jupyter_notebook_mcp.tools.file_tools import EditedCell
from tests._support import (
    NotebookTestCase,
    call_cell,
    call_tool_as,
    media_client,
    output_previews,
    write_notebook,
)


def _plain_text(output: dict[str, object]) -> str:
    data = output["data"]
    assert isinstance(data, dict)
    text = data["text/plain"]
    assert isinstance(text, str)
    return text


class NotebookExecutionTests(NotebookTestCase):
    async def test_execute_code_runs_multiline_source_in_the_notebook_kernel(self) -> None:
        write_notebook(self.path, source="print(value * 2)")
        original = self.path.read_bytes()
        tool = mcp.add_tool(execute_code)
        self.addCleanup(mcp.local_provider.remove_tool, tool.name)
        async with Client(mcp) as client:
            path_args = {"path": str(self.path)}
            result = await client.call_tool("execute_code", {**path_args, "code": "value = 21\nprint(value)"})
            assert result.structured_content is not None
            self.assertIs(result.structured_content["fresh_kernel"], True)
            self.assertIs(result.structured_content["failed"], False)
            self.assertEqual(result.structured_content["outputs"][0]["text"], "21\n")

            blank = await client.call_tool("execute_code", {**path_args, "code": " \n\t"})
            assert blank.structured_content is not None
            self.assertIs(blank.structured_content["failed"], False)
            self.assertNotIn("skipped", blank.structured_content)

            result = await client.call_tool("execute_code", {**path_args, "code": (
                "from IPython.display import display\n"
                "handle = display('before', display_id=True)\n"
                "handle.update('after')\n"
                "raise ValueError('example')"
            )})
            assert result.structured_content is not None
            self.assertIs(result.structured_content["failed"], True)
            display, error = result.structured_content["outputs"]
            self.assertEqual(display["data"]["text/plain"], "'after'")
            self.assertEqual(error["ename"], "ValueError")
            self.assertEqual(self.path.read_bytes(), original)

            cell = await call_cell(client, "read_cell", self.path, index=0)
            result = await client.call_tool("execute_cell", {**path_args, "index": 0, "content_hash": cell.content_hash})
            assert result.structured_content is not None
            self.assertIs(result.structured_content["fresh_kernel"], False)
            self.assertEqual(result.structured_content["outputs"][0]["text"], "42\n")

    async def test_execution_uses_the_client_python(self) -> None:
        environment = self.directory / "client environment"
        await asyncio.to_thread(EnvBuilder(with_pip=False).create, environment)
        python = environment / ("Scripts/python.exe" if name == "nt" else "bin/python")
        source = "import os, sys\nprint(sys.executable + '\\n' + sys.prefix)\nprint(os.getenv('TEST_KERNEL_SPEC', ''))"
        write_notebook(self.path, source=source)
        other = self.directory / "other.ipynb"
        write_notebook(other, source=source)
        jupyter_data = self.directory / "jupyter"

        # Make the test's ipykernel available without installing packages into the client venv.
        with patch.dict(environ, {"PYTHONPATH": get_path("purelib"), "JUPYTER_PATH": str(jupyter_data)}):
            environ.pop("JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE", None)
            async with Client(mcp) as client:
                cell = await call_cell(client, "read_cell", self.path, index=0)
                path_arg = {"path": str(self.path)}
                args = {**path_arg, "index": 0, "content_hash": cell.content_hash}
                original = self.path.read_bytes()
                selected = await client.call_tool("set_kernel_spec", {**path_arg, "python_executable": str(python)})
                self.assertEqual(selected.structured_content, {"python_executable": str(python), "kernelspec": None})
                status = await client.call_tool("kernel_status", path_arg)
                self.assertEqual(status.structured_content, {"alive": False, "busy": None})
                self.assertEqual(self.path.read_bytes(), original)
                other_args = {**args, "path": str(other)}
                unconfigured = await client.call_tool("execute_cell", other_args, raise_on_error=False)
                self.assertTrue(unconfigured.is_error)

                first = await client.call_tool("execute_cell", args)
                assert first.structured_content is not None
                lines = first.structured_content["outputs"][0]["text"].splitlines()
                self.assertEqual([Path(line) for line in lines[:2]], [python, environment])
                self.assertIs(first.structured_content["fresh_kernel"], True)

                changed = await client.call_tool(
                    "set_kernel_spec", {**path_arg, "python_executable": executable}, raise_on_error=False,
                )
                self.assertTrue(changed.is_error)
                reused = await client.call_tool("execute_cell", args)
                assert reused.structured_content is not None
                self.assertIs(reused.structured_content["fresh_kernel"], False)

                await client.call_tool("stop_kernel", path_arg)
                restarted = await client.call_tool("execute_cells", {**path_arg, "targets": [{
                    "index": 0, "content_hash": cell.content_hash,
                }]})
                assert restarted.structured_content is not None
                [result] = restarted.structured_content["result"]
                self.assertIs(result["fresh_kernel"], True)
                self.assertEqual(result["outputs"], first.structured_content["outputs"])
                await client.call_tool("stop_kernel", path_arg)

                meta = {"display_name": "Client Python", "language": "python"}
                spec = jupyter_data / "kernels" / "client-python"
                spec.mkdir(parents=True)
                (spec / "kernel.json").write_text(json.dumps({
                    **meta, "argv": [str(python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "env": {"TEST_KERNEL_SPEC": "registered", "PYTHONPATH": get_path("purelib")},
                }), encoding="utf-8")
                notebook = json.loads(other.read_text(encoding="utf-8"))
                notebook["metadata"]["kernelspec"] = {**meta, "name": "client-python"}
                other.write_text(json.dumps(notebook), encoding="utf-8")
                fallback = await client.call_tool("execute_cell", other_args)
                assert fallback.structured_content is not None
                with patch.dict(environ, {"JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE": executable, "PYTHONPATH": ""}):
                    selected = await client.call_tool(
                        "set_kernel_spec", {**path_arg, "kernelspec": {"name": "client-python"}},
                    )
                    self.assertEqual(selected.structured_content, {
                        "python_executable": None,
                        "kernelspec": {
                            "name": "client-python",
                            "display_name": "Client Python",
                            "language": "python",
                        },
                    })
                    status = await client.call_tool("kernel_status", path_arg)
                    self.assertEqual(status.structured_content, {"alive": False, "busy": None})
                    configured = await client.call_tool("execute_cell", args)
                assert configured.structured_content is not None
                lines = configured.structured_content["outputs"][0]["text"].splitlines()
                self.assertEqual([Path(line) for line in lines[:2]], [python, environment])
                self.assertEqual(lines[2:], ["registered"])
                self.assertEqual(configured.structured_content["outputs"], fallback.structured_content["outputs"])

    async def test_execution_uses_unregistered_kernelspec_argv(self) -> None:
        environment = self.directory / "unregistered environment"
        await asyncio.to_thread(EnvBuilder(with_pip=False).create, environment)
        python = environment / ("Scripts/python.exe" if name == "nt" else "bin/python")
        write_notebook(self.path, source="import os, sys\nprint(sys.executable)\nprint(os.getenv('TEST_KERNEL_SPEC', ''))")
        jupyter_data = self.directory / "jupyter without unregistered kernel"

        with patch.dict(environ, {"JUPYTER_PATH": str(jupyter_data), "PYTHONPATH": ""}):
            async with Client(mcp) as client:
                path_arg = {"path": str(self.path)}
                cell = await call_cell(client, "read_cell", self.path, index=0)
                selected = await client.call_tool("set_kernel_spec", {
                    **path_arg,
                    "kernelspec": {
                        "name": "unregistered-python",
                        "argv": [str(python), "-Xfrozen_modules=off", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                        "display_name": "Unregistered Python",
                        "language": "python",
                        "env": {"TEST_KERNEL_SPEC": "unregistered", "PYTHONPATH": get_path("purelib")},
                    },
                })
                self.assertEqual(selected.structured_content, {
                    "python_executable": None,
                    "kernelspec": {
                        "name": "unregistered-python",
                        "display_name": "Unregistered Python",
                        "language": "python",
                    },
                })

                result = await client.call_tool("execute_cell", {
                    **path_arg, "index": 0, "content_hash": cell.content_hash,
                })
                assert result.structured_content is not None
                lines = result.structured_content["outputs"][0]["text"].splitlines()
                self.assertEqual(Path(lines[0]), python)
                self.assertEqual(lines[1], "unregistered")

    async def test_inline_kernelspec_runs_json_cells_and_survives_restart(self) -> None:
        write_notebook(self.path, source='{"valid": true, "items": [1, null]}')
        original = self.path.read_bytes()
        path_args = {"path": str(self.path)}
        kernelspec = {
            "name": "test-json",
            "argv": [executable, "{resource_dir}/custom_jupyter_kernel.py", "-m", "json", "-f", "{connection_file}"],
            "resource_dir": str(Path(__file__).resolve().parent),
            "display_name": "JSON Test Kernel",
            "language": "json",
            "env": {"TEST_JSON_KERNEL_PREFIX": "formatted: "},
            "metadata": {"kernel_provisioner": {"provisioner_name": "local-provisioner"}},
        }
        async with Client(mcp) as client:
            selected = await client.call_tool("set_kernel_spec", {**path_args, "kernelspec": kernelspec})
            self.assertEqual(selected.structured_content, {
                "python_executable": None,
                "kernelspec": {"name": "test-json", "display_name": "JSON Test Kernel", "language": "json"},
            })
            status = await client.call_tool("kernel_status", path_args)
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})
            self.assertEqual(self.path.read_bytes(), original)

            cell = await call_cell(client, "read_cell", self.path, index=0)
            args = {**path_args, "index": 0, "content_hash": cell.content_hash}
            first = await client.call_tool("execute_cell", args)
            assert first.structured_content is not None
            self.assertIs(first.structured_content["failed"], False)
            self.assertIs(first.structured_content["fresh_kernel"], True)
            self.assertEqual(first.structured_content["outputs"][0]["text"], 'formatted: {"items": [1, null], "valid": true}\n')

            same = await client.call_tool("set_kernel_spec", {**path_args, "kernelspec": kernelspec})
            self.assertEqual(same.structured_content, selected.structured_content)
            edited = {**kernelspec, "env": {"TEST_JSON_KERNEL_PREFIX": "changed: "}}
            rejected = await client.call_tool(
                "set_kernel_spec", {**path_args, "kernelspec": edited}, raise_on_error=False,
            )
            self.assertTrue(rejected.is_error)
            [error] = rejected.content
            assert isinstance(error, TextContent)
            self.assertIn("Use stop_kernel", error.text)

            await client.call_tool("stop_kernel", path_args)
            restarted = await client.call_tool("execute_cell", args)
            assert restarted.structured_content is not None
            self.assertIs(restarted.structured_content["fresh_kernel"], True)
            self.assertEqual(restarted.structured_content["outputs"], first.structured_content["outputs"])

    async def test_kernel_selection_rejects_invalid_selectors(self) -> None:
        async with Client(mcp) as client:
            path_arg = {"path": str(self.path)}
            for args, message in (
                ({}, "Provide exactly one"),
                ({"python_executable": executable, "kernelspec": {"name": "python3"}}, "Provide exactly one"),
                ({"python_executable": "relative-python"}, "absolute path"),
                ({"kernelspec": {"name": "missing-mcp-test-kernel"}}, "Registered kernel not found"),
                ({"kernelspec": {"name": "python3", "argv": []}}, "argv must contain a launch command"),
                ({"kernelspec": {"name": "python3", "argv": [" "]}}, "argv must contain a launch command"),
                ({"kernelspec": {"name": "python3", "language": "json"}}, "Provide kernelspec.argv"),
                ({"kernelspec": {
                    "name": "inline", "argv": ["unused-command"],
                    "metadata": {"kernel_provisioner": {"provisioner_name": "missing-mcp-test-provisioner"}},
                }}, "Kernel provisioner is unavailable"),
            ):
                with self.subTest(args=args):
                    result = await client.call_tool("set_kernel_spec", {**path_arg, **args}, raise_on_error=False)
                    self.assertTrue(result.is_error)
                    [error] = result.content
                    assert isinstance(error, TextContent)
                    self.assertIn(message, error.text)

    async def test_bad_inline_launchers_report_their_own_errors(self) -> None:
        path_args = {"path": str(self.path)}
        async with Client(mcp) as client:
            bad_option = "--mcp-test-invalid-python-option"
            rejected = await client.call_tool("set_kernel_spec", {
                **path_args,
                "kernelspec": {
                    "name": "bad-python-options",
                    "argv": [executable, bad_option, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                },
            }, raise_on_error=False)
            self.assertTrue(rejected.is_error)
            [error] = rejected.content
            assert isinstance(error, TextContent)
            self.assertIn("Python kernel validation failed", error.text)
            self.assertIn(bad_option, error.text)
            self.assertNotIn("pip install ipykernel", error.text)

            module = "mcp_test_missing_custom_kernel"
            await client.call_tool("set_kernel_spec", {
                **path_args,
                "kernelspec": {
                    "name": "bad-custom-launcher",
                    "argv": [executable, "-m", module, "-f", "{connection_file}"],
                },
            })
            cell = await call_cell(client, "read_cell", self.path, index=0)
            failed = await client.call_tool("execute_cell", {
                **path_args, "index": 0, "content_hash": cell.content_hash,
            }, raise_on_error=False)
            self.assertTrue(failed.is_error)
            [error] = failed.content
            assert isinstance(error, TextContent)
            self.assertIn(f"No module named {module}", error.text)
            self.assertNotIn("pip install ipykernel", error.text)
            status = await client.call_tool("kernel_status", path_args)
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})

    async def test_kernel_errors_suggest_a_notebook_virtual_environment(self) -> None:
        environ.pop("JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE", None)
        notebook_directory = self.path.resolve().parent
        preferred = notebook_directory / ".venv" / "Scripts" / "python.exe"
        fallback = notebook_directory / "venv" / "executables" / "python"
        preferred.parent.mkdir(parents=True)
        fallback.parent.mkdir(parents=True)
        preferred.with_name("pythonw.exe").touch()
        fallback.touch()

        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            path_arg = {"path": str(self.path)}
            result = await client.call_tool("execute_cell", {
                **path_arg, "index": 0, "content_hash": cell.content_hash,
            }, raise_on_error=False)
            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn(f'python_executable set to "{fallback}"', error.text)

            preferred.touch()
            for selector, message, suggest_venv in (
                ({"kernelspec": {"name": "missing-test-kernel"}}, "Registered kernel not found", True),
                ({"python_executable": str(preferred.with_name("missing.exe"))}, "Python executable not found", True),
                ({"kernelspec": {"name": "test", "argv": []}}, "argv must contain a launch command", False),
                ({"python_executable": str(preferred)}, "Could not run Python executable", False),
            ):
                with self.subTest(selector=selector):
                    result = await client.call_tool("set_kernel_spec", {**path_arg, **selector}, raise_on_error=False)
                    self.assertTrue(result.is_error)
                    [error] = result.content
                    assert isinstance(error, TextContent)
                    self.assertIn(message, error.text)
                    self.assertEqual("Try calling set_kernel_spec" in error.text, suggest_venv)
                    if suggest_venv:
                        self.assertIn(f'python_executable set to "{preferred}"', error.text)

    async def test_kernel_selection_rejects_python_without_ipykernel(self) -> None:
        environment = self.directory / ".venv"
        await asyncio.to_thread(EnvBuilder(with_pip=False).create, environment)
        python = environment / ("Scripts/python.exe" if name == "nt" else "bin/python")
        jupyter_data = self.directory / "jupyter"
        spec = jupyter_data / "kernels" / "python3"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "display_name": "Python 3", "language": "python",
            "argv": [str(python), "-Xfrozen_modules=off", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        }), encoding="utf-8")
        original = self.path.read_bytes()
        with patch.dict(environ, {"JUPYTER_PATH": str(jupyter_data)}):
            environ.pop("PYTHONPATH", None)
            async with Client(mcp) as client:
                path_arg = {"path": str(self.path)}
                await client.call_tool("set_kernel_spec", {**path_arg, "python_executable": executable})
                for selector in (
                    {"python_executable": str(python)},
                    {"kernelspec": {"name": "python3"}},
                    {"kernelspec": {
                        "name": "unregistered-empty-python",
                        "argv": [str(python), "-Xfrozen_modules=off", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    }},
                ):
                    with self.subTest(selector=selector):
                        rejected = await client.call_tool(
                            "set_kernel_spec", {**path_arg, **selector}, raise_on_error=False,
                        )
                        self.assertTrue(rejected.is_error)
                        [error] = rejected.content
                        assert isinstance(error, TextContent)
                        self.assertEqual(
                            error.text,
                            f'Python at "{python}" could not load ipykernel. '
                            "Run that interpreter with `-m pip install ipykernel` or choose another kernel.",
                        )
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(
                    (await client.call_tool("kernel_status", path_arg)).structured_content,
                    {"alive": False, "busy": None},
                )

                cell = await call_cell(client, "read_cell", self.path, index=0)
                environ.pop("JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE", None)
                executed = await client.call_tool("execute_cell", {
                    **path_arg, "index": 0, "content_hash": cell.content_hash,
                })
                assert executed.structured_content is not None
                self.assertEqual(executed.structured_content["outputs"][0]["text"], "1\n")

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
            "from IPython.display import Audio, display\n"
            f"display({{'text/html': 'y' * {output_length}}}, raw=True)\n"
            "audio = Audio([0, 1], rate=8000)\n"
            f"display({{'text/plain': 'plot', 'image/svg+xml': {svg!r}, "
            "'text/html': audio._repr_html_()}, raw=True)\n"
            f"print('x' * {output_length})"
        )
        write_notebook(self.path, source=source)
        async with media_client() as client:
            path = {"path": str(self.path)}
            await client.call_tool("set_kernel_spec", {**path, "python_executable": executable})
            cell = await call_cell(client, "read_cell", self.path, index=0)
            second = await call_tool_as(client, "add_cell", self.path, CellVersion, source=source)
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
                self.assertEqual(descriptor["audio"], [{"mime_type": "audio/wav"}])
                self.assertTrue(preview["text"])
                saved = await call_cell(
                    client, "read_cell", self.path, index=result["index"],
                    include_outputs=True, max_output_chars=5 * DEFAULT_MAX_OUTPUT_CHARS,
                )
                self.assertFalse(saved.outputs_truncated)
                self.assertTrue(saved.outputs_filtered)
                self.assertEqual(saved.output_count, 3)
                self.assertEqual(saved.output_indices, [1, 2])
                display, stream = output_previews(saved)
                self.assertEqual(display, descriptor)
                self.assertEqual(stream["text"], "x" * output_length + "\n")
                stored = json.loads(self.path.read_bytes())["cells"][result["index"]]["outputs"]
                self.assertEqual("".join(stored[0]["data"]["text/html"]), "y" * output_length)
                self.assertEqual("".join(stored[1]["data"]["image/svg+xml"]), svg)
                audio = await client.call_tool("read_cell_audio", {
                    **path, "index": result["index"], "output_index": 1, "mime_type": "audio/wav",
                })
                [clip] = audio.content
                assert isinstance(clip, AudioContent)
                self.assertEqual(clip.mime_type, "audio/wav")
                self.assertIn(f"data:audio/wav;base64,{clip.data}", "".join(stored[1]["data"]["text/html"]))
                wav = b64decode(clip.data)
                self.assertEqual(wav[:4], b"RIFF")
                self.assertEqual(wav[8:12], b"WAVE")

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
            previews = [_plain_text(output) for output in outputs]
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
            self.assertEqual([_plain_text(output) for output in output_previews(saved)], full_texts)

    async def test_execution_timeout_applies_to_each_cell(self) -> None:
        output_length = 2 * DEFAULT_MAX_OUTPUT_CHARS
        source_only = "source-only-" + "z" * (64 * DEFAULT_MAX_OUTPUT_CHARS)
        # ipykernel can flush between print()'s separate writes for the text and newline.
        write_notebook(
            self.path,
            source=(
                f"# {source_only}\n"
                "from sys import stdout\n"
                "from time import sleep\n"
                f"stdout.write('partial ' + 'x' * {output_length} + '\\n')\n"
                "stdout.flush()\n"
                "try:\n"
                "    while True:\n"
                "        pass\n"
                "except KeyboardInterrupt:\n"
                "    sleep(0.2)\n"
                "    interrupts = globals().get('interrupts', 0) + 1\n"
                "    stdout.write('interrupt cleanup complete\\n')\n"
                "    stdout.flush()"
            ),
        )
        full_output = "partial " + "x" * output_length + "\n"
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            slow = await call_cell(client, "read_cell", self.path, index=0)
            quick = await call_tool_as(
                client, "add_cell", self.path, CellVersion, source="stdout.write(f'{interrupts}\\n')\nstdout.flush()",
            )
            slow_target = {"index": 0, "content_hash": slow.content_hash}
            quick_target = {"cell_id": quick.cell_id, "content_hash": quick.content_hash}

            for tool, args in (
                ("execute_cell", slow_target),
                ("execute_cells", {"targets": [quick_target, slow_target]}),
                ("execute_cell", slow_target),
            ):
                with self.subTest(tool=tool):
                    timed_out = await client.call_tool(tool, {**path_arg, **args, "timeout": 1}, raise_on_error=False)
                    self.assertTrue(timed_out.is_error)
                    error = timed_out.content[0]
                    assert isinstance(error, TextContent)
                    self.assertIn("Cell execution timed out after 1 s.", error.text)
                    self.assertNotIn("source-only-", error.text)
                    self.assertNotIn("while True", error.text)
                    preview = timed_out.structured_content
                    assert preview is not None
                    self.assertEqual(preview["error"], "execution_timeout")
                    self.assertLessEqual(len(json.dumps(preview["outputs"], separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS)
                    self.assertEqual((preview["index"], preview["cell_id"]), (0, slow.cell_id))
                    self.assertIs(preview["kernel_reset"], False)
                    self.assertEqual(preview["output_count"], 2)
                    self.assertEqual(preview["output_indices"], [0, 1])
                    self.assertTrue(preview["outputs_truncated"])
                    self.assertFalse(preview["outputs_filtered"])
                    self.assertLessEqual(
                        len(json.dumps(preview["outputs"], separators=(",", ":"))), DEFAULT_MAX_OUTPUT_CHARS,
                    )
                    output, cleanup = preview["outputs"]
                    self.assertTrue(output["text"].startswith("partial "))
                    self.assertTrue(full_output.startswith(output["text"]))
                    self.assertEqual(cleanup["text"], "interrupt cleanup complete\n")
                    timed_out_cell = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
                    saved_output = await client.call_tool("read_cell_output", {
                        **path_arg, "index": 0, "output_index": 0, "max_output_chars": 3 * DEFAULT_MAX_OUTPUT_CHARS,
                    })
                    assert saved_output.structured_content is not None
                    self.assertEqual(saved_output.structured_content["output"]["text"], full_output)
                    self.assertEqual(timed_out_cell.cell["outputs"], preview["outputs"])
                    if tool == "execute_cells":
                        self.assertIs(preview["fresh_kernel"], False)
                        saved = await call_cell(client, "read_cell", self.path, cell_id=quick.cell_id, include_outputs=True)
                        self.assertEqual(output_previews(saved)[0]["text"], "1\n")

            recovered = await client.call_tool("execute_cell", {**path_arg, **quick_target})
            assert recovered.structured_content is not None
            self.assertIs(recovered.structured_content["fresh_kernel"], False)
            self.assertEqual(recovered.structured_content["outputs"][0]["text"], "3\n")

    async def test_execute_code_timeout_keeps_an_idle_kernel_and_resets_a_busy_kernel(self) -> None:
        tool = mcp.add_tool(execute_code)
        self.addCleanup(mcp.local_provider.remove_tool, tool.name)
        original = self.path.read_bytes()
        path_arg = {"path": str(self.path)}
        source = (
            "sentinel = 42\n"
            "print('partial', end='', flush=True)\n"
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
        )
        async with Client(mcp) as client:
            for kernel_reset, handler in (
                (False, "    pass"),
                (True, "    print('interrupt caught', end='', flush=True)\n    while True:\n        pass"),
            ):
                with self.subTest(kernel_reset=kernel_reset):
                    result = await client.call_tool("execute_code", {
                        **path_arg, "code": source + handler, "timeout": 1,
                    }, timeout=15, raise_on_error=False)
                    self.assertTrue(result.is_error)
                    preview = result.structured_content
                    assert preview is not None
                    self.assertEqual(preview["error"], "execution_timeout")
                    self.assertIs(preview["kernel_reset"], kernel_reset)
                    texts = [output.get("text") for output in preview["outputs"]]
                    self.assertIn("partial", texts)
                    if kernel_reset:
                        self.assertIn("interrupt caught", texts)

                    status = await client.call_tool("kernel_status", path_arg)
                    self.assertEqual(status.structured_content, {
                        "alive": not kernel_reset, "busy": None if kernel_reset else False,
                    })
                    recovered = await call_tool_as(
                        client, "execute_code", self.path, ExecutedCode, code="print('sentinel' in globals(), end='')",
                    )
                    self.assertIs(recovered.fresh_kernel, kernel_reset)
                    self.assertFalse(recovered.failed)
                    self.assertEqual(recovered.outputs[0]["text"], str(not kernel_reset))
                    self.assertEqual(self.path.read_bytes(), original)

    async def test_timeout_reports_notebook_save_failure_with_the_partial_preview(self) -> None:
        write_notebook(self.path, source=(
            "print('partial output', flush=True)\n"
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
            "    pass"
        ))
        before = self.path.read_bytes()
        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            with patch("jupyter_notebook_mcp.notebook_data.file_store._save_notebook", side_effect=OSError("disk is full")):
                result = await client.call_tool("execute_cell", {
                    "path": str(self.path), "cell_id": cell.cell_id, "content_hash": cell.content_hash, "timeout": 1,
                }, raise_on_error=False)

            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Cell execution timed out after 1 s.", error.text)
            self.assertIn("Could not save notebook: disk is full", error.text)
            preview = result.structured_content
            assert preview is not None
            self.assertEqual(preview["cell_id"], cell.cell_id)
            self.assertIs(preview["kernel_reset"], False)
            self.assertEqual(preview["outputs"], [{"output_type": "stream", "name": "stdout", "text": "partial output\n"}])
            self.assertEqual(self.path.read_bytes(), before)

    async def test_only_the_kernel_that_stays_busy_after_an_interrupt_is_reset(self) -> None:
        caught = self.directory / "interrupt-caught"
        write_notebook(self.path, source=(
            "from pathlib import Path\n"
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
            f"    Path({str(caught)!r}).touch()\n"
            "    while True:\n"
            "        pass"
        ))
        other = self.directory / "other.ipynb"
        write_notebook(other, source="runs = globals().get('runs', 0) + 1\nprint(runs)")

        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            other_cell = await call_cell(client, "read_cell", other, index=0)
            other_args = {"path": str(other), "index": 0, "content_hash": other_cell.content_hash}
            await client.call_tool("execute_cell", other_args)
            with patch("jupyter_notebook_mcp.kernel_management.kernel_client._INTERRUPT_TIMEOUT_SECONDS", 3):
                async with asyncio.TaskGroup() as tasks:
                    timed_out = tasks.create_task(client.call_tool("execute_cell", {
                        "path": str(self.path), "index": 0, "content_hash": cell.content_hash, "timeout": 1,
                    }, raise_on_error=False))
                    async with asyncio.timeout(15):
                        while not caught.is_file():
                            self.assertFalse(timed_out.done(), "Execution ended before the cell caught KeyboardInterrupt")
                            await asyncio.sleep(0.05)
                    overlapping = await asyncio.wait_for(client.call_tool("execute_cell", other_args), timeout=5)
                    self.assertFalse(timed_out.done(), "The second notebook should run during recovery")
                    assert overlapping.structured_content is not None
                    self.assertEqual(overlapping.structured_content["outputs"][0]["text"], "2\n")
                result = timed_out.result()

            self.assertTrue(result.is_error)
            preview = result.structured_content
            assert preview is not None
            self.assertIs(preview["kernel_reset"], True)
            unaffected = await client.call_tool("execute_cell", other_args)
            assert unaffected.structured_content is not None
            self.assertIs(unaffected.structured_content["fresh_kernel"], False)
            self.assertEqual(unaffected.structured_content["outputs"][0]["text"], "3\n")

    async def test_uncaught_keyboard_interrupt_is_saved_without_resetting_the_kernel(self) -> None:
        write_notebook(self.path, source="sentinel = 42\nwhile True:\n    pass")
        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            timed_out = await client.call_tool("execute_cell", {
                **path_arg, "index": 0, "content_hash": cell.content_hash, "timeout": 1,
            }, raise_on_error=False)
            self.assertTrue(timed_out.is_error)
            preview = timed_out.structured_content
            assert preview is not None
            self.assertIs(preview["kernel_reset"], False)
            self.assertEqual(preview["outputs"][0]["ename"], "KeyboardInterrupt")
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(output_previews(saved)[0]["ename"], "KeyboardInterrupt")

            reader = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(sentinel)")
            recovered = await client.call_tool("execute_cell", {
                **path_arg, "cell_id": reader.cell_id, "content_hash": reader.content_hash,
            })
            assert recovered.structured_content is not None
            self.assertIs(recovered.structured_content["fresh_kernel"], False)
            self.assertEqual(recovered.structured_content["outputs"][0]["text"], "42\n")

    async def test_iopub_recovery_accepts_late_output_and_idle_only_for_the_timed_out_request(self) -> None:
        write_notebook(self.path, source="sentinel = True\nprint('before the timeout', flush=True)")
        path_arg = {"path": str(self.path)}
        pending: deque[dict[str, object]] = deque()
        process_message = NotebookClient.process_message

        def defer_idle(
            client: NotebookClient, message: dict[str, object], cell: NotebookNode, cell_index: int,
        ) -> NotebookNode | None:
            content = message["content"]
            assert isinstance(content, dict)
            if (
                not message.get("recovered")
                and message["msg_type"] == "status"
                and content["execution_state"] == "idle"
            ):
                parent_header, header = message["parent_header"], message["header"]
                assert isinstance(parent_header, dict) and isinstance(header, dict)
                unrelated = {**parent_header, "msg_id": "unrelated-request"}
                late_output = {
                    **message,
                    "msg_type": "stream",
                    "header": {**header, "msg_type": "stream"},
                    "content": {"name": "stdout", "text": "after the timeout\n"},
                }
                pending.extend((
                    {**message, "parent_header": unrelated},
                    {**late_output, "parent_header": unrelated, "content": {"name": "stdout", "text": "unrelated\n"}},
                    late_output,
                    {**message, "recovered": True},
                ))
                return None
            return process_message(client, message, cell, cell_index)

        async def deliver_pending(_client: AsyncKernelClient, *, timeout: float) -> dict[str, object]:
            return pending.popleft()

        async with Client(mcp) as client:
            cell = await call_cell(client, "read_cell", self.path, index=0)
            with (
                patch.object(NotebookClient, "process_message", new=defer_idle),
                patch.object(AsyncKernelClient, "get_iopub_msg", new=deliver_pending),
                patch.object(AsyncKernelManager, "interrupt_kernel", new_callable=AsyncMock) as interrupt,
                patch("jupyter_notebook_mcp.kernel_management.kernel_client._INTERRUPT_TIMEOUT_SECONDS", 1),
            ):
                result = await client.call_tool("execute_cell", {
                    **path_arg, "index": 0, "content_hash": cell.content_hash,
                }, raise_on_error=False)

            interrupt.assert_awaited_once()
            self.assertFalse(pending)
            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Timeout waiting for IOPub output", error.text)
            preview = result.structured_content
            assert preview is not None
            self.assertIs(preview["kernel_reset"], False)
            self.assertEqual([output["text"] for output in preview["outputs"]], ["before the timeout\n", "after the timeout\n"])
            saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(saved.cell["outputs"], preview["outputs"])

            reader = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print(sentinel)")
            recovered = await client.call_tool("execute_cell", {
                **path_arg, "cell_id": reader.cell_id, "content_hash": reader.content_hash,
            })
            assert recovered.structured_content is not None
            self.assertIs(recovered.structured_content["fresh_kernel"], False)
            self.assertEqual(recovered.structured_content["outputs"][0]["text"], "True\n")

    async def test_failed_interrupt_stops_kernel_and_saves_output_without_starting_a_replacement(self) -> None:
        write_notebook(self.path, source=(
            "sentinel = True\n"
            "print('before the timeout', flush=True)\n"
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
            "    print('interrupt caught', flush=True)\n"
            "    while True:\n"
            "        pass"
        ))
        path_arg = {"path": str(self.path)}
        with patch("jupyter_notebook_mcp.kernel_management.kernel_client._INTERRUPT_TIMEOUT_SECONDS", 1):
            async with Client(mcp) as client:
                slow = await call_cell(client, "read_cell", self.path, index=0)
                reader = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('sentinel' in globals())")
                reader_args = {**path_arg, "cell_id": reader.cell_id, "content_hash": reader.content_hash}
                await client.call_tool("execute_cell", reader_args)

                with patch.object(
                    NotebookClient, "async_start_new_kernel", side_effect=AssertionError("unexpected kernel startup"),
                ) as start_kernel:
                    result = await client.call_tool("execute_cell", {
                        **path_arg, "index": 0, "content_hash": slow.content_hash, "timeout": 1,
                    }, raise_on_error=False)

                start_kernel.assert_not_called()
                self.assertTrue(result.is_error)
                [error] = result.content
                assert isinstance(error, TextContent)
                self.assertIn("in-memory state was lost", error.text)
                preview = result.structured_content
                assert preview is not None
                self.assertIs(preview["kernel_reset"], True)
                saved = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
                self.assertEqual(preview["outputs"], [
                    {"output_type": "stream", "name": "stdout", "text": "before the timeout\n"},
                    {"output_type": "stream", "name": "stdout", "text": "interrupt caught\n"},
                ])
                self.assertEqual(saved.cell["outputs"], preview["outputs"])
                status = await client.call_tool("kernel_status", path_arg)
                self.assertEqual(status.structured_content, {"alive": False, "busy": None})

                recovered = await client.call_tool("execute_cell", reader_args)
                assert recovered.structured_content is not None
                self.assertIs(recovered.structured_content["fresh_kernel"], True)
                self.assertEqual(recovered.structured_content["outputs"][0]["text"], "False\n")

    async def test_iopub_timeout_after_execute_reply_stops_batch_and_preserves_partial_output(self) -> None:
        write_notebook(self.path, source="sentinel = True\nprint('partial', flush=True)")
        self.enterContext(patch.dict(environ))
        environ.pop("JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE")
        process_message = NotebookClient.process_message

        def drop_idle(
            client: NotebookClient, message: dict[str, object], cell: NotebookNode, cell_index: int,
        ) -> NotebookNode | None:
            content = message["content"]
            assert isinstance(content, dict)
            if cell_index == 0 and message["msg_type"] == "status" and content["execution_state"] == "idle":
                return None
            return process_message(client, message, cell, cell_index)

        async with Client(mcp) as client:
            first = await call_cell(client, "read_cell", self.path, index=0)
            first_target = {"cell_id": first.cell_id, "content_hash": first.content_hash}
            await client.call_tool("set_kernel_spec", {
                "path": str(self.path), "python_executable": executable,
            })
            await client.call_tool("execute_cell", {"path": str(self.path), **first_target})
            later = await call_tool_as(client, "add_cell", self.path, CellVersion, source="print('sentinel' in globals())")
            later_target = {"cell_id": later.cell_id, "content_hash": later.content_hash}
            args = {
                "path": str(self.path),
                "targets": [first_target, later_target],
                "continue_on_error": True,
            }
            with (
                patch.object(NotebookClient, "process_message", new=drop_idle),
                patch("jupyter_notebook_mcp.kernel_management.kernel_client._INTERRUPT_TIMEOUT_SECONDS", 1),
            ):
                result = await client.call_tool("execute_cells", args, raise_on_error=False)

            self.assertTrue(result.is_error)
            [error] = result.content
            assert isinstance(error, TextContent)
            self.assertIn("Timeout waiting for IOPub output after 5 s.", error.text)
            self.assertNotIn("sentinel = True", error.text)
            self.assertIn("The kernel was stopped", error.text)
            preview = result.structured_content
            assert preview is not None
            self.assertEqual((preview["index"], preview["cell_id"]), (0, first.cell_id))
            self.assertIs(preview["kernel_reset"], True)
            self.assertFalse(preview["outputs_truncated"])
            partial = await call_cell(client, "read_cell", self.path, index=0, include_outputs=True)
            self.assertEqual(preview["outputs"], [{"output_type": "stream", "name": "stdout", "text": "partial\n"}])
            self.assertEqual(partial.cell["outputs"], preview["outputs"])
            untouched = await call_cell(client, "read_cell", self.path, cell_id=later.cell_id, include_outputs=True)
            self.assertEqual(untouched.cell["outputs"], [])
            self.assertIsNone(untouched.cell["execution_count"])
            status = await client.call_tool("kernel_status", {"path": str(self.path)})
            self.assertEqual(status.structured_content, {"alive": False, "busy": None})
            recovered = await client.call_tool("execute_cell", {
                "path": str(self.path), **later_target,
            })
            assert recovered.structured_content is not None
            self.assertIs(recovered.structured_content["fresh_kernel"], True)
            self.assertEqual(recovered.structured_content["outputs"][0]["text"], "False\n")

    async def _wait_for_kernel_exit(self, client: Client) -> None:
        async with asyncio.timeout(10):
            while True:
                status = await client.call_tool("kernel_status", {"path": str(self.path)})
                if status.structured_content == {"alive": False, "busy": None}:
                    return
                await asyncio.sleep(0.05)

    async def test_idle_kernel_expires(self) -> None:
        write_notebook(self.path, source="print('fresh' if 'used' not in globals() else 'reused'); used = True")
        settings = {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.25"}
        with patch.dict("os.environ", settings):
            async with Client(mcp) as client:
                cell = await call_cell(client, "read_cell", self.path, index=0)
                args = {"path": str(self.path), "index": 0, "content_hash": cell.content_hash}
                await client.call_tool("execute_cell", args)
                await self._wait_for_kernel_exit(client)
                restarted = await client.call_tool("execute_cell", args)
                assert restarted.structured_content is not None
                self.assertIs(restarted.structured_content["fresh_kernel"], True)
                self.assertEqual(restarted.structured_content["outputs"][0]["text"], "fresh\n")

    async def test_timeout_reports_fresh_kernel_after_previous_kernel_expires(self) -> None:
        write_notebook(self.path, source="sentinel = True")
        path_arg = {"path": str(self.path)}
        settings = {"JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS": "0.25"}
        with patch.dict(environ, settings):
            async with Client(mcp) as client:
                setup = await call_cell(client, "read_cell", self.path, index=0)
                slow = await call_tool_as(client, "add_cell", self.path, CellVersion, source=(
                    "print('sentinel' in globals(), flush=True)\n"
                    "try:\n"
                    "    while True:\n"
                    "        pass\n"
                    "except KeyboardInterrupt:\n"
                    "    pass"
                ))
                await client.call_tool("execute_cell", {**path_arg, "index": 0, "content_hash": setup.content_hash})
                await self._wait_for_kernel_exit(client)

                result = await client.call_tool("execute_cell", {
                    **path_arg, "cell_id": slow.cell_id, "content_hash": slow.content_hash, "timeout": 1,
                }, raise_on_error=False)
                self.assertTrue(result.is_error)
                preview = result.structured_content
                assert preview is not None
                self.assertIs(preview["fresh_kernel"], True)
                self.assertIs(preview["kernel_reset"], False)
                self.assertEqual(preview["outputs"], [{"output_type": "stream", "name": "stdout", "text": "False\n"}])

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
            failing = await call_tool_as(
                client, "add_cell", self.path, CellVersion,
                source="class CellTimeoutError(Exception):\n    pass\nraise CellTimeoutError('raised by user code')",
            )
            path_arg = {"path": str(self.path)}
            setup_target = {"cell_id": setup.cell_id, "content_hash": setup.content_hash}
            repeated_setup = {"index": setup.index, "content_hash": setup.content_hash}
            reader_target = {"index": 0, "content_hash": reader.content_hash}
            failing_target = {"index": failing.index, "content_hash": failing.content_hash}
            before = self.path.read_bytes()
            rejected = await client.call_tool(
                "execute_cells", {**path_arg, "targets": [setup_target, {**repeated_setup, "content_hash": "stale"}]},
                raise_on_error=False,
            )
            self.assertTrue(rejected.is_error)
            self.assertEqual(self.path.read_bytes(), before)
            stopped = await client.call_tool("stop_kernel", path_arg)
            self.assertEqual(stopped.structured_content, {"stopped": False})

            executed = await client.call_tool(
                "execute_cells",
                {
                    **path_arg, "targets": [setup_target, failing_target, repeated_setup, reader_target],
                    "continue_on_error": True,
                },
            )
            assert executed.structured_content is not None
            first, second, third = executed.structured_content["result"]
            self.assertEqual([first["index"], second["index"], third["index"]], [1, 2, 0])
            self.assertEqual([first["fresh_kernel"], second["fresh_kernel"], third["fresh_kernel"]], [True, False, False])
            self.assertEqual(second["outputs"][0]["ename"], "CellTimeoutError")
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
            self.assertEqual(output_previews(saved)[0]["text"], "first result\n")

    async def test_execute_cells_stops_after_the_first_cell_error_by_default(self) -> None:
        write_notebook(self.path, source="print('ran')", output="old output\n")
        execute_cell = NotebookClient.async_execute_cell
        updates: list[tuple[float, float | None, str | None]] = []
        first_reported = asyncio.Event()

        async def record_progress(progress: float, total: float | None, message: str | None) -> None:
            updates.append((progress, total, message))
            if progress == 1:
                first_reported.set()

        async def append_late_output(client: NotebookClient, cell: NotebookNode, index: int) -> NotebookNode:
            if index == 1:
                await asyncio.wait_for(first_reported.wait(), timeout=5)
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
                }, progress_handler=record_progress)
            assert executed.structured_content is not None
            succeeded, failed = executed.structured_content["result"]
            self.assertEqual(updates, [(1, 3, "Cell at index 0: completed"), (2, 3, "Cell at index 1: failed")])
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

    async def test_interrupt_kernel_returns_false_when_cell_keeps_running(self) -> None:
        await self._assert_interrupt_kernel_returns_false_when_execution_continues(direct=False)

    async def test_interrupt_kernel_returns_false_when_direct_execution_keeps_running(self) -> None:
        await self._assert_interrupt_kernel_returns_false_when_execution_continues(direct=True)

    async def _assert_interrupt_kernel_returns_false_when_execution_continues(self, *, direct: bool) -> None:
        started = self.directory / "interrupt-handler-ready"
        finished = self.directory / "interrupt-handler-finish"
        source = (
            "from pathlib import Path\n"
            "from time import sleep\n"
            "try:\n"
            f"    Path({str(started)!r}).touch()\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
            f"    while not Path({str(finished)!r}).exists():\n"
            "        sleep(0.01)\n"
            "    print('caught interrupt', end='')"
        )
        if direct:
            tool = mcp.add_tool(execute_code)
            self.addCleanup(mcp.local_provider.remove_tool, tool.name)
        else:
            write_notebook(self.path, source=source)

        path_arg = {"path": str(self.path)}
        async with Client(mcp) as client:
            if direct:
                tool_name = "execute_code"
                arguments = {**path_arg, "code": source, "timeout": 15}
            else:
                cell = await call_cell(client, "read_cell", self.path, index=0)
                tool_name = "execute_cell"
                arguments = {**path_arg, "cell_id": cell.cell_id, "content_hash": cell.content_hash, "timeout": 15}
            async with asyncio.TaskGroup() as tasks:
                execution = tasks.create_task(client.call_tool(tool_name, arguments))
                async with asyncio.timeout(10):
                    while not started.is_file():
                        self.assertFalse(execution.done())
                        await asyncio.sleep(0.05)

                try:
                    interrupted = await client.call_tool("interrupt_kernel", path_arg)
                    self.assertFalse(execution.done())
                finally:
                    finished.touch()
                self.assertEqual(interrupted.structured_content, {"interrupted": False})
                result = await execution
                assert result.structured_content is not None
                self.assertFalse(result.structured_content["failed"])
                self.assertEqual(result.structured_content["outputs"][0]["text"], "caught interrupt")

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

            with patch.object(AsyncKernelManager, "interrupt_kernel", new_callable=AsyncMock) as interrupt:
                idle = await client.call_tool("interrupt_kernel", {"path": str(self.path)})
                self.assertEqual(idle.structured_content, {"interrupted": False})
                interrupt.assert_not_awaited()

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

    async def test_interrupt_kernel_interrupts_direct_execution(self) -> None:
        await self._assert_interrupt_reports_direct_execution_outcome(convert_error=False)

    async def test_interrupt_kernel_explains_an_unconfirmed_interrupt(self) -> None:
        await self._assert_interrupt_reports_direct_execution_outcome(convert_error=True)

    async def _assert_interrupt_reports_direct_execution_outcome(self, *, convert_error: bool) -> None:
        tool = mcp.add_tool(execute_code)
        self.addCleanup(mcp.local_provider.remove_tool, tool.name)
        original = self.path.read_bytes()
        path_arg = {"path": str(self.path)}
        started = self.directory / "interrupt-code-started"
        on_interrupt = "raise RuntimeError('cancelled') from None" if convert_error else "raise"
        source = (
            "from pathlib import Path\n"
            "sentinel = 12345\n"
            "try:\n"
            f"    Path({str(started)!r}).touch()\n"
            "    while True:\n"
            "        pass\n"
            "except KeyboardInterrupt:\n"
            f"    {on_interrupt}"
        )
        async with Client(mcp) as client:
            async with asyncio.TaskGroup() as tasks:
                execution = tasks.create_task(call_tool_as(
                    client, "execute_code", self.path, ExecutedCode, code=source, timeout=30,
                ))
                async with asyncio.timeout(10):
                    while not started.is_file():
                        if execution.done():
                            await execution
                            self.fail("Direct execution completed before writing the start marker")
                        await asyncio.sleep(0.05)

                status = await client.call_tool("kernel_status", path_arg, timeout=5)
                self.assertEqual(status.structured_content, {"alive": True, "busy": True})
                interruption = await client.call_tool("interrupt_kernel", path_arg, timeout=10)
                assert interruption.structured_content is not None
                if convert_error:
                    self.assertIs(interruption.structured_content["interrupted"], False)
                    self.assertIn("kernel went idle", interruption.structured_content["hint"])
                    self.assertIn("is unknown", interruption.structured_content["hint"])
                else:
                    self.assertEqual(interruption.structured_content, {"interrupted": True})
                interrupted = await asyncio.wait_for(execution, timeout=10)

            self.assertTrue(interrupted.failed)
            expected_error = "RuntimeError" if convert_error else "KeyboardInterrupt"
            self.assertIn(expected_error, [output.get("ename") for output in interrupted.outputs])

            followup = await call_tool_as(client, "execute_code", self.path, ExecutedCode, code="print(sentinel, end='')")
            self.assertFalse(followup.fresh_kernel)
            self.assertFalse(followup.failed)
            self.assertEqual(followup.outputs[0]["text"], "12345")
            self.assertEqual(self.path.read_bytes(), original)
