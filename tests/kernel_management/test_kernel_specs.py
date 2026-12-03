import asyncio
import json
from os import environ, name
from pathlib import Path
from sys import executable
from sysconfig import get_path
from unittest.mock import patch
from venv import EnvBuilder

from fastmcp import Client
from mcp.types import TextContent

from jupyter_notebook_mcp.server import mcp
from tests._support import (
    NotebookTestCase,
    call_cell,
    write_notebook,
)


class KernelSpecTests(NotebookTestCase):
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

                other_environment = self.directory / "other-python"
                await asyncio.to_thread(EnvBuilder(with_pip=False).create, other_environment)
                rejected = await client.call_tool("set_kernel_spec", {
                    **path_arg, "python_executable": str(other_environment / python.relative_to(environment)),
                }, raise_on_error=False)
                self.assertTrue(rejected.is_error)
                [error] = rejected.content
                assert isinstance(error, TextContent)
                self.assertIn(f'python_executable set to "{python}"', error.text)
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
