"""Resolve and validate kernel choices for notebooks."""

import re
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import chain
from os import close, getenv
from pathlib import Path
from subprocess import DEVNULL
from sys import executable

from anyio import fail_after, run_process
from jupyter_client.kernelspec import KernelSpec as JupyterKernelSpec
from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel
from jupyter_client.manager import AsyncKernelManager
from jupyter_client.provisioning.factory import KernelProvisionerFactory
from jupyter_client.provisioning.local_provisioner import LocalProvisioner
from nbformat import NotebookNode
from traitlets import TraitError

from .kernel_stderr import KernelStderr

_PYTHON_SETTING = "JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE"
_MAX_VENV_PARENT_DIRECTORIES = 8
_PYTHON_CHECK_TIMEOUT_SECONDS = 10
_PYTHON_LAUNCHER = re.compile(r"(?:pythonw?|pypy)(?:[0-9]+(?:\.[0-9]+)?)?(?:\.exe)?", re.IGNORECASE)
_IPYKERNEL_MISSING = 3
# Like ipykernel_launcher, keep the notebook directory off the default import path during startup.
_PYTHON_CHECK = f"""\
import sys
if sys.path and sys.path[0] == "":
    sys.path.pop(0)
try:
    import ipykernel_launcher
    from ipykernel import kernelapp
except ModuleNotFoundError as error:
    if error.name in ("ipykernel", "ipykernel_launcher"):
        sys.exit({_IPYKERNEL_MISSING})
    raise
"""


@dataclass(frozen=True)
class KernelSpecInput:
    name: str
    argv: list[str] | None = None
    display_name: str | None = None
    language: str | None = None
    interrupt_mode: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    kernel_protocol_version: str = ""
    resource_dir: str = ""


@dataclass(frozen=True)
class KernelInfo:
    name: str
    display_name: str
    language: str


class KernelLookupError(ValueError):
    def __init__(self, message: str, *, exclude_python: Path | None = None) -> None:
        super().__init__(message)
        self.exclude_python = exclude_python


class _KernelSpecManager(KernelSpecManager):
    def __init__(self, spec: JupyterKernelSpec) -> None:
        super().__init__()
        self._spec = spec

    def get_kernel_spec(self, kernel_name: str) -> JupyterKernelSpec:
        return self._spec


def _python_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("python_executable must be an absolute path to a Python executable on the server")
    if not path.is_file():
        raise KernelLookupError(f'Python executable not found on the server: "{path}"')
    # A virtual environment's executable can be a symlink to its base Python.
    return path


def with_notebook_venv_hint(path: Path, message: str, *, exclude_python: Path | None = None) -> str:
    if exclude_python is not None:
        with suppress(OSError, RuntimeError):
            exclude_python = exclude_python.parent.resolve() / exclude_python.name
    for directory in path.parents[:_MAX_VENV_PARENT_DIRECTORIES + 1]:
        for name in (".venv", "venv"):
            environment = directory / name
            with suppress(OSError):
                for python in chain(environment.glob("*/python"), environment.glob("*/python.exe")):
                    if not python.is_file():
                        continue
                    candidate = python
                    if exclude_python is not None:
                        with suppress(OSError, RuntimeError):
                            candidate = python.parent.resolve() / python.name
                    if candidate != exclude_python:
                        return f'{message}\nTry calling set_kernel_spec with python_executable set to "{python}".'
        with suppress(OSError):
            if (directory / ".git").exists():
                break
    return message


async def _check_python_kernel(
    python: Path | str, cwd: Path, *, options: list[str] | None = None, env: dict[str, str] | None = None,
) -> None:
    stderr = KernelStderr()
    writer = await stderr.open()
    try:
        with fail_after(_PYTHON_CHECK_TIMEOUT_SECONDS):
            result = await run_process(
                [str(python), *(options or ()), "-c", _PYTHON_CHECK],
                cwd=cwd, env=env, stdin=DEVNULL, stdout=DEVNULL, stderr=writer, check=False,
            )
    except TimeoutError as error:
        raise ValueError(
            f'Checking ipykernel in "{python}" timed out after {_PYTHON_CHECK_TIMEOUT_SECONDS} seconds.'
        ) from error
    except OSError as error:
        raise ValueError(f'Could not run Python executable "{python}": {error.strerror or error}') from error
    finally:
        close(writer)
        await stderr.close()

    if result.returncode == _IPYKERNEL_MISSING:
        raise KernelLookupError(
            f'Python at "{python}" could not load ipykernel. '
            "Run that interpreter with `-m pip install ipykernel` or choose another kernel.",
            exclude_python=cwd / python,
        )
    if result.returncode:
        message = f'Python kernel validation failed for "{python}" (exit code {result.returncode})'
        if diagnostic := stderr.diagnostic():
            message += f":\n{diagnostic}"
        raise ValueError(message)


def _registered_manager(kernel_name: str) -> AsyncKernelManager:
    manager = AsyncKernelManager(kernel_name=kernel_name)
    try:
        spec = manager.kernel_spec
    except NoSuchKernel as error:
        raise KernelLookupError(f"Registered kernel not found: {kernel_name!r}") from error
    if spec is None or not spec.argv:
        raise KernelLookupError(f"Registered kernel has no launch command: {kernel_name!r}")
    return manager


async def _check_kernelspec(manager: AsyncKernelManager, cwd: Path) -> None:
    spec = manager.kernel_spec
    assert spec is not None
    factory = KernelProvisionerFactory.instance()
    provisioner = spec.metadata.get("kernel_provisioner", {})
    if not isinstance(provisioner, dict) or not isinstance(provisioner.get("config", {}), dict):
        raise ValueError("kernelspec.metadata.kernel_provisioner must be an object with an optional config object")
    provisioner_name = provisioner.get("provisioner_name", factory.default_provisioner_name)
    if not factory.is_provisioner_available(spec):
        raise ValueError(f"Kernel provisioner is unavailable: {provisioner_name!r}")
    if provisioner_name != "local-provisioner":
        return

    python, *args = manager.format_kernel_cmd()
    if not _PYTHON_LAUNCHER.fullmatch(Path(python).name) or "-m" not in args:
        return
    module_index = args.index("-m")
    options = args[:module_index]
    if args[module_index + 1:module_index + 2] != ["ipykernel_launcher"] or any(
        not option.startswith("-") or option in {"--", "-c"} for option in options
    ):
        return

    # Without a parent manager, the provisioner prepares the environment without a connection file.
    launch = await LocalProvisioner(kernel_spec=spec).pre_launch()
    await _check_python_kernel(python, cwd, options=options, env=launch["env"])


def _selected_manager(selection: Path | KernelSpecInput) -> AsyncKernelManager:
    if isinstance(selection, Path):
        spec = JupyterKernelSpec(
            name="python3",
            argv=[str(selection), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="Python",
            language="python",
        )
    elif selection.argv is None:
        return _registered_manager(selection.name)
    else:
        if not selection.argv or not selection.argv[0].strip():
            raise ValueError("kernelspec.argv must contain a launch command")
        # Jupyter supplies defaults for omitted fields and can mutate provisioner metadata.
        fields = {key: value for key, value in asdict(selection).items() if value is not None}
        try:
            spec = JupyterKernelSpec(**fields)
        except TraitError as error:
            raise ValueError(str(error)) from error
    return AsyncKernelManager(kernel_name=spec.name, kernel_spec_manager=_KernelSpecManager(spec))


def make_kernel_manager(path: Path, notebook: NotebookNode, selection: Path | KernelSpecInput | None) -> AsyncKernelManager:
    if selection is not None:
        return _selected_manager(selection)

    metadata: dict[str, object] = notebook["metadata"]
    kernelspec = metadata.get("kernelspec")
    name = kernelspec.get("name") if isinstance(kernelspec, dict) else None
    if isinstance(name, str) and name:
        manager = AsyncKernelManager(kernel_name=name)
        try:
            spec = manager.kernel_spec
        except NoSuchKernel:
            spec = None
        if spec is not None and spec.argv:
            launcher = Path(spec.argv[0])
            if launcher.is_absolute():
                server_python = Path(executable)
                same_directory = launcher.parent.resolve() == server_python.parent.resolve()
                if not same_directory or launcher.resolve() != server_python.resolve():
                    return manager
    raise ValueError(with_notebook_venv_hint(
        path,
        f"Use set_kernel_spec or set {_PYTHON_SETTING}, or select a registered notebook "
        "kernel with an absolute executable outside the MCP server environment.",
    ))


def configured_python() -> Path | None:
    configured = getenv(_PYTHON_SETTING)
    return _python_path(configured) if configured else None


def parse_kernel_selection(python_executable: str | None, kernelspec: KernelSpecInput | None) -> Path | KernelSpecInput:
    if (python_executable is None) == (kernelspec is None):
        raise ValueError("Provide exactly one of python_executable or kernelspec")
    if kernelspec is None:
        assert python_executable is not None
        return _python_path(python_executable)
    if not kernelspec.name or kernelspec.name != kernelspec.name.strip():
        raise ValueError("kernelspec.name must be a nonempty kernel name")
    if kernelspec.argv is None and kernelspec != KernelSpecInput(name=kernelspec.name):
        raise ValueError("Provide kernelspec.argv when supplying fields other than name")
    return deepcopy(kernelspec)


async def validate_kernel_selection(selection: Path | KernelSpecInput, cwd: Path) -> Path | KernelInfo:
    if isinstance(selection, Path):
        await _check_python_kernel(selection, cwd)
        return selection
    manager = _selected_manager(selection)
    await _check_kernelspec(manager, cwd)
    spec = manager.kernel_spec
    assert spec is not None
    return KernelInfo(selection.name, spec.display_name or selection.name, spec.language)
