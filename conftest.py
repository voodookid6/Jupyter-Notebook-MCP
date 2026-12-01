import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    if sys.platform != "win32" or config.getoption("basetemp") is not None:
        return

    root = config.rootpath.resolve()
    temp_root = (root / ".pytest-tmp").resolve()
    if not temp_root.is_relative_to(root):
        raise pytest.UsageError(".pytest-tmp must be inside the repository")
    temp_root.mkdir(exist_ok=True)

    # Give each invocation a separate parent. Pytest assigns its workers subdirectories.
    run_dir = TemporaryDirectory(dir=temp_root, prefix="run-", ignore_cleanup_errors=True)
    config.add_cleanup(run_dir.cleanup)
    config.option.basetemp = str(Path(run_dir.name) / "pytest")
