import json
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from jupyter_notebook_mcp.install import SERVER_NAME


class InstallerUpdateTests(TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def update(self, client: str, config: Path, *flags: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "jupyter_notebook_mcp.install", client, "--update", "--config", str(config), *flags],
            capture_output=True, text=True, check=False,
        )

    def test_updates_existing_codex_arguments_and_preserves_other_settings(self) -> None:
        path = self.directory / "config.toml"
        contents = (
            '# Keep this comment\nmodel = "example"\n\n'
            f'[mcp_servers.{SERVER_NAME}]\ncommand = "/custom/python"\n'
            'args = ["-P", "-m", "jupyter_notebook_mcp", "--require-notebook-key", "--allow-direct-execute", "--allow-media-tools"]\n'
            'tool_timeout_sec = 90\n\n'
            f'[mcp_servers.{SERVER_NAME}.env]\nCUSTOM = "keep"\n\n'
            '[mcp_servers.other]\ncommand = "other"\n'
        )
        path.write_text(contents, encoding="utf-8")

        result = self.update("codex", path, "--enable-cell-locking", "--no-allow-direct-execute")

        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = path.read_text(encoding="utf-8")
        self.assertIn("# Keep this comment", rendered)
        expected = tomllib.loads(contents)
        expected["mcp_servers"][SERVER_NAME]["args"] = [
            "-P", "-m", "jupyter_notebook_mcp", "--allow-media-tools", "--enable-cell-locking",
        ]
        self.assertEqual(tomllib.loads(rendered), expected)
        repeated = self.update("codex", path, "--enable-cell-locking")
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(path.read_text(encoding="utf-8"), rendered)

        disabled = self.update("codex", path, "--no-enable-cell-locking")
        self.assertEqual(disabled.returncode, 0, disabled.stderr)
        expected["mcp_servers"][SERVER_NAME]["args"].remove("--enable-cell-locking")
        self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8")), expected)

    def test_updates_json_client_arguments_without_replacing_registration(self) -> None:
        for client in ("cursor", "claude-desktop", "claude-code", "gemini-cli"):
            with self.subTest(client=client):
                path = self.directory / f"{client}.json"
                server = {"command": "/custom/python", "args": ["-m", "jupyter_notebook_mcp"], "env": {"CUSTOM": "keep"}}
                config = {"mcpServers": {SERVER_NAME: server, "other": {"command": "other"}}, "custom": True}
                path.write_text(json.dumps(config), encoding="utf-8")

                result = self.update(client, path, "--allow-media-tools")

                self.assertEqual(result.returncode, 0, result.stderr)
                server["args"].append("--allow-media-tools")
                self.assertEqual(json.loads(path.read_bytes()), config)

    def test_update_requires_existing_stdio_registration(self) -> None:
        path = self.directory / "settings.json"
        for servers in ({}, {SERVER_NAME: {"url": "https://example.test/mcp"}}):
            with self.subTest(servers=servers):
                contents = json.dumps({"mcpServers": servers})
                path.write_text(contents, encoding="utf-8")

                result = self.update("cursor", path, "--enable-cell-locking")

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(SERVER_NAME, result.stderr)
                self.assertEqual(path.read_text(encoding="utf-8"), contents)
