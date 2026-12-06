"""Register or update the installed Jupyter Notebook MCP server in an MCP client."""

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import MutableMapping
from os import getenv
from pathlib import Path
from tempfile import NamedTemporaryFile

import tomlkit

SERVER_NAME = "jupyter-notebook-mcp"
CLI_CLIENTS = {"codex": "codex", "claude-code": "claude", "gemini-cli": "gemini"}
FILE_CLIENTS = ("claude-desktop", "cursor")
SERVER_FLAGS = {
    "--allow-direct-execute": "Allow code to run in the notebook's kernel without adding a cell.",
    "--allow-media-tools": "Expose the server's native image and audio tools.",
    "--enable-cell-locking": "Enable cell locking for hashless execution and require notebook keys.",
}


def _write_config(path: Path, previous: bytes | None, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_bytes(contents.encode("utf-8"))
        current = path.read_bytes() if path.exists() else None
        if current != previous:
            raise ValueError(f"Config changed while it was being updated. Retry with {path}.")
        if current is not None:
            shutil.copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def update_json_config(path: Path, command: str, arguments: list[str]) -> None:
    path = path.expanduser().resolve()
    previous = path.read_bytes() if path.exists() else None
    contents = previous.decode("utf-8-sig") if previous is not None else ""
    config = json.loads(contents) if contents.strip() else {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    servers = config.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"Expected 'mcpServers' to be a JSON object in {path}")
    server = servers.setdefault(SERVER_NAME, {})
    if not isinstance(server, dict) or "url" in server:
        raise ValueError(f"'{SERVER_NAME}' in {path} must be a stdio server")
    server.update(command=command, args=arguments)

    _write_config(path, previous, json.dumps(config, indent=2) + "\n")
    print(f"Registered {SERVER_NAME} in {path}")


def update_server_arguments(path: Path, changes: dict[str, bool], *, is_toml: bool) -> None:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"No client configuration found at {path}. Register {SERVER_NAME} first or pass --config.")
    previous = path.read_bytes()
    contents = previous.decode("utf-8-sig")
    config = tomlkit.parse(contents) if is_toml else json.loads(contents)
    servers_key = "mcp_servers" if is_toml else "mcpServers"
    servers = config.get(servers_key) if isinstance(config, MutableMapping) else None
    server = servers.get(SERVER_NAME) if isinstance(servers, MutableMapping) else None
    if not isinstance(server, MutableMapping):
        raise ValueError(f"No registration for {SERVER_NAME} in {path}. Register it first or pass --config.")
    if not isinstance(server.get("command"), str) or not server["command"]:
        raise ValueError(f"'{SERVER_NAME}' in {path} must be a stdio server with a command.")
    arguments = server.get("args", [])
    if not isinstance(arguments, list) or any(not isinstance(argument, str) for argument in arguments):
        raise ValueError(f"Expected '{SERVER_NAME}' args to be a list of strings in {path}.")
    if "--enable-cell-locking" in changes:
        changes = {**changes, "--require-notebook-key": False}
    updated = [argument for argument in arguments if changes.get(argument) is not False]
    updated.extend(flag for flag, enabled in changes.items() if enabled and flag not in updated)
    if updated == arguments:
        print(f"Arguments for {SERVER_NAME} already match in {path}")
        return
    server["args"] = updated
    rendered = tomlkit.dumps(config) if is_toml else json.dumps(config, indent=2) + "\n"
    _write_config(path, previous, rendered)
    print(f"Updated arguments for {SERVER_NAME} in {path}")


def _config_path(client: str) -> Path:
    if client == "codex":
        return (Path(getenv("CODEX_HOME") or Path.home() / ".codex")) / "config.toml"
    if client == "claude-code":
        return Path(getenv("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"
    if client == "gemini-cli":
        return Path(getenv("GEMINI_CLI_HOME") or Path.home()) / ".gemini" / "settings.json"
    if client == "cursor":
        return Path.home() / ".cursor" / "mcp.json"

    from fastmcp.cli.install.claude_desktop import get_claude_config_path

    config_dir = get_claude_config_path()
    if config_dir is None:
        raise ValueError("Claude Desktop config directory was not found. Open Claude Desktop or use --config.")
    return config_dir / "claude_desktop_config.json"


def register_with_cli(client: str, command: str, arguments: list[str]) -> None:
    from fastmcp.cli.install.shared import run_cli_command

    executable = shutil.which(CLI_CLIENTS[client])
    if executable is None:
        raise ValueError(f"'{CLI_CLIENTS[client]}' is required on PATH")
    registration = [executable, "mcp", "add"]
    if client != "codex":
        registration.extend(["--scope", "user"])
    registration.append(SERVER_NAME)
    if client == "gemini-cli":
        registration.extend([command, "--", *arguments])
    else:
        registration.extend(["--", command, *arguments])

    result = run_cli_command(registration)
    print(result.stdout.strip() or f"Registered {SERVER_NAME} with {client}")
    if result.stderr:
        print(result.stderr.strip(), file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=(*CLI_CLIENTS, *FILE_CLIENTS, "mcp-json"))
    parser.add_argument("--config", type=Path, help="Override the client configuration path.")
    parser.add_argument(
        "--update", action="store_true", help="Update the specified flags in an existing client registration.",
    )
    for flag, help_text in SERVER_FLAGS.items():
        parser.add_argument(flag, action=argparse.BooleanOptionalAction, help=help_text)
    parser.add_argument(
        "--require-notebook-key", dest="enable_cell_locking", action=argparse.BooleanOptionalAction, help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    changes = {}
    for flag in SERVER_FLAGS:
        value = getattr(args, flag[2:].replace("-", "_"))
        if value is not None:
            changes[flag] = value
    if args.update:
        if args.client == "mcp-json":
            parser.error("--update requires an existing registration for a named MCP client")
        if not changes:
            parser.error("--update requires at least one flag to enable or disable")
    elif args.config and args.client not in FILE_CLIENTS:
        parser.error("--config is available for Cursor, Claude Desktop, or with --update")

    command = sys.executable
    arguments = ["-P", "-m", "jupyter_notebook_mcp", *(flag for flag, enabled in changes.items() if enabled)]
    try:
        if args.update:
            update_server_arguments(args.config or _config_path(args.client), changes, is_toml=args.client == "codex")
        elif args.client in CLI_CLIENTS:
            register_with_cli(args.client, command, arguments)
        elif args.client == "mcp-json":
            print(json.dumps({"mcpServers": {SERVER_NAME: {"command": command, "args": arguments}}}, indent=2))
        else:
            update_json_config(args.config or _config_path(args.client), command, arguments)
    except subprocess.CalledProcessError as error:
        print((error.stderr or error.stdout or str(error)).strip(), file=sys.stderr)
        return error.returncode
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
