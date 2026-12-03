"""Register the installed Jupyter Notebook MCP server with an MCP client."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

SERVER_NAME = "jupyter-notebook-mcp"
CLI_CLIENTS = {"codex": "codex", "claude-code": "claude", "gemini-cli": "gemini"}
FILE_CLIENTS = ("claude-desktop", "cursor")


def update_json_config(path: Path, command: str, arguments: list[str]) -> None:
    path = path.expanduser().resolve()
    contents = path.read_text(encoding="utf-8-sig") if path.exists() else ""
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

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if path.exists():
            shutil.copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Registered {SERVER_NAME} in {path}")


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
    parser.add_argument("--config", type=Path, help="Override the Cursor or Claude Desktop JSON config path")
    parser.add_argument(
        "--allow-direct-execute", action="store_true",
        help="Let the registered server run code in a notebook's kernel without adding a cell.",
    )
    parser.add_argument(
        "--allow-media-tools", action="store_true",
        help="Expose the registered server's native image and audio tools.",
    )
    args = parser.parse_args()
    if args.config and args.client not in FILE_CLIENTS:
        parser.error("--config is only available for Cursor and Claude Desktop")

    command = sys.executable
    arguments = ["-P", "-m", "jupyter_notebook_mcp"]
    if args.allow_direct_execute:
        arguments.append("--allow-direct-execute")
    if args.allow_media_tools:
        arguments.append("--allow-media-tools")
    try:
        if args.client in CLI_CLIENTS:
            register_with_cli(args.client, command, arguments)
        elif args.client == "mcp-json":
            print(json.dumps({"mcpServers": {SERVER_NAME: {"command": command, "args": arguments}}}, indent=2))
        else:
            path = args.config
            if path is None and args.client == "cursor":
                path = Path.home() / ".cursor" / "mcp.json"
            if path is None:
                from fastmcp.cli.install.claude_desktop import get_claude_config_path

                config_dir = get_claude_config_path()
                if config_dir is None:
                    raise ValueError("Claude Desktop config directory was not found. Open Claude Desktop or use --config.")
                path = config_dir / "claude_desktop_config.json"
            update_json_config(path, command, arguments)
    except subprocess.CalledProcessError as error:
        print((error.stderr or error.stdout or str(error)).strip(), file=sys.stderr)
        return error.returncode
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
