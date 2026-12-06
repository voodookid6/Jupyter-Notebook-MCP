# Jupyter Notebook MCP

Give your coding agent a question and ask it to work in a Jupyter notebook. It can create a notebook, test ideas in cells, and save the code, notes, charts, and intermediate results together. You get a record of how it reached its conclusions that you can review, rerun, or pick up later.

Focused reads, short output previews, and concise recovery feedback help the agent keep working independently as the notebook grows.

## Install

You need Python 3.11 or newer and an MCP client. **Choose one installation method** below. Git is needed when installing from the repository URL or cloning it.

<details open>
<summary><strong>pipx</strong> · Recommended for most users</summary>

```sh
pipx install git+https://github.com/voodookid6/Jupyter-Notebook-MCP.git
```

With GitHub SSH access, you can use `pipx install git+ssh://git@github.com/voodookid6/Jupyter-Notebook-MCP.git`.

</details>

<details>
<summary><strong>pip</strong> · Install into your Python environment</summary>

Run this in the Python environment you want to use for the server.

```sh
python -m pip install git+https://github.com/voodookid6/Jupyter-Notebook-MCP.git
```

If you already have the source, run `python -m pip install .` from the project directory.

</details>

<details>
<summary><strong>uv</strong> · Install from a Git checkout</summary>

```sh
git clone https://github.com/voodookid6/Jupyter-Notebook-MCP.git
cd Jupyter-Notebook-MCP
uv tool install .
```

</details>

### Register your MCP client

Register the server with your client using one of these commands.

| Client | Command |
| --- | --- |
| Claude Code | `jupyter-notebook-mcp-install claude-code` |
| Claude Desktop | `jupyter-notebook-mcp-install claude-desktop` |
| Codex | `jupyter-notebook-mcp-install codex` |
| Cursor | `jupyter-notebook-mcp-install cursor` |
| Gemini CLI | `jupyter-notebook-mcp-install gemini-cli` |

For Claude Code, Codex, or Gemini CLI, the client's command must be on your `PATH`. If your shell can't find `jupyter-notebook-mcp-install`, run `pipx ensurepath` or `uv tool update-shell`, depending on how you installed it, then open a new terminal. With pip, you can use `python -m jupyter_notebook_mcp.install` in place of `jupyter-notebook-mcp-install` with the same Python you used to install it.

For another MCP client or manual setup, run `jupyter-notebook-mcp-install mcp-json` and use the printed `command` and `args` to add a stdio server. For Cursor or Claude Desktop, add `--config PATH` to the installer command if you use a custom config file. Reopen your client after registering.

### Change arguments on an existing registration

Use `--update` to change server flags while keeping the configured executable, environment, and other settings. For example, to enable cell locking and remove the direct-execution flag from an existing Codex registration, run:

```sh
jupyter-notebook-mcp-install codex --update --enable-cell-locking --no-allow-direct-execute
```

Only the flags you specify change. A `--no-…` option removes that launch argument. If you enabled the feature with a server environment variable, that setting still applies. With `--update`, you can use `--config PATH` for a registration outside the client's default user configuration. Restart your client to load the new arguments. To upgrade the package itself, use the package manager you installed it with.

### Limit notebook kernels

The default is 20 kernels per server. To change it, set `JUPYTER_NOTEBOOK_MCP_MAX_KERNELS` to a positive integer in the server's `env` and restart the MCP client. The limit includes kernels that are starting, idle, or shutting down.

At the limit, notebooks can still reuse their existing kernels. Starting another kernel returns an error. Use `stop_kernel` or wait for an idle kernel to shut down, then retry.

### Allow direct code execution

Direct execution lets the agent run code in the notebook's kernel without adding a cell. A less capable model may use it for essential steps it should save as cells, leaving the finished notebook incomplete and hard to rerun.

Direct execution is disabled by default. Add `--allow-direct-execute` to the installer command for your client. For example, to enable it in Codex, run

```sh
jupyter-notebook-mcp-install codex --allow-direct-execute
```

The same option works with `jupyter-notebook-mcp-install mcp-json` to generate a configuration for manual setup. For an existing manual configuration, add `--allow-direct-execute` to the server's `args` or set `JUPYTER_NOTEBOOK_MCP_ALLOW_DIRECT_EXECUTE` to `1` or `true` in its `env`. Restart the MCP client to apply the change.

### Enable image and audio retrieval

`read_cell_image` and `read_cell_audio` are disabled by default. For clients that support native MCP media, pass `--allow-media-tools` to the installer. In a manual configuration, add the flag to the server's `args` or set `JUPYTER_NOTEBOOK_MCP_ALLOW_MEDIA_TOOLS` to `1` or `true` in its `env`. Restart the MCP client to apply the change. Output previews still list media descriptors.

### Use notebook keys and cell locks for handoffs

Consider enabling this for work that spans several notebooks or passes between agents. If an agent mixes up a notebook path and a reference from a different notebook, the server rejects the operation before it changes or runs anything.

For less capable models, the requirement gives them a clear first step before they edit or run a notebook. The cost is another value to carry forward and another possible retry if they lose it. For more capable models that already inspect notebooks before working, the extra cost is mostly passing the reference on each call. The check can still catch a target mix-up after a context reset or handoff.

Lock code cells you have reviewed and want another agent to rerun, such as setup or validation cells. Start each one with a purpose comment such as `# validation`. The overview shows that comment so the next agent can tell what the cell is for before running it. Locking requires the current source hash. The server checks the saved source and position on later runs, so the next agent can run the cell without passing the hash again.

Leave this mode off for quick tasks on one known notebook when the extra lookup and argument add more friction than value. During active editing, leave cells unlocked so the agent can freely revise and rearrange the notebook. A locked cell blocks insertions, removals, and moves that would shift its position. With the mode off, saved locks are inactive. When you enable the mode again, saved locks protect their cells. If the source or position changed, the agent must unlock the cell, review it, and lock it again before hashless execution can resume.

Both features are off by default and enabled by the same setting. Pass `--enable-cell-locking` to the installer or add it to the server's `args`. You can also set `JUPYTER_NOTEBOOK_MCP_ENABLE_CELL_LOCKING` to `1` or `true` in the server's `env`. Restart the MCP client to apply the change.

## Try it on a notebook

Ask your agent to use a Jupyter notebook for the task.

> Use a Jupyter notebook to investigate why revenue in `sales.csv` fell last quarter. Keep your assumptions, analysis code, and charts in the notebook so I can rerun the analysis.

If you want it to use an existing notebook, save the file and give the agent its absolute path.

If the agent needs help choosing a kernel, give it the name of your registered Jupyter kernel or the absolute path to the Python interpreter you use for the notebook. That interpreter needs your analysis dependencies and `ipykernel`. To add `ipykernel`, run `python -m pip install ipykernel` with that interpreter.

The server starts its own kernel on the first execution and reuses it for that notebook while the kernel is running. Reload the saved notebook in your editor to see the agent's edits and outputs.

## Develop locally

From a checkout, you can use uv to install the locked dependencies and run the checks.

```sh
uv sync --locked
uv run --locked ruff check
uv run --locked pytest -n 4
```

With pip, activate a virtual environment in the checkout and use a version of pip that supports `--group`.

```sh
python -m pip install -e . --group dev
ruff check
python -m pytest -n 4
```

Drop `-n 4` to run tests serially. CI also runs Pyright and pytest on Windows and Ubuntu with Python 3.11 and 3.14. See the [CI workflow](.github/workflows/ci.yml) for the exact checks.

To try your checkout in a client, generate the configuration with `uv run --locked jupyter-notebook-mcp-install mcp-json` or run `python -m jupyter_notebook_mcp.install mcp-json` in your activated environment. Use the printed configuration and restart the client after making changes.

See [Design Decisions](DESIGN_DECISIONS.md) for the reasoning behind notebook saves, output previews, and kernel management.
