# Jupyter Notebook MCP

## Install in an MCP client

Install the package from the checkout with any tool that supports
`pyproject.toml`. This example uses pipx with Python 3.11 or newer.

```sh
pipx install .
jupyter-notebook-mcp-install cursor
```

| Client | Argument |
| --- | --- |
| Claude Code | `claude-code` |
| Claude Desktop | `claude-desktop` |
| Codex | `codex` |
| Cursor | `cursor` |
| Gemini CLI | `gemini-cli` |

You can also install with `python -m pip install .` and run
`python -m jupyter_notebook_mcp.install <client>` with that same Python.
The installer registers `jupyter-notebook-mcp` over stdio using the installed
Python environment. For Codex, Claude Code, or Gemini CLI, keep the client CLI
on `PATH` while registering. For Cursor or Claude Desktop, use `--config PATH`
to override the default user configuration file.

For manual configuration, run `jupyter-notebook-mcp-install mcp-json` and
merge the output into your client's settings. For Goose, use the printed
`command` and `args` when adding a custom stdio extension.
[Goose extension documentation](https://goose-docs.ai/docs/getting-started/using-extensions/)

## Usage

Run the FastMCP server over stdio with `uv run jupyter-notebook-mcp` from this directory.
You can also run `uv run python -m jupyter_notebook_mcp`.
For an MCP client launched elsewhere, use `uv --directory <project-path> run jupyter-notebook-mcp`.
Cell tools take an existing `.ipynb` path on the server.

| Tool | Behavior |
| --- | --- |
| `create_notebook` | Create an empty `.ipynb` in an existing directory and return its absolute path. The filename must be unused. |
| `notebook_overview` | Return the total cell count and the first top-level heading from each Markdown cell in notebook order. Each heading includes its zero-based cell index, level, and title. The description contains the full source of cell 0 when it is Markdown. |
| `read_cell` | Read a cell by `index` or `cell_id`. Set `include_outputs: true` to preview stored outputs. |
| `read_cells` | Read cells in request order by `indices` or `cell_ids`. Set `include_outputs: true` to preview stored outputs. |
| `read_cell_output` | Read one saved output by its original `output_index`. Select a textual representation explicitly with `mime_type`. Pass `next_offset` as `offset` to continue. |
| `read_cell_image` | Retrieve a single saved output as native MCP image content. Provide a cell selector, the original `output_index`, and the exact `mime_type` from its descriptor. |
| `search_cells` | Find matches by line. Search is literal and case-insensitive by default. Set `regex: true` for Python regular expressions or `case_sensitive: true` to match case. Returns cell indices and IDs, matching lines, and their locations. Optionally restrict the search with `indices` or `cell_ids`. Set `search_outputs: true` to include saved textual outputs. Defaults to 20 matches and caps `limit` at 100. Searches hold the lock for the notebook being searched. The worker times out after five seconds. |
| `add_cell` | Insert a code, Markdown, or raw cell before `index` or `cell_id`. Omit both to append. |
| `edit_cell` | Replace the source of a cell selected by `index` or `cell_id`. Requires `content_hash`. Returns a `diff`. |
| `clear_output` | Clear one code cell's saved outputs and execution count by `index` or `cell_id`. Requires its current `content_hash`. |
| `clear_outputs` | Clear saved outputs and execution counts from multiple code cells in one save. Each item in `targets` needs an `index` or `cell_id` and a matching `content_hash`. |
| `move_cell` | Move a cell selected by `index` or `cell_id` to its final zero-based `new_index`, from 0 through the cell count minus 1. Requires `content_hash`. Returns old and new indices. |
| `remove_cell` | Delete a cell selected by `index` or `cell_id`. Requires `content_hash` and returns the cell's former index and ID. |
| `remove_cells` | Delete a batch in one save. Each item in `targets` needs an `index` or `cell_id` and a matching `content_hash`. A failed check cancels the batch. |
| `set_kernel_spec` | Select a kernel for a notebook path using either `python_executable` or `kernel_name`. The kernel starts on demand during execution. |
| `execute_cell` | Execute a code cell by `index` or `cell_id`. Requires `content_hash` and accepts `timeout` in seconds. Returns an output preview and execution status. |
| `execute_cells` | Execute each selected cell once, in first-occurrence order, on one kernel. Each item in `targets` needs an `index` or `cell_id` and a matching `content_hash`. One `timeout` applies to each cell. Saves the notebook once when execution ends and returns a result for each processed cell. Stops when the kernel reports a cell error unless `continue_on_error` is true. |
| `kernel_status` | Check whether the notebook's managed kernel is alive and whether the server is executing cells on it. |
| `stop_kernel` | Wait for ongoing execution to finish, then stop the kernel and discard its state. Use `interrupt_kernel` to interrupt running code. |
| `interrupt_kernel` | Interrupt the running cell and wait up to five seconds for it to report `KeyboardInterrupt` and reach idle. |

Tools that return cell outputs preview up to 1,000 characters of compact output JSON
per cell. The final successful output gets about three quarters of the budget
and earlier outputs share the rest. Unused space is redistributed. A final
error gets first claim on the whole budget. `outputs_truncated` indicates budget
clipping or omission. `outputs_filtered` indicates deliberate filtering, such as
replacing image payloads with descriptors or omitting alternate MIME representations.
`output_count` gives the total number of saved outputs, even when previews are disabled.
When it is zero, there are no outputs to retrieve.
`output_indices` maps each returned preview entry to its original zero-based index.
Use `read_cell` with `include_outputs: true` and a larger
`max_output_chars` to inspect more saved text. Use `read_cell_output` to page
through a single output. Its default budget is also 1,000 characters of compact
output JSON. Offsets count text characters before JSON escaping. Error pages
include the error name, message, and traceback in order. A null `next_offset`
marks the end of the available text.
Pass the returned `output_hash` with `next_offset` to detect changes between
pages. If the hash is stale, restart at offset zero.

To retrieve an alternate representation found by `search_cells`, call
`read_cell_output` with the match's `output_index` and the exact `mime_type`.
Search line numbers are relative to the matched representation.
`text_mime_types` lists the available choices if you need to look them up.
Explicit retrieval supports `text/*` and JSON representations, including `+json`
types such as `application/vnd.plotly.v1+json`. JSON is formatted as text. Use
the same `mime_type` when continuing a page.

Read and execution previews include streams, plain text, errors, and image
descriptors under each output's `images` field. A descriptor contains the
`mime_type`. Pair the preview entry with its original index in `output_indices`,
then call `read_cell_image` when you need the image itself. Use of
`include_outputs` and larger preview budgets still returns descriptors. Read
results omit Markdown attachment payloads.

To continue a `search_cells` search, pass the returned `next_offset` as `offset`
with the same query and filters. A null `next_offset` means there are no more
matches. Continuations reuse a cached match and resume scanning after it. If the
notebook changed or the continuation is missing from the cache, the request
returns an error. Start a new search with `offset: 0`.

Indices are zero-based. Read results include the cell data, index, ID, type,
22-character `content_hash`, and MCP resource URI. Use the returned URI to
read the cell with `resources/read`.

Add, edit, and clear results return the cell index, ID, and source hash.
Edit results also return the source `diff`. Execution results return the
cell index, ID, and top-level `outputs` preview, along with
`output_count`, `output_indices`, `outputs_truncated`, `outputs_filtered`,
`fresh_kernel`, `skipped`, and `failed`.

Pass the `content_hash` for the cell source you intend to edit, remove, execute, or clear outputs from. Any MCP
client can use it while it matches the current source on disk. The hash stays
the same when outputs, execution counts, or metadata change. If the source
changes, read it again before editing, removing, or executing it. The server checks and saves under the
per-notebook lock within the server process. Before replacing the file, the server also
checks the file's modification time against the time recorded at load. If the timestamp
changed or the file was removed, read the latest notebook before retrying. A save that
preserves the timestamp or occurs between the check and replacement can still be missed.

Execution starts a kernel on demand and reuses it for the same notebook.
NBClient waits up to 60 seconds for each execution reply by default and uses a
separate five-second timeout for IOPub output. Either timeout ends the batch
and interrupts that notebook's kernel. The server gives the interrupted cell
five seconds to reach idle. If recovery times out, the server stops that kernel
and reports the loss of in-memory state as `kernel_reset: true`. A later
execution can start a fresh kernel. Both execution tools return an MCP error
with `isError: true` on timeout. Read `structuredContent` for
`error: "execution_timeout"`, the cell index and ID, `fresh_kernel`,
`kernel_reset`, and the bounded output preview. The text message reports the
duration, kernel recovery status, and any notebook save failure.
The notebook saves the collected outputs, including outputs from earlier cells.
`fresh_kernel` is true when a call starts a kernel. For `execute_cells`, that flag
appears on the first result only. `skipped` is true for blank code cells and code cells
tagged `skip-execution`. Their output preview comes from the saved notebook.

Clients that request MCP progress receive one update after each processed cell
in `execute_cells`. Updates report the cell's index and whether it completed,
failed, or was skipped. The total is the number of distinct cells, so a batch
that ends early may report fewer updates.

Call `set_kernel_spec` once per notebook path to select the kernel for future
executions. Pass either `python_executable`, an absolute path to a Python
interpreter on the MCP server, or `kernel_name`, the name of a registered
Jupyter kernelspec. The selection lives in the MCP server process and survives
kernel stops. Use `stop_kernel` before changing the selection for a live kernel.

An interpreter supplied via `python_executable` or
`JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE` must be able to import
`ipykernel_launcher`, which the `ipykernel` package provides. The server
starts the kernel by running that interpreter with `-m ipykernel_launcher`.
`set_kernel_spec` checks imports before recording an explicit `python_executable`
or a named local kernelspec that launches Python with `-m ipykernel_launcher`.
If the interpreter cannot load ipykernel, the tool returns a short
error with an installation hint. The server's debug logs include the last
4,096 bytes of the interpreter's stderr.

Without an explicit selection, execution uses
`JUPYTER_NOTEBOOK_MCP_PYTHON_EXECUTABLE` when set. Otherwise it uses the
notebook's registered kernelspec if it has an absolute executable outside the
MCP server environment.

The kernel starts in the notebook's directory. Kernels stop
after 30 minutes of inactivity by default. Set
`JUPYTER_NOTEBOOK_MCP_KERNEL_IDLE_TIMEOUT_SECONDS` in the server environment to
change the timeout. Failed idle shutdowns are retried with a delay that grows
from one second to at most one minute. `stop_kernel` discards the kernel's
in-memory state.

`kernel_status` only checks existing kernels. `busy` tracks this server's cell
execution and is null if the kernel is absent, dead, starting, or stopping.
Startup failures and unexpected kernel exits during execution include the final
4,096 bytes of kernel stderr in the tool error when available.

Run the linter with `uv run --locked ruff check`.
Run the tests on four parallel workers with `uv run pytest -n 4`.
Run serially with `uv run pytest`.
On Windows, each run gets a separate temporary directory under `.pytest-tmp/`.
Use `--basetemp` to choose a different location.
