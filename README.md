# Jupyter Notebook MCP

Run the FastMCP server over stdio with `uv run jupyter-notebook-mcp` from this directory.
You can also run `uv run python -m jupyter_notebook_mcp`.
For an MCP client launched elsewhere, use `uv --directory <project-path> run jupyter-notebook-mcp`.
Pass an existing `.ipynb` path to each tool.

| Tool | Behavior |
| --- | --- |
| `read_cell` | Read a cell by `index` or `cell_id`. Set `include_outputs: true` to include stored outputs. |
| `read_cells` | Read cells in request order by `indices` or `cell_ids`. Set `include_outputs: true` to include stored outputs. |
| `add_cell` | Insert a code, Markdown, or raw cell before `index` or `cell_id`. Omit both to append. |
| `edit_cell` | Replace the source of a cell selected by `index` or `cell_id`. Requires `content_hash`. |
| `remove_cell` | Delete a cell selected by `index` or `cell_id`. Requires `content_hash` and returns the cell's former index and ID. |
| `remove_cells` | Delete a batch in one save. Each item in `targets` needs an `index` or `cell_id` and a matching `content_hash`. A failed check cancels the batch. |

Indices are zero-based. Read, add, and edit results include the cell, its index, its ID, its type, a
22-character `content_hash`, and an MCP resource URI. The `notebook://notebooks/{path}/cells/{cell_id}`
resource template takes a percent-encoded notebook path and a cell ID. Use the
returned URI to read a cell with `resources/read`.

Pass the `content_hash` for the cell source your edit or removal is based on. Any MCP
client can use it while it matches the current source on disk. The hash stays
the same when outputs, execution counts, or metadata change. If the source
changes, read it again before editing or removing it. The server checks and saves under the
per-notebook lock.

Run the tests with `uv run python -m unittest discover -s tests`.
