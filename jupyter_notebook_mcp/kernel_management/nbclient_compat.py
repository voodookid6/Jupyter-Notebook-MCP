"""NBClient compatibility for remapping saved display IDs after notebook edits."""

from nbclient import NotebookClient
from nbformat import NotebookNode

from ..notebook_data.file_store import cell_identifier, notebook_cells


class NBClientAdapter(NotebookClient):
    def use_notebook(self, notebook: NotebookNode) -> None:
        if self.nb is notebook:
            return

        previous_cells = notebook_cells(self.nb)
        current_cells = notebook_cells(notebook)
        positions = {cell_identifier(cell): index for index, cell in enumerate(current_cells)}
        # NBClient can clear a cell's display references, but exposes no API to move them to a new index.
        display_maps: dict[str, dict[int, list[int]]] = self._display_id_map
        for display_id, cell_map in tuple(display_maps.items()):
            updated: dict[int, list[int]] = {}
            for old_index, output_indices in cell_map.items():
                previous = previous_cells[old_index]
                new_index = positions.get(cell_identifier(previous))
                if output_indices and new_index is not None:
                    old_outputs = previous.get("outputs")
                    if old_outputs == current_cells[new_index].get("outputs"):
                        updated[new_index] = output_indices
            if updated:
                display_maps[display_id] = updated
            else:
                del display_maps[display_id]
        self.nb = notebook
