"""Compatibility boundary for NBClient's private polling and display APIs.

Direct execution uses the same polling tasks as NBClient 0.11 without inserting a
cell into its notebook. Review this adapter when updating the NBClient dependency.
"""

import asyncio

from jupyter_client.asynchronous.client import AsyncKernelClient
from nbclient import NotebookClient
from nbclient.exceptions import DeadKernelError
from nbclient.util import run_hook
from nbformat import NotebookNode

from ..notebook_data.file_store import cell_identifier, cell_source, notebook_cells

_UNSAVED_CODE_INDEX = -1


class NBClientAdapter(NotebookClient):
    _unsaved_code: NotebookNode | None = None

    @property
    def _active_reply(self) -> asyncio.Future[dict[str, object]] | None:
        return self.task_poll_for_reply

    async def _execute_unsaved_cell(self, capture: NotebookNode) -> None:
        """Send source directly and use NBClient's polling to collect its outputs."""
        client = self.kc
        assert isinstance(client, AsyncKernelClient)
        self.clear_before_next_output = False
        msg_id = client.execute(cell_source(capture), allow_stdin=False)
        # Display IDs for direct execution belong to this request's output buffer.
        saved_display_ids = self._display_id_map
        self._display_id_map = {}
        self._unsaved_code = capture
        alive_task = asyncio.create_task(self._async_poll_kernel_alive())
        output_task = asyncio.create_task(self._async_poll_output_msg(msg_id, capture, _UNSAVED_CODE_INDEX))
        reply_task = asyncio.create_task(
            self._async_poll_for_reply(msg_id, capture, self.timeout, output_task, alive_task),
        )
        self.task_poll_for_reply = reply_task
        try:
            reply = await reply_task
            await run_hook(
                self.on_cell_executed, cell=capture, cell_index=_UNSAVED_CODE_INDEX, execute_reply=reply,
            )
            await self._check_raise_for_error(capture, _UNSAVED_CODE_INDEX, reply)
        except asyncio.CancelledError:
            if alive_task.done() and not alive_task.cancelled():
                raise DeadKernelError("Kernel died") from None
            raise
        finally:
            alive_task.cancel()
            output_task.cancel()
            try:
                await asyncio.gather(alive_task, output_task, return_exceptions=True)
            finally:
                self._unsaved_code = None
                self._display_id_map = saved_display_ids

    def _update_display_id(self, display_id: str, msg: dict[str, object]) -> None:
        cell = self._unsaved_code
        if cell is None:
            super()._update_display_id(display_id, msg)
            return
        # Direct execution only updates outputs collected for this request.
        content = msg["content"]
        assert isinstance(content, dict)
        cell_map: dict[int, list[int]] = self._display_id_map.get(display_id, {})
        for index in cell_map.get(_UNSAVED_CODE_INDEX, []):
            output = cell.outputs[index]
            output["data"] = content["data"]
            output["metadata"] = content["metadata"]

    def use_notebook(self, notebook: NotebookNode) -> None:
        if self.nb is notebook:
            return

        previous_cells = notebook_cells(self.nb)
        current_cells = notebook_cells(notebook)
        positions = {cell_identifier(cell): index for index, cell in enumerate(current_cells)}
        display_maps: dict[str, dict[int, list[int]]] = self._display_id_map
        # Display references use positional indices. Keep them attached to the same saved outputs.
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
