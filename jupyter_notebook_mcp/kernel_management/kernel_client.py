"""NBClient integration for running notebook cells and tracking kernel replies."""

import asyncio
from queue import Empty
from time import monotonic

from jupyter_client.asynchronous.client import AsyncKernelClient
from jupyter_client.manager import AsyncKernelManager
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionComplete, CellTimeoutError, DeadKernelError
from nbformat import NotebookNode
from typing_extensions import NotRequired, TypedDict

from ..notebook_data.file_store import cell_identifier, cell_source, notebook_cells

_INTERRUPT_TIMEOUT_SECONDS = 5
_TIMEOUT_REPLY = object()
_UNSAVED_CODE_INDEX = -1


class InterruptedKernel(TypedDict):
    interrupted: bool
    hint: NotRequired[str]


class KernelCellTimeout(CellTimeoutError):
    def __init__(self, message: str, *, interrupt_timed_out: bool) -> None:
        super().__init__(message)
        self.interrupt_timed_out = interrupt_timed_out


class NotebookKernelClient(NotebookClient):
    def __init__(self, notebook: NotebookNode, manager: AsyncKernelManager) -> None:
        super().__init__(
            notebook,
            km=manager,
            force_raise_errors=True,
            interrupt_on_timeout=True,
            error_on_timeout={
                "ename": "CellTimeoutError", "evalue": "Cell execution timed out", "traceback": [],
                "timeout_marker": _TIMEOUT_REPLY,
            },
            iopub_timeout=_INTERRUPT_TIMEOUT_SECONDS,
            record_timing=False,
            on_cell_execute=self._prepare_cell,
            on_cell_executed=self._check_cell_completion,
        )
        self._cell_idle = False
        self._interrupt_pending = False
        self._unsaved_code: NotebookNode | None = None

    async def async_execute_code(self, capture: NotebookNode) -> None:
        """Send source directly and use NBClient's polling to collect its outputs."""
        client = self.kc
        assert isinstance(client, AsyncKernelClient)
        self._cell_idle = False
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
            await self._check_cell_completion(cell=capture, cell_index=_UNSAVED_CODE_INDEX, execute_reply=reply)
            await self._check_raise_for_error(capture, _UNSAVED_CODE_INDEX, reply)
        except asyncio.CancelledError:
            if alive_task.done() and not alive_task.cancelled():
                raise DeadKernelError("Kernel died") from None
            raise
        finally:
            alive_task.cancel()
            output_task.cancel()
            await asyncio.gather(alive_task, output_task, return_exceptions=True)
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

    async def interrupt_cell(self, manager: AsyncKernelManager) -> InterruptedKernel:
        reply = self.task_poll_for_reply
        if self._interrupt_pending or self._cell_idle or reply is None or reply.done():
            return {"interrupted": False}

        self._interrupt_pending = True
        try:
            async with asyncio.timeout(_INTERRUPT_TIMEOUT_SECONDS):
                if not await manager.is_alive() or reply.done() or self._cell_idle:
                    return {"interrupted": False}
                await manager.interrupt_kernel()
                # A timeout in this tool must leave NBClient's reply task running.
                await asyncio.wait((reply,))
        except TimeoutError:
            return {"interrupted": False}
        finally:
            self._interrupt_pending = False

        if reply is not self.task_poll_for_reply or not self._cell_idle or reply.cancelled() or reply.exception():
            return {"interrupted": False}
        content = reply.result()["content"]
        if content.get("status") == "error" and content.get("ename") == "KeyboardInterrupt":
            return {"interrupted": True}
        return {
            "interrupted": False,
            "hint": "The cell finished and the kernel went idle after the interrupt request. "
                    "Whether the interrupt caused the cell to stop is unknown.",
        }

    def _prepare_cell(self, *, cell_index: int, **_: object) -> None:
        self._cell_idle = False
        # NBClient replaces the cell's outputs after this hook.
        self.clear_display_id_mapping(cell_index)

    def process_message(self, msg: dict[str, object], cell: NotebookNode, cell_index: int) -> NotebookNode | None:
        try:
            return super().process_message(msg, cell, cell_index)
        except CellExecutionComplete:
            self._cell_idle = True
            raise

    async def _check_cell_completion(
        self, *, cell: NotebookNode, cell_index: int, execute_reply: dict[str, object],
    ) -> None:
        content = execute_reply["content"]
        assert isinstance(content, dict)
        if content.get("timeout_marker") is _TIMEOUT_REPLY:
            # NBClient sent the interrupt and waited for the original cell's IOPub idle message.
            timeout = self.timeout
            assert timeout is not None
            raise KernelCellTimeout(f"Cell execution timed out after {timeout} s.", interrupt_timed_out=not self._cell_idle)
        if self._cell_idle:
            return

        message = f"Timeout waiting for IOPub output after {self.iopub_timeout} s."
        manager = self.km
        assert isinstance(manager, AsyncKernelManager)
        parent_header = execute_reply["parent_header"]
        assert isinstance(parent_header, dict)
        msg_id = parent_header["msg_id"]
        assert isinstance(msg_id, str)
        try:
            await manager.interrupt_kernel()
            await self._wait_for_cell_idle(msg_id, cell, cell_index)
        except (Empty, TimeoutError) as error:
            raise KernelCellTimeout(message, interrupt_timed_out=True) from error
        raise KernelCellTimeout(message, interrupt_timed_out=False)

    async def _wait_for_cell_idle(self, msg_id: str, cell: NotebookNode, index: int) -> None:
        client = self.kc
        assert isinstance(client, AsyncKernelClient)
        deadline = monotonic() + _INTERRUPT_TIMEOUT_SECONDS
        while (remaining := deadline - monotonic()) > 0:
            message = await client.get_iopub_msg(timeout=remaining)
            if message["parent_header"].get("msg_id") == msg_id:
                try:
                    self.process_message(message, cell, index)
                except CellExecutionComplete:
                    return
        raise TimeoutError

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
