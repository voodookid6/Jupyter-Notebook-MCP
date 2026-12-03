"""NBClient integration for running notebook cells and tracking kernel replies."""

import asyncio
from queue import Empty
from time import monotonic

from jupyter_client.asynchronous.client import AsyncKernelClient
from jupyter_client.manager import AsyncKernelManager
from nbclient.exceptions import CellExecutionComplete, CellTimeoutError
from nbformat import NotebookNode
from typing_extensions import NotRequired, TypedDict

from .nbclient_compat import NBClientAdapter

_INTERRUPT_TIMEOUT_SECONDS = 5
_TIMEOUT_REPLY = object()


class InterruptedKernel(TypedDict):
    interrupted: bool
    hint: NotRequired[str]


class KernelCellTimeout(CellTimeoutError):
    def __init__(self, message: str, *, interrupt_timed_out: bool) -> None:
        super().__init__(message)
        self.interrupt_timed_out = interrupt_timed_out


class NotebookKernelClient(NBClientAdapter):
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

    async def async_execute_code(self, capture: NotebookNode) -> None:
        """Run source without adding a cell to the saved notebook."""
        self._cell_idle = False
        await self._execute_unsaved_cell(capture)

    async def interrupt_cell(self, manager: AsyncKernelManager) -> InterruptedKernel:
        reply = self._active_reply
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

        if reply is not self._active_reply or not self._cell_idle or reply.cancelled() or reply.exception():
            return {"interrupted": False}
        content = reply.result()["content"]
        assert isinstance(content, dict)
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
