"""NBClient integration for running notebook cells and tracking kernel replies."""

import asyncio
from queue import Empty
from time import monotonic

from jupyter_client.asynchronous.client import AsyncKernelClient
from jupyter_client.manager import AsyncKernelManager
from nbclient.exceptions import CellExecutionComplete, CellTimeoutError, DeadKernelError
from nbformat import NotebookNode
from typing_extensions import NotRequired, TypedDict

from ..notebook_data.file_store import cell_source, notebook_format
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
            on_cell_complete=self._track_cell_reply,
            on_cell_executed=self._check_cell_completion,
        )
        self._cell_idle = False
        self._interrupt_pending = False
        self._cell_reply: asyncio.Future[dict[str, object]] | None = None
        self._scratch_client: NotebookKernelClient | None = None

    async def async_execute_code(self, capture: NotebookNode) -> None:
        """Run source without adding a cell to the saved notebook."""
        assert isinstance(self.km, AsyncKernelManager)
        assert isinstance(self.kc, AsyncKernelClient)
        cell = notebook_format.v4.new_code_cell(cell_source(capture))
        notebook = NotebookNode(cells=[cell], metadata={})
        scratch = NotebookKernelClient(notebook, self.km)
        # The pool owns these channels and serializes both clients' requests.
        scratch.kc = self.kc
        scratch.timeout = self.timeout
        caller = asyncio.current_task()
        assert caller is not None
        pending_cancels = caller.cancelling()
        self._scratch_client = scratch
        try:
            await scratch.run_cell(cell, 0)
        except DeadKernelError as error:
            # NBClient can translate caller cancellation during polling into a kernel death.
            if caller.cancelling() > pending_cancels and isinstance(error.__context__, asyncio.CancelledError):
                raise error.__context__ from None
            raise
        finally:
            self._scratch_client = None
            capture["outputs"] = cell["outputs"]

    async def run_cell(self, cell: NotebookNode, cell_index: int) -> NotebookNode:
        self._cell_reply = None
        try:
            return await self.async_execute_cell(cell, cell_index)
        finally:
            if self._cell_reply is not None and not self._cell_reply.done():
                self._cell_reply.cancel()

    async def interrupt_cell(self, manager: AsyncKernelManager) -> InterruptedKernel:
        executing = self._scratch_client or self
        reply = executing._cell_reply
        if self._interrupt_pending:
            return {"interrupted": False, "hint": "An interrupt request is already in progress."}
        if executing._cell_idle or reply is None or reply.done():
            return {"interrupted": False, "hint": "There is no active cell execution to interrupt."}

        self._interrupt_pending = True
        try:
            async with asyncio.timeout(_INTERRUPT_TIMEOUT_SECONDS):
                if not await manager.is_alive():
                    return {"interrupted": False, "hint": "The kernel has exited."}
                if reply.done() or executing._cell_idle:
                    return {"interrupted": False, "hint": "The cell was no longer active before the interrupt could be sent."}
                await manager.interrupt_kernel()
                # Timing out the interrupt must leave execution running.
                await asyncio.wait((reply,))
        except TimeoutError:
            return {
                "interrupted": False,
                "hint": f"The interrupt could not be confirmed within {_INTERRUPT_TIMEOUT_SECONDS} seconds.",
            }
        finally:
            self._interrupt_pending = False

        if reply is not executing._cell_reply or reply.cancelled():
            return {
                "interrupted": False,
                "hint": "Tracking of the original cell execution ended before the interrupt could be confirmed.",
            }
        if not executing._cell_idle:
            return {"interrupted": False, "hint": "The kernel did not report that it became idle after the interrupt request."}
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

    def _track_cell_reply(self, **_: object) -> None:
        # NBClient calls on_cell_complete after submitting the execution request.
        self._cell_reply = asyncio.get_running_loop().create_future()

    def process_message(self, msg: dict[str, object], cell: NotebookNode, cell_index: int) -> NotebookNode | None:
        try:
            return super().process_message(msg, cell, cell_index)
        except CellExecutionComplete:
            self._cell_idle = True
            raise

    async def _check_cell_completion(
        self, *, cell: NotebookNode, cell_index: int, execute_reply: dict[str, object],
    ) -> None:
        if self._cell_reply is not None:
            self._cell_reply.set_result(execute_reply)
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
