import asyncio
import logging

from anyio import CancelScope


async def wait_for_task(
    task: asyncio.Task[None], *, logger: logging.Logger, failure_message: str
) -> None:
    """Wait for a task to settle before propagating cancellation of its caller."""
    cancellation: asyncio.CancelledError | None = None
    with CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as error:
                if cancellation is None:
                    cancellation = error
            except Exception:
                break
    if cancellation is not None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error(failure_message, exc_info=error)
        raise cancellation
    task.result()
