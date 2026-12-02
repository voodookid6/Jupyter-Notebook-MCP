import asyncio
import os
import sys
from typing import IO, cast

if sys.platform == "win32":
    from _winapi import CloseHandle
    from asyncio.windows_utils import PipeHandle, pipe
    from msvcrt import open_osfhandle


_MAX_STARTUP_STDERR_BYTES = 4096
_STDERR_DRAIN_TIMEOUT = 0.25


def _open_pipe() -> tuple[IO[bytes], int]:
    if sys.platform == "win32":
        # The asyncio proactor needs an overlapped reader. The child uses a regular writer.
        read_handle, write_handle = pipe(overlapped=(True, False))
        reader = PipeHandle(read_handle)
        try:
            writer = open_osfhandle(write_handle, os.O_WRONLY | os.O_BINARY)
        except BaseException:
            reader.close()
            CloseHandle(write_handle)
            raise
        return cast(IO[bytes], reader), writer

    read_fd, write_fd = os.pipe()
    try:
        return os.fdopen(read_fd, "rb", buffering=0), write_fd
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise


class KernelStderr(asyncio.Protocol):
    """Drain kernel stderr continuously and retain only a bounded startup tail."""

    def __init__(self) -> None:
        self._tail: bytes | None = b""
        self._closed = asyncio.Event()
        self._transport: asyncio.ReadTransport | None = None

    async def open(self) -> int:
        """Attach the reader to the event loop and return the caller-owned writer fd."""
        reader, writer = _open_pipe()
        try:
            self._transport, _ = await asyncio.get_running_loop().connect_read_pipe(lambda: self, reader)
        except BaseException:
            reader.close()
            os.close(writer)
            raise
        return writer

    def data_received(self, data: bytes) -> None:
        if self._tail is not None:
            self._tail = (self._tail + data[-_MAX_STARTUP_STDERR_BYTES:])[-_MAX_STARTUP_STDERR_BYTES:]

    def connection_lost(self, exc: Exception | None) -> None:
        self._closed.set()

    def finish_startup(self) -> str:
        tail = self._tail or b""
        # Keep draining for the kernel's lifetime so stderr writes cannot block it.
        self._tail = None
        return tail.decode("utf-8", errors="replace").strip()

    async def close(self) -> None:
        if self._transport is None:
            return
        try:
            if self._tail is not None:
                # A descendant may still hold the write end after the kernel exits.
                try:
                    await asyncio.wait_for(self._closed.wait(), timeout=_STDERR_DRAIN_TIMEOUT)
                except TimeoutError:
                    pass
        finally:
            self._transport.close()
