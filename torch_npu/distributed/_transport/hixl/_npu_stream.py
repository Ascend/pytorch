"""Order host-driven HIXL transfers on an NPU stream and during graph replay."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Any, TYPE_CHECKING

import torch
from torch.distributed._transport._cuda_stream import (
    _closed_captures,
    _event_loop,
    _fatal,
    _HostFn,
    _NUM_SLOTS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


_ACL_STREAM_WAIT_VALUE_GEQ = 0
_ACL_MEM_MALLOC_NORMAL_ONLY = 2
_FLAG_BYTES = ctypes.sizeof(ctypes.c_uint64)
_libascendcl: ctypes.CDLL | None = None


def _driver() -> ctypes.CDLL:
    global _libascendcl
    if _libascendcl is None:
        if sys.platform != "linux":
            raise RuntimeError("NPU stream transfers require Linux")
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtLaunchHostFunc.argtypes = [ctypes.c_void_p, _HostFn, ctypes.c_void_p]
        value_args = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        lib.aclrtValueWait.argtypes = value_args
        lib.aclrtValueWrite.argtypes = value_args
        lib.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
        lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        lib.aclrtFree.argtypes = [ctypes.c_void_p]
        _libascendcl = lib
    return _libascendcl


def _check(result: int, what: str) -> None:
    if result:
        raise RuntimeError(f"{what} failed with ACL error {result}")


def _raw_stream(stream: torch.npu.Stream) -> int:
    handle = stream.npu_stream
    if not handle:
        raise RuntimeError("failed to obtain raw NPU stream handle")
    return handle


class _NPUStreamOrdering:
    """Orders transfers on one NPU stream and owns their callbacks."""

    def __init__(self, stream: torch.npu.Stream) -> None:
        self._driver = _driver()
        self._loop = _event_loop()
        self._stream = stream
        # Keep flag addresses independent of the current stream and graph memory pool.
        self._flags = ctypes.c_void_p()
        self._captured_reset = False
        # A raw ACL stream is private. A pooled user stream could wait on itself.
        self._signal_stream = ctypes.c_void_p()
        # Creating a stream while another thread synchronizes the device can
        # block until synchronization finishes. Create it before queuing waits.
        with torch.npu.device(stream.device):
            _check(
                self._driver.aclrtMalloc(
                    ctypes.byref(self._flags), _NUM_SLOTS * _FLAG_BYTES, _ACL_MEM_MALLOC_NORMAL_ONLY
                ),
                "aclrtMalloc",
            )
            try:
                _check(
                    self._driver.aclrtCreateStream(ctypes.byref(self._signal_stream)),
                    "aclrtCreateStream",
                )
            except BaseException:
                _check(self._driver.aclrtFree(self._flags), "aclrtFree")
                raise
        self._free_slots = list(range(_NUM_SLOTS))
        self._lock = threading.Lock()
        self._closed = False
        # Captured entries have no retirement event and survive every replay.
        self._retained: list[tuple[torch.npu.Event | None, Any, int, Any]] = []

    def _reap(self) -> None:
        retained = []
        for item in self._retained:
            if item[0] is not None and item[0].query():
                self._free_slots.append(item[2])
            else:
                retained.append(item)
        self._retained = retained

    def retained_views(self) -> list[Any]:
        with self._lock:
            return [
                item[1]
                for item in self._retained
                if item[0] is None or not item[0].query()
            ]

    def _signal(self, flag: int) -> None:
        # Called only on the shared asyncio thread, after HIXL completion.
        with torch.npu.device(self._stream.device):
            _check(
                self._driver.aclrtValueWrite(flag, 1, 0, self._signal_stream),
                "aclrtValueWrite",
            )

    def enqueue(
        self, submit: Callable[[], Coroutine[Any, Any, None]], view: Any
    ) -> None:
        with self._lock, torch.npu.stream(self._stream):
            if self._closed:
                raise RuntimeError("transport is closed")
            capturing = torch.npu.is_current_stream_capturing()
            if not capturing:
                self._reap()
            if not self._free_slots:
                raise RuntimeError(
                    "too many pending NPU stream transfers; synchronize the stream"
                )
            stream = _raw_stream(self._stream)
            slot = self._free_slots.pop()
            flag = self._flags.value + slot * _FLAG_BYTES
            device = self._stream.device

            async def transfer() -> None:
                try:
                    torch.npu.set_device(device)
                    await submit()
                    self._signal(flag)
                except BaseException as error:  # noqa: B036
                    _fatal("NPU stream transfer failed", error)

            def start() -> None:
                self._loop.create_task(transfer())

            @_HostFn
            def callback(_: int) -> None:
                try:
                    if self._closed:
                        raise RuntimeError("NPU graph replayed after transport close")
                    self._loop.call_soon_threadsafe(start)
                except BaseException as error:  # noqa: B036
                    _fatal("NPU stream transfer callback failed", error)

            try:
                # Device-side reset runs before the callback on every replay.
                _check(self._driver.aclrtValueWrite(flag, 0, 0, stream), "aclrtValueWrite")
                if capturing:
                    # The graph can contain the reset even if the host launch fails.
                    self._captured_reset = True
                _check(self._driver.aclrtLaunchHostFunc(stream, callback, None), "aclrtLaunchHostFunc")
            except BaseException:
                self._free_slots.append(slot)
                raise
            try:
                # Wait until the 64-bit device word reaches the completion value.
                _check(
                    self._driver.aclrtValueWait(flag, 1, _ACL_STREAM_WAIT_VALUE_GEQ, stream),
                    "aclrtValueWait",
                )
            except BaseException as error:  # noqa: B036
                _fatal("NPU stream transfer completion wait failed", error)
            retired = None
            if not capturing:
                retired = torch.npu.Event()
                retired.record(self._stream)
            self._retained.append((retired, view, slot, callback))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            torch.npu.synchronize(self._stream.device)
            with torch.npu.device(self._stream.device):
                if self._signal_stream.value is not None:
                    _check(self._driver.aclrtDestroyStream(self._signal_stream), "aclrtDestroyStream")
                    self._signal_stream.value = None
                # A replay can reset a captured address before the callback checks _closed.
                if not self._captured_reset:
                    _check(self._driver.aclrtFree(self._flags), "aclrtFree")
                    self._flags.value = None
            _closed_captures.extend(
                item[3] for item in self._retained if item[0] is None
            )
            self._retained.clear()
            self._closed = True
