from __future__ import annotations

import asyncio
import base64
import time
import uuid
from concurrent.futures import Future as _ThreadFuture, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from functools import partial
from importlib import import_module
from threading import Condition, current_thread, RLock, Thread
from typing import Any, cast, Literal, TYPE_CHECKING

import torch
from torch.distributed._transport._api import (
    _remaining,
    Memory,
    MemoryView,
    MutableMemoryView,
    Notification,
    PeerId,
    RemoteBuffer,
    Transport,
    Work,
)
from torch.distributed._transport._work import _FutureWork, _validate_timeout, wait_all

from ._memory import _Registration, HIXLMemory, HIXLMemoryView, HIXLMutableMemoryView, HIXLRemoteBuffer
from ._work import _HIXLWork

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._npu_stream import _NPUStreamOrdering


_MAX_NOTIFICATION_SIZE = 768

# Registered memory can still receive remote DMA after the last local transfer.
# Retain its owner until explicit unregister/close, not merely Work completion.
_live_transports: set[HIXLTransport] = set()


def _supported(device: torch.device) -> bool:
    if device.type == "cpu":
        return True
    accelerator = torch.accelerator.current_accelerator()
    return accelerator is not None and device.type == accelerator.type


def _load_backend() -> Any:
    try:
        return import_module("hixl")
    except (ImportError, OSError) as error:
        raise RuntimeError("HIXL transport requires the hixl package") from error


def _engine_device(device: torch.device | None) -> int:
    if device is not None and device.type == "npu" and device.index is not None:
        return device.index
    return torch.npu.current_device()


def _device_context(index: int):
    return torch.npu.device(index)


def _check_status(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"HIXL {operation} failed with status {status}")


class HIXLTransport(Transport):
    """One-sided tensor transport backed by HIXL.

    Stream transfers follow the selected NPU stream and can be captured in an NPU graph.
    """

    def __init__(self, device: torch.device | str | None = None, *, engine_name: str | None = None,
                 backend_options: dict[str, str] | None = None, timeout: float = 30.0) -> None:
        super().__init__(device)
        if self.device is not None and not _supported(self.device):
            raise ValueError("HIXL transport requires a CPU or accelerator device")
        if engine_name is not None and not isinstance(engine_name, str):
            raise TypeError("engine_name must be a string")
        if timeout is None:
            raise ValueError("default timeout must be finite and nonnegative")
        _validate_timeout(timeout)
        if backend_options is not None and (not isinstance(backend_options, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in backend_options.items())):
            raise TypeError("backend_options must map strings to strings")
        self._backend = _load_backend()
        self._engine_name = engine_name or f"torch-{uuid.uuid4().hex}"
        options = dict(backend_options or {})
        if options.setdefault("BufferPool", "0:0") != "0:0":
            raise ValueError('HIXL transport requires BufferPool="0:0"')
        self._timeout = self._default_timeout = timeout
        self._operation_lock = RLock()
        self._npu_streams: dict[tuple[int, int], _NPUStreamOrdering] = {}
        # Concurrent first use can replace a cache entry. Each ordering owns device flag memory.
        self._all_npu_orderings: list[_NPUStreamOrdering] = []
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._peers: set[str] = set()
        # Peers whose link was torn down to abort a failed transfer. Their
        # metadata stays valid: the next submission re-imports and reconnects.
        self._aborted: set[str] = set()
        self._failed: set[str] = set()
        self._peer_md: dict[str, bytes] = {}
        self._pending: dict[int, Any] = {}
        self._sends: set[_FutureWork] = set()
        self._notify_cv = Condition()
        self._received: list[Notification] = []
        self._requests: dict[int, tuple[_ThreadFuture[None], tuple[_Registration, ...], Any, str]] = {}
        self._poll_cv = Condition()
        self._poller: Thread | None = None
        self._poller_stopped = False
        self._closed = False
        self._closing = False
        self._device_index = _engine_device(self.device)
        with self._context():
            engine = self._backend.Hixl()
            _check_status("initialize", engine.initialize(self._engine_name, options))
        self._engine = engine
        self._notifier = ThreadPoolExecutor(4, thread_name_prefix="hixl-notify")

    @staticmethod
    def supported() -> bool:
        try:
            return hasattr(_load_backend(), "Hixl")
        except Exception:
            return False

    def _ensure_open(self) -> Any:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")
        return self._engine

    @contextmanager
    def _locked(self, timeout: float | None):
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        if not self._operation_lock.acquire(timeout=timeout):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self._operation_lock.release()

    @asynccontextmanager
    async def _locked_async(self, deadline: float):
        while not self._operation_lock.acquire(blocking=False):
            if time.monotonic() >= deadline:
                raise TimeoutError("transport lock wait timed out")
            await asyncio.sleep(0)
        try:
            yield
        finally:
            self._operation_lock.release()

    def _call(self, operation: Any, timeout: float | None) -> Any:
        with self._locked(timeout):
            self._ensure_open()
            return operation()

    def _context(self):
        return _device_context(self._device_index)

    def bind(self, *, timeout: float | None = None) -> bytes:
        return self._call(self._export_metadata, timeout)

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        def connect_peer():
            self._import_metadata(peer_url)
            return 0
        return self._call(connect_peer, timeout)

    def _export_metadata(self) -> bytes:
        status, metadata = self._engine.export_local_md()
        _check_status("export_local_md", status)
        return metadata.encode("utf-8")

    def _import_metadata(self, metadata: bytes, expected_peer: str | None = None) -> str:
        status, peer = self._engine.import_remote_md(metadata.decode("utf-8"))
        _check_status("import_remote_md", status)
        if expected_peer is not None and peer != expected_peer:
            if peer not in self._peers:
                try:
                    _check_status("disconnect", self._engine.disconnect(peer))
                except Exception:
                    self._peers.add(peer)
                    self._closing = True
                    _live_transports.add(self)
                    raise
            raise ValueError("remote buffer metadata names a different peer")
        self._peers.add(peer)
        self._aborted.discard(peer)
        self._peer_md[peer] = metadata
        _live_transports.add(self)
        return peer

    def connected(self) -> bool:
        return bool(self._peers) and not self._closed and not self._closing

    @property
    def peer_id(self) -> PeerId:
        return self._engine_name

    def max_notification_size(self) -> int:
        return _MAX_NOTIFICATION_SIZE

    def send_notification(
        self, peer: PeerId, payload: bytes, *, timeout: float | None = None
    ) -> Work:
        self._check_notification(payload)
        _validate_timeout(timeout)
        wait_timeout = self._timeout if timeout is None else timeout

        def submit() -> _FutureWork:
            if peer not in self._peers:
                raise ValueError("peer is not connected")
            if peer in self._aborted:
                # The link was dropped to abort a failed transfer; notifications
                # do not carry metadata, so rebuild it from the last import.
                metadata = self._peer_md.get(peer)
                if metadata is None:
                    raise RuntimeError(
                        "peer link was aborted after a failed transfer; "
                        "reconnect before sending notifications"
                    )
                self._import_metadata(metadata, peer)
            notify = self._notify_message(payload)
            future = self._send_notify(self._engine, peer, notify, wait_timeout)
            work = _FutureWork(future, wait_timeout)

            def untrack(_: _ThreadFuture[None]) -> None:
                with self._operation_lock:
                    self._sends.discard(work)

            self._sends.add(work)
            work._future.add_done_callback(untrack)
            return work

        return self._call(submit, timeout)

    def _notify_message(self, payload: bytes) -> Any:
        return self._backend.NotifyDesc(
            self._engine_name, base64.b64encode(payload).decode("ascii")
        )

    def _send_notify(
        self, engine: Any, peer: str, notify: Any, timeout: float
    ) -> _ThreadFuture[None]:
        timeout_ms = max(1, min(int(max(timeout, self._timeout) * 1000), 2**31 - 1))

        def send() -> None:
            _check_status("send_notify", engine.send_notify(peer, notify, timeout_ms))

        return self._notifier.submit(send)

    def _then_notify(
        self, transfer: _ThreadFuture[None], engine: Any, peer: str, notify: Any,
        timeout: float,
    ) -> _ThreadFuture[None]:
        result: _ThreadFuture[None] = _ThreadFuture()

        def forward(done: _ThreadFuture[None]) -> None:
            if (error := done.exception()) is not None:
                result.set_exception(error)
            else:
                result.set_result(None)

        def send_after(done: _ThreadFuture[None]) -> None:
            if done.exception() is not None:
                forward(done)
                return
            # Runs on the poller thread, where an escaped exception would leave
            # the Work pending forever and wedge close().
            try:
                self._send_notify(engine, peer, notify, timeout).add_done_callback(forward)
            except BaseException as error:  # noqa: B036
                result.set_exception(error)

        transfer.add_done_callback(send_after)
        return result

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
        _validate_timeout(timeout)
        timeout = self._timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        delay = 1e-6
        with self._notify_cv:
            while True:
                self._ensure_open()
                self._drain_notifications()
                remaining = deadline - time.monotonic()
                if self._received or remaining <= 0:
                    received, self._received = self._received, []
                    return received
                self._notify_cv.wait(min(delay, remaining))
                delay = min(delay * 2, 1e-3)

    def _drain_notifications(self) -> None:
        # Caller holds _notify_cv.
        status, notifies = self._engine.get_notifies()
        _check_status("get_notifies", status)
        for notify in notifies:
            try:
                payload = base64.b64decode(notify.notify_msg, validate=True)
            except ValueError:
                continue
            if payload:
                self._received.append(Notification(notify.name, payload))

    def _poll(self) -> None:
        engine = self._engine
        delay = 0.0
        while True:
            with self._poll_cv:
                if delay:
                    self._poll_cv.wait(delay)
                while not self._requests and not self._poller_stopped:
                    self._poll_cv.wait()
                    delay = 0.0
                if self._poller_stopped:
                    return
                requests = list(self._requests.items())
            settled = []
            for handle, (future, _, _, peer) in requests:
                try:
                    status, state = engine.get_transfer_status(handle)
                    if status != 0:
                        raise RuntimeError(
                            f"HIXL get_transfer_status failed with status {status}"
                        )
                except BaseException as error:  # noqa: B036
                    settled.append((handle, future, error, peer))
                    continue
                if state == self._backend.TransferStatus.WAITING:
                    continue
                if state == self._backend.TransferStatus.COMPLETED:
                    settled.append((handle, future, None, peer))
                    continue
                settled.append((
                    handle, future, RuntimeError(f"HIXL transfer failed: {state}"), peer,
                ))
            # A transfer that did not complete may still have device tasks in flight, so
            # the link has to come down before that memory may be deregistered. The link
            # is dropped where the memory is actually released, not here: a caller who
            # never deregisters should not pay for a disconnect, and Disconnect must not
            # run next to another engine call, which the poller cannot ensure.
            failed_peers = {peer for _, _, error, peer in settled if error is not None}
            with self._poll_cv:
                self._failed.update(failed_peers)
                for handle, future, *_ in settled:
                    entry = self._requests.get(handle)
                    if entry is not None and entry[0] is future:
                        del self._requests[handle]
            for _, future, error, _ in settled:
                if error is None:
                    future.set_result(None)
                else:
                    future.set_exception(error)
            delay = 0.0 if settled else min(max(delay * 2, 1e-6), 1e-3)

    def _abort_peers(self, engine: Any, peers: Iterable[str]) -> frozenset[str]:
        """Drop the links to ``peers`` so their in-flight DMA is aborted.

        HIXL never reports ``TIMEOUT`` and a failed status query cannot prove the
        device stopped touching a buffer, so ``Disconnect`` is the only way to
        establish quiescence: it aborts the in-flight device tasks on the link
        before releasing it. Returns the peers that could not be quiesced, whose
        memory the caller must keep retained. Called on the paths that release
        memory, which all hold ``_operation_lock``.
        """
        failed: set[str] = set()
        for peer in list(peers):
            if peer not in self._peers or peer in self._aborted:
                continue
            try:
                if engine.disconnect(peer) != 0:
                    failed.add(peer)
                    continue
            except BaseException:  # noqa: B036
                failed.add(peer)
                continue
            self._aborted.add(peer)
        return frozenset(failed)

    def _prune(self, key: int) -> None:
        with self._operation_lock:
            self._pending.pop(key, None)

    def register_memory(self, tensor: torch.Tensor, *, timeout: float | None = None) -> HIXLMemory:
        return self._call(lambda: self._register_memory(tensor), timeout)

    def deserialize_remote_buffer(self, data: bytes) -> HIXLRemoteBuffer:
        return HIXLRemoteBuffer.deserialize(data)

    def _register_memory(self, tensor: torch.Tensor) -> HIXLMemory:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor")
        if not tensor.is_contiguous():
            raise ValueError("HIXL transport requires a contiguous tensor")
        if tensor.numel() == 0:
            raise ValueError("cannot register an empty tensor")
        self._check_device(tensor.device)
        if not _supported(tensor.device):
            raise ValueError("HIXL transport requires CPU or accelerator tensors")
        if tensor.device.type == "npu" and tensor.device.index != self._device_index:
            raise ValueError("tensor must use the HIXL engine device")
        address, length = tensor.data_ptr(), tensor.numel() * tensor.element_size()
        key = address, length, str(tensor.device)
        if registration := self._registrations.get(key):
            return HIXLMemory(self, registration)
        mem_type = self._backend.MemType.MEM_HOST if tensor.device.type == "cpu" else self._backend.MemType.MEM_DEVICE
        status, handle = self._engine.register_mem(self._backend.MemDesc(address, length), mem_type)
        _check_status("register_mem", status)
        registration = _Registration(tensor, tensor.untyped_storage(), handle, address, length,
                                     max(tensor.get_device(), 0), "HOST" if tensor.device.type == "cpu" else "DEVICE")
        self._registrations[key] = registration
        _live_transports.add(self)
        return HIXLMemory(self, registration)

    def unregister_memory(self, memory: Memory, *, timeout: float | None = None) -> None:
        def unregister():
            if not isinstance(memory, HIXLMemory) or memory._transport is not self:
                raise TypeError("memory was not registered by this transport")
            self._unregister(memory._registration)
            if not self._registrations and not self._pending and not self._peers:
                _live_transports.discard(self)
        self._call(unregister, timeout)

    def _unregister(self, registration: _Registration) -> None:
        if not registration.active:
            return
        if any(
            cast(HIXLMemoryView, view)._memory._registration is registration
            for view in self._npu_stream_views()
        ):
            raise RuntimeError(
                "memory is retained by NPU stream transfers or graphs"
            )
        if any(view._memory._registration is registration
               for work in self._pending.values()
               if not work.is_completed()
               for view in work._views):
            raise RuntimeError("memory has pending transfers; wait before unregistering")
        if self._failed:
            # Deregistering with the link up is what the ordinary path does, here and
            # upstream: the caller owns the promise that no peer still reaches this
            # memory, so the address HIXL leaves in the channel is never touched. A
            # failed transfer is the one case where that promise cannot be made, since
            # its device tasks may still be writing, so those links go down first.
            unquiesced = self._abort_peers(self._engine, self._failed)
            self._failed = set(unquiesced)
            if unquiesced:
                raise RuntimeError(
                    f"cannot quiesce {sorted(unquiesced)}; memory stays registered"
                )
        _check_status("deregister_mem", self._engine.deregister_mem(registration.handle))
        registration.active = False
        key = next(key for key, value in self._registrations.items() if value is registration)
        del self._registrations[key]

    def _remote_buffer(self, registration: _Registration) -> HIXLRemoteBuffer:
        registration.ensure_active()
        metadata = self._export_metadata()
        return HIXLRemoteBuffer(self._engine_name, registration.address, registration.length,
                                registration.device_id, registration.memory_type, metadata)

    def _check_transfer(self, local_buffer: MemoryView, remote_buffer: RemoteBuffer, *, mutable: bool) -> None:
        self._call(lambda: self._validate_transfer(local_buffer, remote_buffer, mutable=mutable), None)

    def _validate_transfer(self, local_buffer: MemoryView, remote_buffer: RemoteBuffer, *, mutable: bool) -> None:
        expected_type = HIXLMutableMemoryView if mutable else HIXLMemoryView
        if not isinstance(local_buffer, expected_type) or local_buffer._memory._transport is not self:
            raise TypeError("local_buffer was not registered by this transport")
        if not isinstance(remote_buffer, HIXLRemoteBuffer):
            raise TypeError("remote_buffer was not registered by a HIXL transport")
        if remote_buffer.memory_type not in ("HOST", "DEVICE"):
            raise ValueError(f"unsupported remote memory type {remote_buffer.memory_type!r}")
        if remote_buffer.peer_id not in self._peers:
            raise ValueError("remote buffer does not belong to a connected peer")
        if local_buffer.size() > remote_buffer.length:
            raise ValueError("local view does not fit in the remote buffer")
        registration = local_buffer._memory._registration
        registration.ensure_active()
        if registration.tensor.data_ptr() != registration.address or (
                registration.tensor.numel() * registration.tensor.element_size() != registration.length):
            raise RuntimeError("registered tensor was resized or its storage was replaced")

    def _submit_group(
        self, engine: Any, operation: str, peer: str,
        pairs: list[tuple[HIXLMemoryView, HIXLRemoteBuffer]],
        timeout: float | None, notify: Any = None,
    ) -> _HIXLWork:
        views = [view for view, _ in pairs]
        registrations = tuple({
            id(view._memory._registration): view._memory._registration
            for view in views
        }.values())
        descriptors = [
            self._backend.TransferOpDesc(
                view._memory._registration.address + view._offset,
                remote.address,
                view.size(),
            )
            for view, remote in pairs
        ]
        try:
            status, handle = engine.transfer_async(
                peer, getattr(self._backend.TransferOp, operation), descriptors
            )
            _check_status("transfer_async", status)
        except BaseException:
            # Submission may have reached the device before it failed.
            if self._abort_peers(engine, [peer]):
                self._closing = True
                _live_transports.add(self)
            raise
        transfer: _ThreadFuture[None] = _ThreadFuture()
        future = transfer if notify is None else self._then_notify(
            transfer, engine, peer, notify, timeout or self._timeout
        )
        work = _HIXLWork(self, views, future, timeout)
        self._pending[id(work)] = work
        future.add_done_callback(lambda _: self._prune(id(work)))
        _live_transports.add(self)
        with self._poll_cv:
            self._requests[handle] = (transfer, registrations, descriptors, peer)
            if self._poller is None:
                self._poller = Thread(target=self._poll, name="hixl", daemon=True)
                self._poller.start()
            self._poll_cv.notify()
        return work

    def _submit(self, operation: str, local_buffer: MemoryView, remote_buffer: RemoteBuffer,
                *, mutable: bool, timeout: float, notification: bytes | None = None) -> _HIXLWork:
        engine = self._ensure_open()
        self._validate_transfer(local_buffer, remote_buffer, mutable=mutable)
        local_view = cast(HIXLMemoryView, local_buffer)
        remote = cast(HIXLRemoteBuffer, remote_buffer)
        notify: Any = None
        if notification is not None:
            self._check_notification(notification)
            if local_view.size() == 0:
                raise ValueError("zero-byte transfers cannot carry notifications")
            notify = self._notify_message(notification)
        if local_view.size() == 0:
            return _HIXLWork(self, [local_view], None, timeout)
        self._import_metadata(remote.metadata, remote.peer_id)
        return self._submit_group(
            engine, operation, remote.peer_id, [(local_view, remote)], timeout, notify
        )

    def _submit_batch(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: list[tuple[MemoryView, RemoteBuffer]],
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        with self._locked(_remaining(deadline)):
            return self._submit_requests(operation, transfers, deadline)

    def _submit_requests(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: list[tuple[MemoryView, RemoteBuffer]],
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        engine = self._ensure_open()
        mutable = operation == "READ"
        for local_buffer, remote_buffer in transfers:
            self._validate_transfer(local_buffer, remote_buffer, mutable=mutable)
        groups: dict[tuple[str, str, str], list[tuple[HIXLMemoryView, HIXLRemoteBuffer]]] = {}
        loaded: set[tuple[str, bytes]] = set()
        for local_buffer, remote_buffer in transfers:
            view = cast(HIXLMemoryView, local_buffer)
            remote = cast(HIXLRemoteBuffer, remote_buffer)
            if view.size() == 0:
                continue
            if (remote.peer_id, remote.metadata) not in loaded:
                if _remaining(deadline) == 0:
                    raise TimeoutError("transport batch timed out before dispatch")
                self._import_metadata(remote.metadata, remote.peer_id)
                loaded.add((remote.peer_id, remote.metadata))
            key = (remote.peer_id, view._memory._registration.memory_type, remote.memory_type)
            groups.setdefault(key, []).append((view, remote))
        works: list[Work] = []
        for (peer, _, _), pairs in groups.items():
            try:
                remaining = _remaining(deadline)
                if remaining == 0:
                    raise TimeoutError("transport batch timed out before dispatch")
                work = self._submit_group(engine, operation, peer, pairs, remaining)
            except Exception as error:
                if not works:
                    raise
                return works, error
            works.append(work)
        return works, None

    def _start(self, operation: str, local_buffer: MemoryView, remote_buffer: RemoteBuffer,
               *, mutable: bool, async_op: bool, timeout: float | None,
               notification: bytes | None = None) -> int | Work:
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        work = self._call(
            lambda: self._submit(operation, local_buffer, remote_buffer, mutable=mutable,
                                 timeout=timeout, notification=notification), timeout)
        if async_op:
            return work
        work._timeout = max(0.0, deadline - time.monotonic())
        work.wait()
        return 0

    def write(self, local_buffer: MemoryView, remote_buffer: RemoteBuffer, *,
              async_op: bool = False, timeout: float | None = None,
              notification: bytes | None = None) -> int | Work:
        return self._start("WRITE", local_buffer, remote_buffer, mutable=False,
                           async_op=async_op, timeout=timeout, notification=notification)

    def read(self, local_buffer: MutableMemoryView, remote_buffer: RemoteBuffer, *,
             async_op: bool = False, timeout: float | None = None,
             notification: bytes | None = None) -> int | Work:
        return self._start("READ", local_buffer, remote_buffer, mutable=True,
                           async_op=async_op, timeout=timeout, notification=notification)

    async def _transfer_async(self, operation: str, local_buffer: MemoryView, remote_buffer: RemoteBuffer,
                              *, mutable: bool, timeout: float | None,
                              notification: bytes | None = None) -> None:
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        async with self._locked_async(deadline):
            self._ensure_open()
            work = self._submit(operation, local_buffer, remote_buffer, mutable=mutable,
                                timeout=timeout, notification=notification)
        try:
            await wait_all([work], timeout=max(0.0, deadline - time.monotonic()))
        finally:
            if work.is_completed():
                await asyncio.to_thread(self._prune, id(work))

    async def write_async(self, local_buffer: MemoryView, remote_buffer: RemoteBuffer, *,
                          timeout: float | None = None, notification: bytes | None = None) -> None:
        await self._transfer_async("WRITE", local_buffer, remote_buffer, mutable=False,
                                   timeout=timeout, notification=notification)

    async def read_async(self, local_buffer: MutableMemoryView, remote_buffer: RemoteBuffer, *,
                         timeout: float | None = None, notification: bytes | None = None) -> None:
        await self._transfer_async("READ", local_buffer, remote_buffer, mutable=True,
                                   timeout=timeout, notification=notification)

    def write_stream(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        stream: torch.npu.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Write a local view in order on ``stream`` (default: current).

        Returns once enqueued. Backends with native stream support may override this.
        """
        _validate_timeout(timeout)
        if timeout == 0:
            raise ValueError("stream transfers require a positive timeout")
        self._check_transfer(local_buffer, remote_buffer, mutable=False)
        submit = partial(self.write_async, local_buffer, remote_buffer, timeout=timeout)
        self._npu_stream(stream or torch.npu.current_stream()).enqueue(
            submit, local_buffer
        )

    def read_stream(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer,
        *,
        stream: torch.npu.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Read into a local view in order on ``stream`` (default: current)."""
        _validate_timeout(timeout)
        if timeout == 0:
            raise ValueError("stream transfers require a positive timeout")
        self._check_transfer(local_buffer, remote_buffer, mutable=True)
        submit = partial(self.read_async, local_buffer, remote_buffer, timeout=timeout)
        self._npu_stream(stream or torch.npu.current_stream()).enqueue(
            submit, local_buffer
        )

    def _npu_stream(self, stream: torch.npu.Stream) -> _NPUStreamOrdering:
        from ._npu_stream import _NPUStreamOrdering, _raw_stream

        key = (stream.device.index, _raw_stream(stream))
        if key not in self._npu_streams:
            ordering = _NPUStreamOrdering(stream)
            self._all_npu_orderings.append(ordering)
            self._npu_streams[key] = ordering
        return self._npu_streams[key]

    def _npu_stream_views(self) -> list[MemoryView]:
        """Return views retained by enqueued or captured stream transfers."""
        return [
            view
            for ordering in self._npu_streams.values()
            for view in ordering.retained_views()
        ]

    def _close_npu_streams(self) -> None:
        for ordering in self._all_npu_orderings:
            ordering.close()
        self._all_npu_orderings.clear()
        self._npu_streams.clear()

    def _begin_close(self, timeout: float) -> list[Any]:
        self._closing = True
        with self._notify_cv:
            self._notify_cv.notify_all()
        with self._locked(timeout):
            _live_transports.add(self)
            return [*self._pending.values(), *self._sends]

    def _stop_poller(self, timeout: float) -> None:
        with self._poll_cv:
            self._poller_stopped = True
            self._poll_cv.notify()
            poller = self._poller
        if poller is None or poller is current_thread():
            return
        poller.join(max(timeout, 1.0))
        if poller.is_alive():
            raise TimeoutError("HIXL poller did not stop before close timed out")
        with self._poll_cv:
            self._poller = None

    def close(self, *, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._close_npu_streams()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        pending = self._begin_close(timeout)
        error: BaseException | None = None
        for work in pending:
            try:
                work.wait(timedelta(seconds=max(0.0, deadline - time.monotonic())) or timedelta(microseconds=1))
            except BaseException as failure:
                if not work.is_completed():
                    raise
                if error is None:
                    error = failure
        self._stop_poller(max(0.0, deadline - time.monotonic()))
        with self._locked(max(0.0, deadline - time.monotonic())):
            self._release_resources()
        if error is not None:
            raise error

    async def close_async(self, *, timeout: float | None = None) -> None:
        """Await outstanding DMA before synchronous native resource cleanup.

        Cancellation/timeout retains resources and rejects new submissions.
        Retry close after pending work completes. Native cleanup is not
        interruptible; peer access must already have been stopped externally.
        """
        if self._closed:
            return
        self._close_npu_streams()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        self._closing = True
        with self._notify_cv:
            self._notify_cv.notify_all()
        async with self._locked_async(deadline):
            pending = [*self._pending.values(), *self._sends]
        error: BaseException | None = None
        try:
            await wait_all(pending, timeout=max(0.0, deadline - time.monotonic()))
        except BaseException as failure:
            if isinstance(failure, asyncio.CancelledError) or any(
                not work.is_completed() for work in pending
            ):
                raise
            error = failure
        self._stop_poller(max(0.0, deadline - time.monotonic()))
        async with self._locked_async(deadline):
            self._release_resources()
        if error is not None:
            raise error

    def _release_resources(self) -> int:
        if self._closed:
            return 0
        self._notifier.shutdown(wait=False)
        engine = self._engine
        for peer in list(self._peers):
            if peer not in self._aborted:
                _check_status("disconnect", engine.disconnect(peer))
            self._peers.remove(peer)
        self._aborted.clear()
        self._failed.clear()
        self._peer_md.clear()
        for registration in list(self._registrations.values()):
            self._unregister(registration)
        # Dropping the engine finalizes it: ~HixlPy() calls Finalize() while it is still
        # initialized, and the binding is its only owner. This is what the upstream backends
        # do, neither of which has a shutdown call to make.
        self._engine = None
        self._requests.clear()
        self._pending.clear()
        self._closed = True
        _live_transports.discard(self)
        return 0
