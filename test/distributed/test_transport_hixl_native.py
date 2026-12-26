# Owner(s): ["oncall: distributed"]

import asyncio
import json
import multiprocessing
import os
import unittest
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from torch_npu.distributed._transport._compat import _missing_torch_transport


_missing = _missing_torch_transport()
if _missing is not None:
    _reason = f"HIXL tests require {_missing}; installed torch is {torch.__version__}"
    if __name__ == "__main__":
        print(f"{_reason}, skipping tests", file=sys.stderr)
        sys.exit(0)
    raise unittest.SkipTest(_reason)

from torch.distributed._transport import new_transport, wait_all
from torch.testing._internal.common_utils import run_tests, TestCase
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.common_utils import SkipIfNotGteCANNVersion
from torch_npu.distributed._transport.hixl import HIXLRemoteBuffer, HIXLTransport

from hixl_test_utils import requested_devices

# The version floor is 9.3.1 because the commercial 9.3.0 does not carry the metadata
# calls these links are built on and the release after it does; 9.3.1 is read as "the
# first release past 9.3.0", so it holds whatever that release is numbered, since
# versions only go up.


_NUMEL_F32 = 8 * 1024 * 1024
_NUMEL_U8 = 32 * 1024 * 1024


def _receive(connection):
    if not connection.poll(10):
        raise TimeoutError("peer did not send control-plane metadata")
    return connection.recv_bytes()


def _device_for_rank(rank):
    raw = os.environ.get("TORCH_TEST_HIXL_DEVICES", "").strip()
    if raw:
        devices = requested_devices(raw)
        return devices[rank % len(devices)]
    count = torch.npu.device_count()
    if rank == 0:
        return 0
    return 1 + (rank - 1) % (count - 1)


def _backend_options():
    protocol = os.environ.get("TORCH_TEST_HIXL_PROTOCOL", "roce:device").strip()
    options = {"BufferPool": "0:0"}
    if protocol:
        options["GlobalResourceConfig"] = json.dumps(
            {"comm_resource_config.protocol_desc": [protocol]}
        )
    return options


def _transport(rank, *, device=None, **kwargs):
    dev_idx = _device_for_rank(rank)
    torch.npu.set_device(dev_idx)
    return HIXLTransport(
        f"npu:{dev_idx}" if device is None else device,
        engine_name=f"engine-{rank}",
        backend_options=_backend_options(),
        **kwargs,
    )


def _open_transport(rank, timeout=5.0):
    dev_idx = _device_for_rank(rank)
    torch.npu.set_device(dev_idx)
    return (
        dev_idx,
        new_transport(
            "hixl",
            f"npu:{dev_idx}",
            backend_options=_backend_options(),
            timeout=timeout,
        ),
    )


def _npu_transfer_worker(rank, connection):
    dev_idx, transport = _open_transport(rank)
    device = f"npu:{dev_idx}"
    with transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection))
        source = torch.arange(_NUMEL_F32, dtype=torch.float32, device=device) + rank
        target = torch.zeros_like(source)
        other_target = torch.zeros_like(source)
        torch.npu.synchronize(dev_idx)
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        other_memory = transport.register_memory(other_target)
        for memory in (source_memory, target_memory, other_memory):
            connection.send_bytes(memory.to_remote_buffer().serialize())
        remote_source, remote_target, remote_other = (
            HIXLRemoteBuffer.deserialize(_receive(connection)) for _ in range(3)
        )
        work = transport.write(source_memory.to_view(), remote_target, async_op=True)
        other_work = transport.write(
            source_memory.to_view(), remote_other, async_op=True
        )
        asyncio.run(wait_all([work, other_work], timeout=5))
        connection.send_bytes(b"written")
        if _receive(connection) != b"written":
            raise AssertionError("unexpected control-plane message")
        torch.npu.synchronize(dev_idx)
        expected = (
            torch.arange(_NUMEL_F32, dtype=torch.float32, device=device) + 1 - rank
        )
        torch.testing.assert_close(target, expected)
        torch.testing.assert_close(other_target, target)
        asyncio.run(
            transport.read_async(
                target_memory.to_mutable_view(), remote_source, timeout=5
            )
        )
        torch.npu.synchronize(dev_idx)
        torch.testing.assert_close(target, expected)
        part = HIXLRemoteBuffer.deserialize(remote_source.slice(400, 800).serialize())
        transport.read(other_memory.to_mutable_view(0, 800), part)
        torch.npu.synchronize(dev_idx)
        torch.testing.assert_close(other_target[:200], target[100:300])
        connection.send_bytes(b"finished")
        if _receive(connection) != b"finished":
            raise AssertionError("unexpected control-plane message")
        for memory in (source_memory, target_memory, other_memory):
            transport.unregister_memory(memory)
        old_registrations = (source_memory._registration, target_memory._registration)
        source.add_(10)
        target.zero_()
        torch.npu.synchronize(dev_idx)
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        if any(
            memory._registration is old
            for memory, old in zip((source_memory, target_memory), old_registrations)
        ):
            raise AssertionError("unregistered allocation was reused")
        connection.send_bytes(target_memory.to_remote_buffer().serialize())
        remote_target = HIXLRemoteBuffer.deserialize(_receive(connection))
        transport.write(source_memory.to_view(), remote_target)
        connection.send_bytes(b"rewritten")
        if _receive(connection) != b"rewritten":
            raise AssertionError("unexpected control-plane message")
        torch.npu.synchronize(dev_idx)
        torch.testing.assert_close(
            target,
            torch.arange(_NUMEL_F32, dtype=torch.float32, device=device) + 11 - rank,
        )
        transport.unregister_memory(source_memory)
        transport.unregister_memory(target_memory)
    connection.close()


def _npu_multi_peer_worker(rank, connections):
    dev_idx, transport = _open_transport(rank)
    device = f"npu:{dev_idx}"
    with transport:
        tensor = torch.full((_NUMEL_F32,), float(rank), dtype=torch.float32, device=device)
        torch.npu.synchronize(dev_idx)
        memory = transport.register_memory(tensor)
        if rank == 0:
            urls = [_receive(connection) for connection in connections]
            for url in urls:
                transport.connect(url)
            remotes = [HIXLRemoteBuffer.deserialize(_receive(c)) for c in connections]
            targets = [
                torch.zeros(_NUMEL_F32, dtype=torch.float32, device=device)
                for _ in remotes
            ]
            torch.npu.synchronize(dev_idx)
            views = [transport.register_memory(t).to_mutable_view() for t in targets]
            for _ in range(2):
                works = [
                    transport.read(view, remote, async_op=True)
                    for view, remote in zip(views, remotes)
                ]
                for work in works:
                    work.wait()
                torch.npu.synchronize(dev_idx)
                for value, target in enumerate(targets, 1):
                    torch.testing.assert_close(
                        target, torch.full_like(target, float(value))
                    )
                    target.zero_()
                torch.npu.synchronize(dev_idx)
                # Reconnecting with the same bind() bytes is a no-op.
                transport.connect(urls[0])
        else:
            connections[0].send_bytes(transport.bind())
            connections[0].send_bytes(memory.to_remote_buffer().serialize())
        for connection in connections:
            connection.send_bytes(b"done")
            if _receive(connection) != b"done":
                raise AssertionError("unexpected control-plane message")
        transport.unregister_memory(memory)
    for connection in connections:
        connection.close()


def _passive_worker(rank, connection, operation):
    dev_idx, transport = _open_transport(rank)
    device = f"npu:{dev_idx}"
    with transport:
        expected = torch.arange(_NUMEL_F32, dtype=torch.int32, device=device)
        source_rank = 0 if operation == "write" else 1
        tensor = expected.clone() if rank == source_rank else torch.zeros_like(expected)
        torch.npu.synchronize(dev_idx)
        memory = transport.register_memory(tensor)
        if rank == 1:
            connection.send_bytes(transport.bind())
            connection.send_bytes(memory.to_remote_buffer().serialize())
            if _receive(connection) != b"done":
                raise AssertionError("unexpected control-plane message")
        else:
            transport.connect(_receive(connection))
            remote = HIXLRemoteBuffer.deserialize(_receive(connection))
            if operation == "write":
                transport.write(memory.to_view(), remote)
            else:
                transport.read(memory.to_mutable_view(), remote)
            connection.send_bytes(b"done")
        torch.npu.synchronize(dev_idx)
        torch.testing.assert_close(tensor, expected)
    connection.close()


def _npu_connect_rank_worker(rank, port):
    store = dist.TCPStore("127.0.0.1", port, is_master=False)
    dev_idx, transport = _open_transport(rank)
    device = f"npu:{dev_idx}"
    with transport:
        tensor = torch.full((_NUMEL_F32,), float(rank), dtype=torch.float32, device=device)
        torch.npu.synchronize(dev_idx)
        memory = transport.register_memory(tensor)
        if rank == 0:
            for peer in (1, 2):
                transport.connect_rank(
                    peer, store=store, rank=0, tag="hixl", timeout=10
                )
            for peer in (1, 2):
                remote = HIXLRemoteBuffer.deserialize(store.get(f"remote/{peer}"))
                target = torch.zeros(_NUMEL_F32, dtype=torch.float32, device=device)
                torch.npu.synchronize(dev_idx)
                view = transport.register_memory(target).to_mutable_view()
                transport.read(view, remote)
                torch.npu.synchronize(dev_idx)
                torch.testing.assert_close(
                    target, torch.full_like(target, float(peer))
                )
            store.set("done", "1")
        else:
            transport.connect_rank(0, store=store, rank=rank, tag="hixl", timeout=10)
            store.set(f"remote/{rank}", memory.to_remote_buffer().serialize())
            store.wait(["done"])


def _next_notifications(transport):
    notifications = transport.wait_notifications(timeout=10)
    if not notifications:
        raise AssertionError("timed out waiting for a notification")
    return notifications


def _notification_worker(rank, connection):
    dev_idx, transport = _open_transport(rank)
    device = f"npu:{dev_idx}"
    with transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection))
        data = torch.full((_NUMEL_U8,), rank + 1, dtype=torch.uint8, device=device)
        torch.npu.synchronize(dev_idx)
        memory = transport.register_memory(data)
        connection.send_bytes(memory.to_remote_buffer().serialize())
        remote = HIXLRemoteBuffer.deserialize(_receive(connection))
        if rank == 0:
            work = transport.write(
                memory.to_view(), remote, async_op=True, notification=b"written"
            )
            if _next_notifications(transport) != [(remote.peer_id, b"read")]:
                raise AssertionError("unexpected notification")
            work.wait()
            connection.send_bytes(b"done")
        else:
            if _next_notifications(transport) != [(remote.peer_id, b"written")]:
                raise AssertionError("unexpected notification")
            torch.npu.synchronize(dev_idx)
            torch.testing.assert_close(data, torch.ones_like(data))
            transport.send_notification(remote.peer_id, b"read").wait()
            _receive(connection)  # Stay open until the reply arrives.


def _native_worker(rank, connection):
    with _transport(rank, device="cpu", timeout=5) as transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection))
        source = (torch.arange(1024, dtype=torch.float32) + rank).pin_memory()
        target = torch.zeros_like(source, pin_memory=True)
        other_target = torch.zeros_like(source, pin_memory=True)
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        other_memory = transport.register_memory(other_target)
        for memory in (source_memory, target_memory, other_memory):
            connection.send_bytes(memory.to_remote_buffer().serialize())
        remote_source, remote_target, remote_other = (
            HIXLRemoteBuffer.deserialize(_receive(connection)) for _ in range(3)
        )
        work = transport.write(source_memory.to_view(), remote_target, async_op=True)
        other_work = transport.write(
            source_memory.to_view(), remote_other, async_op=True
        )
        asyncio.run(wait_all([work, other_work], timeout=5))
        connection.send_bytes(b"written")
        if _receive(connection) != b"written":
            raise AssertionError("unexpected control-plane message")
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 1 - rank
        )
        torch.testing.assert_close(other_target, target)
        asyncio.run(
            transport.read_async(
                target_memory.to_mutable_view(), remote_source, timeout=5
            )
        )
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 1 - rank
        )
        part = HIXLRemoteBuffer.deserialize(remote_source.slice(400, 800).serialize())
        transport.read(other_memory.to_mutable_view(0, 800), part)
        torch.testing.assert_close(other_target[:200], target[100:300])
        connection.send_bytes(b"finished")
        if _receive(connection) != b"finished":
            raise AssertionError("unexpected control-plane message")
        for memory in (source_memory, target_memory, other_memory):
            transport.unregister_memory(memory)
        old_registrations = (source_memory._registration, target_memory._registration)
        source.add_(10)
        target.zero_()
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        if any(
            memory._registration is old
            for memory, old in zip((source_memory, target_memory), old_registrations)
        ):
            raise AssertionError("unregistered allocation was reused")
        connection.send_bytes(target_memory.to_remote_buffer().serialize())
        remote_target = HIXLRemoteBuffer.deserialize(_receive(connection))
        transport.write(source_memory.to_view(), remote_target)
        connection.send_bytes(b"rewritten")
        if _receive(connection) != b"rewritten":
            raise AssertionError("unexpected control-plane message")
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 11 - rank
        )
        transport.unregister_memory(source_memory)
        transport.unregister_memory(target_memory)
        asyncio.run(transport.close_async(timeout=5))
    connection.close()


def _multi_peer_worker(rank, connections):
    with _transport(rank, device="cpu", timeout=5) as transport:
        tensor = torch.full((1024,), float(rank), pin_memory=True)
        memory = transport.register_memory(tensor)
        if rank == 0:
            urls = [_receive(connection) for connection in connections]
            for url in urls:
                transport.connect(url)
            remotes = [HIXLRemoteBuffer.deserialize(_receive(c)) for c in connections]
            targets = [torch.zeros(1024, pin_memory=True) for _ in remotes]
            views = [transport.register_memory(t).to_mutable_view() for t in targets]
            for _ in range(2):
                works = [
                    transport.read(view, remote, async_op=True)
                    for view, remote in zip(views, remotes)
                ]
                for work in works:
                    work.wait()
                for value, target in enumerate(targets, 1):
                    torch.testing.assert_close(target, torch.full_like(target, value))
                    target.zero_()
                # Reconnecting with the same bind() bytes is a no-op.
                transport.connect(urls[0])
        else:
            connections[0].send_bytes(transport.bind())
            connections[0].send_bytes(memory.to_remote_buffer().serialize())
        for connection in connections:
            connection.send_bytes(b"done")
            if _receive(connection) != b"done":
                raise AssertionError("unexpected control-plane message")
        transport.unregister_memory(memory)
        asyncio.run(transport.close_async(timeout=5))
    for connection in connections:
        connection.close()


def _connect_rank_worker(rank, port):
    store = dist.TCPStore("127.0.0.1", port, is_master=False)
    with _transport(rank, device="cpu", timeout=5) as transport:
        memory = transport.register_memory(torch.full((1024,), float(rank), pin_memory=True))
        if rank == 0:
            for peer in (1, 2):
                transport.connect_rank(
                    peer, store=store, rank=0, tag="hixl", timeout=10
                )
            for peer in (1, 2):
                remote = HIXLRemoteBuffer.deserialize(store.get(f"remote/{peer}"))
                target = torch.zeros(1024, pin_memory=True)
                view = transport.register_memory(target).to_mutable_view()
                transport.read(view, remote)
                torch.testing.assert_close(target, torch.full_like(target, peer))
            store.set("done", "1")
        else:
            transport.connect_rank(0, store=store, rank=rank, tag="hixl", timeout=10)
            store.set(f"remote/{rank}", memory.to_remote_buffer().serialize())
            store.wait(["done"])
        asyncio.run(transport.close_async(timeout=5))


def _run_worker(worker, *args):
    worker(*args)


class TestHIXLNative(TestCase):

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_two_process_npu_transfers(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _npu_transfer_worker, [(connection,) for connection in connections], connections
        )

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_passive_peer(self):
        for operation in ("read", "write"):
            with self.subTest(operation=operation):
                connections = multiprocessing.Pipe()
                self._spawn(
                    _passive_worker,
                    [(connection, operation) for connection in connections],
                    connections,
                )

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_two_process_notifications(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _notification_worker,
            [(connection,) for connection in connections],
            connections,
        )

    @skipIfUnsupportMultiNPU(3)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_three_process_npu_multi_peer(self):
        pipes = [multiprocessing.Pipe() for _ in range(2)]
        self._spawn(
            _npu_multi_peer_worker,
            [([first for first, _ in pipes],), ([pipes[0][1]],), ([pipes[1][1]],)],
            [connection for pipe in pipes for connection in pipe],
        )

    @skipIfUnsupportMultiNPU(3)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_three_process_npu_connect_rank(self):
        store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        self._spawn(_npu_connect_rank_worker, [(store.port,)] * 3, [])

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_two_process_cpu_transfers(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _native_worker, [(connection,) for connection in connections], connections
        )

    @skipIfUnsupportMultiNPU(3)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_three_process_cpu_multi_peer(self):
        pipes = [multiprocessing.Pipe() for _ in range(2)]
        self._spawn(
            _multi_peer_worker,
            [([first for first, _ in pipes],), ([pipes[0][1]],), ([pipes[1][1]],)],
            [connection for pipe in pipes for connection in pipe],
        )

    @skipIfUnsupportMultiNPU(3)
    @SkipIfNotGteCANNVersion("9.3.1")
    def test_three_process_cpu_connect_rank(self):
        store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        self._spawn(_connect_rank_worker, [(store.port,)] * 3, [])

    def _spawn(self, worker, args, connections):
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run_worker, args=(worker, rank, *rank_args))
            for rank, rank_args in enumerate(args)
        ]
        try:
            for process in processes:
                process.start()
            for connection in connections:
                connection.close()
            for process in processes:
                process.join(30)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                if process.pid is not None:
                    process.join(5)


if __name__ == "__main__":
    run_tests()
