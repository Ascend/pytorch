import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import gc
import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
import threading
import unittest
import sys
from unittest.mock import patch
import weakref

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

from torch.distributed._transport import _api, wait_all, Work
from torch.distributed._transport._api import Memory, MemoryView, MutableMemoryView, RemoteBuffer, Transport
from torch_npu.distributed._transport.hixl import HIXLRemoteBuffer, HIXLTransport
from torch_npu.distributed._transport.hixl import _transport

from torch.testing._internal.common_utils import run_tests

from hixl_test_utils import _Engine, _NotifyDesc, HIXLTestBase


class TestHIXLFoundation(HIXLTestBase):
    def test_backend_options(self):
        options = {"GlobalResourceConfig": '{"comm_resource_config.protocol_desc":["roce:device"]}'}
        transport = self.make_transport(backend_options=options)
        self.assertIsInstance(transport, Transport)
        self.assertTrue(transport.supported())
        self.assertFalse(transport.connected())
        self.assertEqual(transport.peer_id, transport._engine_name)
        self.assertEqual(transport._test_engine.options, {**options, "BufferPool": "0:0"})
        self.assertIsNot(transport._test_engine.options, options)
        options["AutoConnect"] = "1"
        self.assertNotIn("AutoConnect", transport._test_engine.options)
        auto_a = HIXLTransport()
        self.addCleanup(auto_a.close)
        auto_b = HIXLTransport(engine_name="")
        self.addCleanup(auto_b.close)
        self.assertRegex(auto_a.peer_id, r"^torch-[0-9a-f]{32}$")
        self.assertRegex(auto_b.peer_id, r"^torch-[0-9a-f]{32}$")
        self.assertEqual(auto_a._engine.name, auto_a.peer_id)
        self.assertNotEqual(auto_a.peer_id, auto_b.peer_id)

    def test_invalid_configuration_does_not_initialize(self):
        for kwargs in ({"timeout": -1}, {"timeout": float("inf")}, {"timeout": None},
                       {"device": "cuda"}, {"engine_name": 123},
                       {"backend_options": {"key": 1}}, {"backend_options": []}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                self.make_transport(**kwargs)
        self.assertEqual(_Engine.instances, [])

    def test_device_restriction_follows_the_accelerator(self):
        with patch.object(torch.accelerator, "current_accelerator", return_value=torch.device("xpu")):
            transport = self.make_transport(device="xpu")
            self.assertEqual(transport.device, torch.device("xpu"))
            with self.assertRaises(ValueError):
                self.make_transport(device="meta")

    def test_device_restriction_without_an_accelerator(self):
        with patch.object(torch.accelerator, "current_accelerator", return_value=None):
            with self.assertRaises(ValueError):
                self.make_transport(device="xpu")

    def test_initialize_failure_and_optional_dependency(self):
        _Engine.initialize_status = 103900
        with self.assertRaisesRegex(RuntimeError, "initialize.*103900"):
            self.make_transport()
        with patch.object(_transport, "_load_backend", side_effect=RuntimeError("package unavailable")):
            self.assertFalse(HIXLTransport.supported())
            with self.assertRaisesRegex(RuntimeError, "package unavailable"):
                self.make_transport()

    def test_register_exact_region_and_reuse(self):
        transport = self.make_transport(device="cpu")
        owner = torch.empty(1025, dtype=torch.uint8)
        tensor = owner[1:513]
        memory = transport.register_memory(tensor)
        alias = transport.register_memory(tensor.view_as(tensor))
        self.assertIsInstance(memory, Memory)
        self.assertIs(memory._registration, alias._registration)
        self.assertEqual(transport._test_engine.registered, [(tensor.data_ptr(), 512, 0)])
        self.assertIs(memory._registration.tensor, tensor)
        self.assertEqual(memory._registration.storage.data_ptr(), owner.untyped_storage().data_ptr())

    def test_input_validation_and_native_registration_failure(self):
        transport = self.make_transport()
        for tensor in (object(), torch.empty(0), torch.empty(3, 4).t(), torch.empty(2, device="meta")):
            with self.subTest(tensor=type(tensor)), self.assertRaises((TypeError, ValueError)):
                transport.register_memory(tensor)
        self.assertEqual(transport._test_engine.registered, [])
        transport._test_engine.register_status = 503900
        with self.assertRaisesRegex(RuntimeError, "register_mem.*503900"):
            transport.register_memory(torch.empty(16))
        self.assertEqual(transport._registrations, {})

    def test_views_use_bytes_and_validate_ranges(self):
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(16, dtype=torch.float32))
        view = memory.to_view(1, 31)
        writable = memory.to_mutable_view(2, 10)
        self.assertIsInstance(view, MemoryView)
        self.assertIsInstance(writable, MutableMemoryView)
        self.assertTrue(writable[1:3].writable)
        self.assertEqual((view[2:5]._offset, view[2:5].size()), (3, 3))
        self.assertEqual(memory.to_view(64, 0).size(), 0)
        for offset, length in ((-1, 1), (65, 0), (63, 2), (0, -1)):
            with self.subTest(offset=offset, length=length), self.assertRaises(ValueError):
                memory.to_view(offset, length)
        with self.assertRaisesRegex(ValueError, "step"):
            view[::2]
        self.assertEqual(len(transport._test_engine.registered), 1)

    def test_unregister_invalidates_aliases_and_views(self):
        transport = self.make_transport()
        tensor = torch.empty(8)
        first, second = transport.register_memory(tensor), transport.register_memory(tensor)
        transport.unregister_memory(second)
        transport.unregister_memory(first)
        self.assertEqual(transport._test_engine.deregistered, [1])
        for operation in (first.to_view, second.to_mutable_view, first.to_remote_buffer):
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                operation()
        fresh = transport.register_memory(tensor)
        self.assertIsNot(fresh._registration, first._registration)

    def test_slice_unregistered_view(self):
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(8))
        view = memory.to_view()
        transport.unregister_memory(memory)
        for operation in (lambda: view.slice(), lambda: view.slice(1), lambda: view[1:]):
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                operation()

    def test_unregister_failure_can_be_retried(self):
        transport = self.make_transport()
        tensor = torch.empty(8)
        first, second = transport.register_memory(tensor), transport.register_memory(tensor)
        transport._test_engine.deregister_status = 503900
        with self.assertRaisesRegex(RuntimeError, "deregister_mem.*503900"):
            transport.unregister_memory(second)
        self.assertTrue(first._registration.active)
        transport._test_engine.deregister_status = 0
        transport.unregister_memory(second)
        transport.unregister_memory(first)
        self.assertEqual(transport._test_engine.deregistered, [1])

    def test_unregister_rejects_pending_dma(self):
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(8))
        transport._pending[1] = SimpleNamespace(_views=(memory.to_view(),),
                                                is_completed=lambda: False)
        with self.assertRaisesRegex(RuntimeError, "pending transfers"):
            transport.unregister_memory(memory)
        self.assertEqual(transport._test_engine.deregistered, [])
        transport._pending.clear()
        transport.unregister_memory(memory)

    def test_registrations_outlive_last_outgoing_work(self):
        transport = self.make_transport()
        tensor = torch.empty(8)
        tensor_ref = weakref.ref(tensor)
        memory = transport.register_memory(tensor)
        del tensor
        gc.collect()
        self.assertIsNotNone(tensor_ref())
        self.assertIn(transport, _transport._live_transports)
        transport.unregister_memory(memory)
        del memory
        gc.collect()
        self.assertIsNone(tensor_ref())
        self.assertNotIn(transport, _transport._live_transports)

    def test_remote_descriptor_roundtrip_and_validation(self):
        remote = HIXLRemoteBuffer("peer", 1024, 64, 1, "DEVICE", b"opaque\x00md")
        self.assertIsInstance(remote, RemoteBuffer)
        transport = self.make_transport()
        for deserialize in (HIXLRemoteBuffer.deserialize, transport.deserialize_remote_buffer):
            with self.subTest(api=deserialize.__qualname__):
                self.assertEqual(deserialize(remote.serialize()), remote)
                for field, value in (("address", -1), ("length", True)):
                    wire = json.loads(remote.serialize())
                    wire["fields"][field] = value
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        deserialize(json.dumps(wire).encode())
                wire = json.loads(remote.serialize())
                wire["backend"] = "nixl"
                with self.assertRaisesRegex(ValueError, "different backend"):
                    deserialize(json.dumps(wire).encode())

    def test_remote_slice_ranges(self):
        remote = HIXLRemoteBuffer("peer", 1024, 64, 1, "DEVICE", b"opaque\x00md")
        sliced = remote[1:17][2:8]
        self.assertEqual((sliced.address, sliced.length, sliced.metadata), (1027, 6, remote.metadata))
        self.assertEqual((remote.slice(2, 4).slice(1, 2).address, remote.slice(64).length), (1027, 0))
        self.assertEqual(remote[-16:].metadata, remote.metadata)

    def test_native_metadata_roundtrip_and_multiple_peers(self):
        transport = self.make_transport()
        self.assertEqual(transport.bind(), b'{"engine_name":"127.0.0.1:19999"}')
        self.assertEqual(transport.connect(b'{"engine_name":"peer1"}'), 0)
        self.assertEqual(transport.connect(b'{"engine_name":"peer2"}'), 0)
        self.assertTrue(transport.connected())
        self.assertEqual(transport._peers, {"peer1", "peer2"})
        tensor = torch.empty(8)
        memory = transport.register_memory(tensor)
        remote = memory.to_remote_buffer()
        self.assertEqual(remote.metadata, transport.bind())
        self.assertEqual(HIXLRemoteBuffer.deserialize(remote.serialize()), remote)
        transport.unregister_memory(memory)
        self.assertIn(transport, _transport._live_transports)
        transport.close()
        self.assertFalse(transport.connected())
        self.assertEqual(transport._peers, set())

    def test_rejects_invalid_inputs_and_cleans_up(self):
        transport = self.make_transport()
        tensor = torch.empty(16)
        memory = transport.register_memory(tensor)
        remote = HIXLRemoteBuffer("peer", 1024, 64, 0, "HOST", b"md")
        with self.assertRaisesRegex(ValueError, "connected peer"):
            transport._check_transfer(memory.to_view(), remote, mutable=False)
        transport._peers.add("peer")
        transport._check_transfer(memory.to_mutable_view(), remote, mutable=True)
        with self.assertRaises(TypeError):
            transport._check_transfer(memory.to_view(), remote, mutable=True)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            transport._check_transfer(memory.to_view(), remote[:4], mutable=False)
        for memory_type in ("FILE", "OBJ", "BLOCK", ""):
            forged = replace(remote, memory_type=memory_type)
            with self.assertRaisesRegex(ValueError, "unsupported remote memory type"):
                transport._check_transfer(memory.to_view(), forged, mutable=False)
        tensor.resize_(8)
        with self.assertRaisesRegex(RuntimeError, "resized"):
            transport._check_transfer(memory.to_view(), remote, mutable=False)

    def test_close_failure_preserves_registration_and_can_retry(self):
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(8))
        transport._test_engine.deregister_status = 503900
        with self.assertRaises(RuntimeError):
            transport.close()
        self.assertTrue(memory._registration.active)
        self.assertIsNotNone(transport._engine)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            transport.register_memory(torch.empty(8))
        transport._test_engine.deregister_status = 0
        engine = transport._engine
        transport.close()
        transport.close()
        self.assertIsNone(transport._engine)
        self.assertEqual(engine.finalized, 0)
        self.assertFalse(memory._registration.active)

    def test_work_caches_consumed_terminal_and_reuses_local_value(self):
        transport, memory, remote = self.transfer_inputs()
        work = transport.read(memory.to_mutable_view(1, 257), remote.slice(3, 257), async_op=True)
        args = transport._test_engine.submit_args
        self.assertEqual(args, ('peer', 'READ', [(memory._registration.address + 1, 4099, 257)]))
        self.assertTrue(work.wait())
        self.assertTrue(work.is_completed())
        self.assertEqual(work.get_future().wait(), [])
        self.assertEqual(transport._test_engine.queries, 1)
        self.assertFalse(transport._pending)

    def test_close_drains_pending_work(self):
        transport, memory, remote = self.transfer_inputs()
        work = transport.write(memory.to_view(), remote, async_op=True)
        transport.close()
        self.assertTrue(work.is_completed())
        self.assertFalse(memory._registration.active)
        self.assertEqual(transport._test_engine.queries, 1)

    def test_operation_timeout(self):
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'WAITING'
        work = transport.write(memory.to_view(), remote, async_op=True)
        with self.assertRaises(TimeoutError):
            work.wait(timedelta(milliseconds=1))
        with self.assertRaises(TimeoutError):
            transport.close(timeout=0.001)
        transport._test_engine.request_state = 'COMPLETED'
        transport.close()
        self.assertTrue(work.wait())

    def test_query_error_leaves_the_link_up_and_the_peer_usable(self):
        """A failed transfer settles its Work and nothing else, as upstream does."""
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'WAITING'
        work = transport.write(memory.to_view(), remote, async_op=True)
        transport._test_engine.query_status = 103900
        with self.assertRaisesRegex(RuntimeError, '103900'):
            work.wait(timedelta(seconds=30))
        self.assertEqual(transport._test_engine.disconnects, [])
        self.assertIn(remote.peer_id, transport._failed)
        self.assertTrue(memory._registration.active)
        transport._test_engine.query_status = 0
        transport._test_engine.request_state = 'COMPLETED'
        self.assertEqual(transport.write(memory.to_view(), remote), 0)
        self.assertEqual(transport._test_engine.disconnects, [])

    def test_releasing_memory_drops_the_links_that_failed(self):
        """HIXL deregisters after Disconnect, so the release path is where it happens."""
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'FAILED'
        work = transport.write(memory.to_view(), remote, async_op=True)
        with self.assertRaisesRegex(RuntimeError, 'HIXL transfer failed'):
            work.wait(timedelta(seconds=30))
        self.assertEqual(transport._test_engine.disconnects, [])
        transport.unregister_memory(memory)
        self.assertEqual(transport._test_engine.disconnects, [remote.peer_id])
        self.assertEqual(transport._test_engine.deregistered, [memory._registration.handle])
        self.assertEqual(transport._failed, set())
        transport.close()
        self.assertTrue(transport._closed)

    def test_failed_abort_retains_memory(self):
        """Without a proven quiesce the memory stays registered rather than going anyway."""
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'FAILED'
        transport._test_engine.disconnect_status = 103900
        work = transport.write(memory.to_view(), remote, async_op=True)
        with self.assertRaisesRegex(RuntimeError, 'HIXL transfer failed'):
            work.wait(timedelta(seconds=30))
        with self.assertRaisesRegex(RuntimeError, 'cannot quiesce'):
            transport.unregister_memory(memory)
        self.assertEqual(transport._test_engine.deregistered, [])
        self.assertTrue(memory._registration.active)
        self.assertIn(remote.peer_id, transport._failed)
        self.assertIsNotNone(transport._engine)
        transport._test_engine.disconnect_status = 0

    def test_notification_survives_an_aborted_link(self):
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'FAILED'
        work = transport.write(memory.to_view(), remote, async_op=True)
        with self.assertRaisesRegex(RuntimeError, 'HIXL transfer failed'):
            work.wait(timedelta(seconds=30))
        # Releasing the memory is what drops the link.
        transport.unregister_memory(memory)
        self.assertIn(remote.peer_id, transport._aborted)
        # Notifications carry no metadata, so the transport rebuilds the link.
        self.assertTrue(transport.send_notification(remote.peer_id, b'ping').wait())
        self.assertNotIn(remote.peer_id, transport._aborted)

    def test_every_non_completed_terminal_state_records_the_peer(self):
        for state in ("FAILED", "TIMEOUT"):
            with self.subTest(state=state):
                transport, memory, remote = self.transfer_inputs()
                transport._test_engine.request_state = state
                work = transport.write(memory.to_view(), remote, async_op=True)
                with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed"):
                    work.wait(timedelta(seconds=30))
                self.assertEqual(transport._test_engine.disconnects, [])
                self.assertIn(remote.peer_id, transport._failed)
                self.assertEqual(transport._pending, {})
                self.assertEqual(transport._requests, {})

    def test_reused_handle_keeps_the_new_request(self):
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'WAITING'
        first = transport.write(memory.to_view(), remote, async_op=True)
        handle, = transport._requests
        resubmitted = threading.Event()
        real_query = transport._test_engine.get_transfer_status

        def query(request):
            if request == handle and not resubmitted.is_set():
                transport._test_engine.next_request -= 1
                second_work.append(
                    transport.write(memory.to_view(), remote, async_op=True))
                resubmitted.set()
                return 0, 'COMPLETED'
            return real_query(request)

        second_work = []
        with patch.object(transport._engine, 'get_transfer_status', query):
            self.assertTrue(resubmitted.wait(30))
            self.assertTrue(first.wait(timedelta(seconds=30)))
            second, = second_work
            self.assertEqual(list(transport._requests), [handle])
            self.assertIs(transport._requests[handle][0], second._future)
            self.assertFalse(second.is_completed())
        transport._test_engine.request_state = 'COMPLETED'
        self.assertTrue(second.wait(timedelta(seconds=30)))
        self.assertEqual(transport._requests, {})

    def test_distinct_handles_for_overlapping_requests(self):
        transport, memory, remote = self.transfer_inputs()
        transport._test_engine.request_state = 'WAITING'
        one = transport.write(memory.to_view(), remote, async_op=True)
        two = transport.write(memory.to_view(), remote, async_op=True)
        self.assertEqual(len(transport._requests), 2)
        self.assertEqual(len(transport._pending), 2)
        self.assertFalse(one.is_completed())
        self.assertFalse(two.is_completed())
        transport._test_engine.request_state = 'COMPLETED'
        self.assertTrue(two.wait())
        self.assertTrue(one.wait())
        self.assertFalse(transport._pending)

    def test_connects_multiple_peers(self):
        transport, memory, remote = self.transfer_inputs()
        transport.connect(b'{"engine_name":"other"}')
        other = HIXLRemoteBuffer("other", 8192, 512, 0, "HOST", b'{"engine_name":"other"}')
        transport._test_engine.request_state = 'WAITING'
        first = transport.write(memory.to_view(), remote, async_op=True)
        second = transport.write(memory.to_view(), other, async_op=True)
        self.assertEqual(len(transport._pending), 2)
        self.assertFalse(first.is_completed())
        self.assertFalse(second.is_completed())
        transport._test_engine.request_state = 'COMPLETED'
        self.assertTrue(first.wait())
        self.assertTrue(second.wait())
        self.assertEqual(transport._peers, {"peer", "other"})
        self.assertTrue(transport.connected())
        self.assertEqual(transport.connect(b'{"engine_name":"other"}'), 0)
        self.assertEqual(transport._peers, {"peer", "other"})
        third = HIXLRemoteBuffer("third", 8192, 512, 0, "HOST", b'{"engine_name":"third"}')
        with self.assertRaisesRegex(ValueError, "connected peer"):
            transport.write(memory.to_view(), third)
        self.assertFalse(transport._pending)

    def test_async_transfer_yields_the_event_loop_while_waiting_for_the_lock(self):
        transport, memory, remote = self.transfer_inputs()
        transport._operation_lock.acquire()
        progressed = []

        async def run():
            async def competitor():
                for _ in range(3):
                    progressed.append(1)
                    await asyncio.sleep(0)
                transport._operation_lock.release()

            await asyncio.gather(
                transport.write_async(memory.to_view(), remote, timeout=5),
                competitor(),
            )

        asyncio.run(run())
        self.assertEqual(len(progressed), 3)
        self.assertFalse(transport._pending)

    def test_future_progress_and_callback_reentrancy(self):
        transport, memory, remote = self.transfer_inputs()
        work = transport.read(memory.to_mutable_view(), remote, async_op=True)
        transport._test_engine.request_state = 'WAITING'

        async def run():
            future = work.get_future()
            future.add_done_callback(lambda _: self.assertTrue(work.is_completed()))
            transport._test_engine.request_state = 'COMPLETED'
            from torch.distributed._transport._work import wait_all
            await wait_all([work], timeout=1)
            self.assertEqual(future.wait(), [])
        asyncio.run(run())

    def test_invalid_peer_metadata_does_not_submit(self):
        transport, memory, remote = self.transfer_inputs()
        bad = HIXLRemoteBuffer('peer', 4096, 512, 0, 'HOST', b'{"engine_name":"other"}')
        with (
            patch.object(transport._engine, 'transfer_async') as native,
            patch.object(transport._engine, 'disconnect', return_value=0) as disconnect,
        ):
            with self.assertRaisesRegex(ValueError, 'different peer'):
                transport.write(memory.to_view(), bad)
            native.assert_not_called()
            disconnect.assert_called_once_with('other')
        self.assertNotIn('other', transport._peers)
        self.assertFalse(transport._closing)

    def test_mismatched_peer_cleanup_failure_is_retryable(self):
        transport, memory, remote = self.transfer_inputs()
        wrong = HIXLRemoteBuffer('peer', 4096, 512, 0, 'HOST', b'{"engine_name":"unexpected"}')
        with patch.object(transport._engine, 'disconnect', return_value=503900):
            with self.assertRaisesRegex(RuntimeError, 'disconnect.*503900'):
                transport.write(memory.to_view(), wrong)
        self.assertIn('unexpected', transport._peers)
        self.assertIn(transport, _transport._live_transports)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            transport.bind()
        transport.close()
        self.assertFalse(transport._peers)
        self.assertNotIn(transport, _transport._live_transports)

    def test_empty_view_and_replaced_storage(self):
        transport, memory, remote = self.transfer_inputs()
        with patch.object(transport._engine, 'transfer_async') as native:
            self.assertEqual(transport.write(memory.to_view(512, 0), remote.slice(512, 0)), 0)
            native.assert_not_called()

    def test_close_releases_the_engine_without_calling_finalize(self):
        """Closing drops the engine, as the upstream backends do.

        ~HixlPy() finalizes while the engine is still initialized and the binding owns it
        outright, so releasing the reference is the whole teardown. Calling finalize here
        as well would be a second teardown path that upstream has no equivalent for.
        """
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(8))
        engine = transport._engine
        reference = weakref.ref(engine)
        transport.close()
        self.assertIsNone(transport._engine)
        self.assertEqual(engine.finalized, 0)
        self.assertEqual(engine.deregistered, [memory._registration.handle])
        self.assertEqual(engine.active_registrations, {})
        self.assertNotIn(transport, _transport._live_transports)

    def test_supported(self):
        with patch.object(_transport, "_load_backend", return_value=SimpleNamespace(Hixl=object)):
            self.assertTrue(HIXLTransport.supported())
        with patch.object(_transport, "_load_backend", return_value=SimpleNamespace()):
            self.assertFalse(HIXLTransport.supported())
        with patch.object(_transport, "_load_backend", side_effect=RuntimeError("missing")):
            self.assertFalse(HIXLTransport.supported())

    def test_slice_boundaries_and_readonly_protocol(self):
        transport = self.make_transport()
        memory = transport.register_memory(torch.empty(16, dtype=torch.float32))
        readonly, writable = memory.to_view(), memory.to_mutable_view()
        self.assertNotIsInstance(readonly, MutableMemoryView)
        remote = HIXLRemoteBuffer("peer", 1024, 64, 0, "HOST", b"opaque")
        for obj in (readonly, writable, remote):
            with self.subTest(kind=type(obj).__name__):
                tail = obj[-16:]
                self.assertEqual(tail.length if isinstance(tail, HIXLRemoteBuffer) else tail.size(), 16)
                clipped = obj[60:100]
                self.assertEqual(clipped.length if isinstance(clipped, HIXLRemoteBuffer) else clipped.size(), 4)
                empty = obj[40:20]
                self.assertEqual(empty.length if isinstance(empty, HIXLRemoteBuffer) else empty.size(), 0)
                for offset, length in ((65, None), (-1, None), (32, 33), (0, -1)):
                    with self.assertRaises(ValueError):
                        obj.slice(offset, length)
                with self.assertRaises(TypeError):
                    obj.slice(0.5)
                with self.assertRaises(TypeError):
                    obj[0]
                with self.assertRaises(ValueError):
                    obj[::2]
        self.assertIsInstance(writable[-16:][1:4], MutableMemoryView)
        self.assertEqual((remote.slice(2, 4).slice(1, 2).address, remote.slice(64).length), (1027, 0))
        self.assertEqual(remote[-16:].metadata, remote.metadata)
        self.assertEqual(len(transport._test_engine.registered), 1)

    def test_unregister_lock_timeout(self):
        transport = self.make_transport()
        tensor = torch.empty(16)
        memory = transport.register_memory(tensor)
        acquired, release = threading.Event(), threading.Event()

        def hold_lock():
            with transport._operation_lock:
                acquired.set()
                release.wait(5)
        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(acquired.wait(5))
            for operation in (lambda: transport.register_memory(tensor, timeout=0.001),
                              lambda: transport.unregister_memory(memory, timeout=0.001),
                              lambda: transport.close(timeout=0.001)):
                with self.assertRaises(TimeoutError):
                    operation()
            self.assertTrue(memory._registration.active)
            self.assertTrue(transport._closing)
            self.assertEqual(transport._test_engine.deregistered, [])
            self.assertIsNotNone(transport._engine)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        transport.close()
        self.assertTrue(transport._closed)
        self.assertFalse(memory._registration.active)

    def test_invalid_timeout(self):
        transport = self.make_transport()
        tensor = torch.empty(16)
        memory = transport.register_memory(tensor)
        for timeout in (-1, float("nan"), float("inf")):
            operations = (lambda: self.make_transport(timeout=timeout),
                          lambda: transport.bind(timeout=timeout),
                          lambda: transport.register_memory(tensor, timeout=timeout),
                          lambda: transport.unregister_memory(memory, timeout=timeout),
                          lambda: transport.close(timeout=timeout))
            for operation in operations:
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    operation()
        self.assertEqual(len(_Engine.instances), 1)
        self.assertEqual(len(transport._test_engine.registered), 1)
        self.assertTrue(memory._registration.active)
        self.assertFalse(transport._closing)
        self.assertEqual(transport._test_engine.deregistered, [])

    def test_unregister_validates_owner(self):
        transport, other = self.make_transport(), self.make_transport()
        memory = transport.register_memory(torch.empty(16))
        for invalid in (None, object(), torch.empty(16)):
            with self.assertRaises(TypeError):
                transport.unregister_memory(invalid)
        with self.assertRaisesRegex(TypeError, "this transport"):
            other.unregister_memory(memory)
        self.assertEqual(other._test_engine.deregistered, [])
        transport.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            transport.unregister_memory(memory)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            memory.to_view()

    def test_descriptor_rejects_invalid_wire_data(self):
        remote = HIXLRemoteBuffer("peer\u2603", 2**64 - 1, 64, 0, "HOST", b"\x00\xffdata")
        self.assertEqual(HIXLRemoteBuffer.deserialize(remote.serialize()), remote)
        wire = json.loads(remote.serialize())
        invalid = [b"not json", b"\xff", b"[]", b'{"version":1,"version":1}']
        for name, value in (("version", 2), ("version", True), ("backend", "nixl")):
            changed = dict(wire, **{name: value})
            invalid.append(json.dumps(changed).encode())
        for name, value in (("metadata", "!"), ("length", True), ("device_id", -1), ("address", "1")):
            changed = dict(wire, fields=dict(wire["fields"], **{name: value}))
            invalid.append(json.dumps(changed).encode())
        invalid.append(json.dumps(dict(wire, fields={})).encode())
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                HIXLRemoteBuffer.deserialize(data)
        with self.assertRaises(TypeError):
            HIXLRemoteBuffer.deserialize("not bytes")

    def test_native_cleanup_failure_can_be_retried(self):
        transport = self.make_transport()
        first = transport.register_memory(torch.empty(8))
        second = transport.register_memory(torch.empty(16))
        original = transport._test_engine.deregister_mem
        calls = 0

        def fail_second(handle):
            nonlocal calls
            calls += 1
            if calls == 2 and handle == second._registration.handle:
                return 503900
            return original(handle)
        with patch.object(transport._engine, "deregister_mem", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "deregister_mem.*503900"):
                transport.close()
            self.assertFalse(first._registration.active)
            self.assertTrue(second._registration.active)
            self.assertEqual(len(transport._test_engine.active_registrations), 1)
            self.assertIsNotNone(transport._engine)
            engine = transport._engine
            transport.close()
        self.assertIsNone(transport._engine)
        self.assertEqual(engine.active_registrations, {})
        self.assertEqual(engine.deregistered, [1, 2])
        self.assertEqual(engine.finalized, 0)
        self.assertEqual(calls, 3)

    def test_refreshes_metadata_after_connect(self):
        transport, memory, remote = self.transfer_inputs()
        for operation, buffer in (("write", memory.to_view()),
                                  ("read", memory.to_mutable_view())):
            with self.subTest(operation=operation):
                transport._test_engine.imported = None
                self.assertEqual(getattr(transport, operation)(buffer, remote), 0)
                self.assertEqual(transport._test_engine.imported, remote.metadata.decode("utf-8"))
        transport._test_engine.imported = None
        with patch.object(transport._engine, "transfer_async") as native:
            self.assertEqual(transport.write(memory.to_view(512, 0), remote.slice(512, 0)), 0)
            native.assert_not_called()
        self.assertIsNone(transport._test_engine.imported)

    def test_changed_remote_metadata_rebuilds_handle(self):
        transport, memory, remote = self.transfer_inputs()
        refreshed = HIXLRemoteBuffer(remote.engine_name, remote.address, remote.length,
                                     remote.device_id, remote.memory_type,
                                     b'{"engine_name":"peer","generation":2}')
        self.assertNotEqual(refreshed.metadata, remote.metadata)
        self.assertEqual(transport.write(memory.to_view(), refreshed), 0)
        self.assertEqual(transport._test_engine.imported, refreshed.metadata.decode("utf-8"))

    def test_peer_validation(self):
        transport, memory, remote = self.transfer_inputs()
        with patch.object(transport._engine, "import_remote_md", return_value=(0, "someone-else")):
            with self.assertRaisesRegex(ValueError, "different peer"):
                transport.write(memory.to_view(), remote)
        self.assertFalse(transport._closing)
        self.assertEqual(transport._pending, {})
        transport.register_memory(torch.empty(8))
        transport.close()
        self.assertTrue(transport._closed)

    def test_device_context_is_set_once_at_initialize(self):
        entered = []
        caller = threading.get_ident()

        @contextmanager
        def tracking(index):
            entered.append((index, threading.get_ident(), threading.current_thread().name))
            yield

        with patch.object(_transport, "_device_context", side_effect=tracking):
            transport = HIXLTransport(engine_name="127.0.0.1:19998")
            self.addCleanup(transport.close)
            memory = transport.register_memory(torch.empty(8))
            transport.bind()
            transport.connect(b'{"engine_name":"peer"}')
            remote = HIXLRemoteBuffer("peer", 4096, 32, 0, "HOST", b'{"engine_name":"peer"}')
            self.assertEqual(transport.write(memory.to_view(), remote), 0)
        # HIXL creates its own aclrt context at Initialize and restores it on
        # every API entry, so only engine construction needs the device set.
        self.assertEqual(len(entered), 1)
        self.assertEqual({index for index, _, _ in entered}, {0})
        self.assertEqual([ident for _, ident, _ in entered], [caller])

    def test_subview_submits_base_address_plus_offset(self):
        transport, memory, remote = self.transfer_inputs()
        base = memory._registration.address
        before = list(transport._test_engine.registered)
        self.assertEqual(transport.write(memory.to_view(16, 32), remote.slice(64, 32)), 0)
        self.assertEqual(transport._test_engine.registered, before)
        peer, operation, descriptors = transport._test_engine.submit_args
        self.assertEqual((peer, operation), ("peer", "WRITE"))
        self.assertEqual(descriptors, [(base + 16, remote.address + 64, 32)])

    def test_raw_tensors_are_not_implicitly_registered(self):
        transport, memory, remote = self.transfer_inputs()
        tensor = torch.empty(32, dtype=torch.uint8)
        before = list(transport._test_engine.registered)
        for operation, buffer in (("write", tensor), ("read", tensor),
                                  ("read", memory.to_view())):
            with self.subTest(operation=operation, buffer=type(buffer).__name__):
                with self.assertRaises(TypeError):
                    getattr(transport, operation)(buffer, remote)
        self.assertEqual(transport._test_engine.registered, before)
        self.assertEqual(transport._pending, {})

    def test_public_factory_creates_hixl_transport(self):
        from importlib.metadata import EntryPoint
        from torch.distributed._transport import _registry, available_transports, new_transport

        ep = EntryPoint(
            name="hixl",
            value="torch_npu.distributed._transport.hixl:HIXLTransport",
            group="torch.distributed.transports",
        )
        with (
            patch.dict(_registry._registered_transports, {}, clear=True),
            patch.object(_registry, "_iter_entry_points", side_effect=lambda: iter([ep])),
        ):
            self.assertIn("hixl", available_transports())
            transport = new_transport("hixl", "cpu", engine_name="factory-peer")
            self.addCleanup(transport.close)
            self.assertIsInstance(transport, HIXLTransport)
            self.assertEqual(transport.peer_id, "factory-peer")

    def test_transport_conformance(self):
        first, second = self.make_transport_pair()
        source = torch.arange(4096, dtype=torch.int32)
        destination = torch.zeros_like(source)
        source_memory = first.register_memory(source)
        destination_memory = second.register_memory(destination)
        descriptor = destination_memory.to_remote_buffer()
        remote = first.deserialize_remote_buffer(descriptor.serialize())
        self.assertEqual(remote, descriptor)
        with self.assertRaises(ValueError):
            first.deserialize_remote_buffer(b"not a descriptor")
        with self.assertRaises(TypeError):
            first.deserialize_remote_buffer(cast(Any, "not bytes"))
        self.assertIsInstance(source_memory.to_view(), MemoryView)
        self.assertNotIsInstance(source_memory.to_view(), MutableMemoryView)
        self.assertIsInstance(destination_memory.to_mutable_view(), MutableMemoryView)
        self.assertTrue(destination_memory.to_mutable_view().writable)
        self.assertEqual(source_memory.to_view().size(), source.nbytes)
        self.assertEqual(destination_memory.to_mutable_view(16, 32).size(), 32)
        self.assertEqual(first.write(source_memory.to_view(), remote), 0)
        self.assertEqual(destination, source)
        read_target = torch.zeros_like(source)
        read_memory = first.register_memory(read_target)
        self.assertEqual(first.read(read_memory.to_mutable_view(), destination_memory.to_remote_buffer()), 0)
        self.assertEqual(read_target, source)

    def test_transport_partial_view_and_registration_reuse(self):
        first, second = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        destination = torch.zeros(16, dtype=torch.uint8)
        source_memory = first.register_memory(source)
        destination_memory = second.register_memory(destination)
        self.assertEqual(source_memory.to_remote_buffer(), first.register_memory(source).to_remote_buffer())
        self.assertEqual(first.write(source_memory.to_view(16, 16), destination_memory.to_remote_buffer()), 0)
        self.assertEqual(destination, source[16:32])
        with self.assertRaises(ValueError):
            source_memory.to_view(source.nbytes + 1)

    def test_transport_slice(self):
        first, second = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        read_target = torch.zeros(16, dtype=torch.uint8)
        source_memory = first.register_memory(source)
        read_memory = first.register_memory(read_target)
        descriptor = second.register_memory(destination).to_remote_buffer()
        remote = first.deserialize_remote_buffer(descriptor.serialize())
        part = remote.slice(16, 16)
        part = first.deserialize_remote_buffer(part.serialize())
        self.assertEqual(part.serialize(), remote[16:32].serialize())
        self.assertEqual(part.serialize(), remote[-48:-32].serialize())

        first.write(source_memory.to_view()[8:24], part)
        self.assertEqual(destination[16:32], source[8:24])
        self.assertEqual(destination[:16].count_nonzero().item(), 0)
        self.assertEqual(destination[32:].count_nonzero().item(), 0)
        view = read_memory.to_mutable_view()[8:]
        self.assertIsInstance(view, MutableMemoryView)
        self.assertNotIsInstance(source_memory.to_view()[8:], MutableMemoryView)
        first.read(view.slice(0, 4), part.slice(4)[:4])
        self.assertEqual(read_target[8:12], source[12:16])
        self.assertEqual(read_target[:8].count_nonzero().item(), 0)
        self.assertEqual(read_target[12:].count_nonzero().item(), 0)
        self.assertEqual(part[4:100].serialize(), part.slice(4).serialize())
        self.assertEqual(source_memory.to_view()[60:100].size(), 4)
        self.assertEqual(source_memory.to_view()[40:20].size(), 0)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            first.write(source_memory.to_view(0, 17), part)
        for sliceable, size in ((part, 16), (source_memory.to_view(0, 16), 16)):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                sliceable.slice(8, 9)
            for offset in (size + 1, -1):
                with self.assertRaisesRegex(ValueError, "outside"):
                    sliceable.slice(offset)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                sliceable.slice(0, -1)
            with self.assertRaisesRegex(ValueError, "step"):
                sliceable[::2]
            with self.assertRaisesRegex(TypeError, "expected a slice"):
                sliceable[0]

    def test_transport_async_work(self):
        first, second = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        read_target = torch.zeros_like(source)
        source_memory = first.register_memory(source)
        destination_memory = second.register_memory(destination)
        read_memory = first.register_memory(read_target)
        descriptor = destination_memory.to_remote_buffer()
        remote = type(descriptor).deserialize(descriptor.serialize())
        write = first.write(source_memory.to_view(), remote, async_op=True)
        write.wait()
        read = first.read(read_memory.to_mutable_view(), remote, async_op=True)
        self.assertIsInstance(write, Work)
        self.assertIsInstance(read, Work)
        self.assertTrue(read.wait())
        self.assertTrue(write.wait())
        self.assertTrue(write.is_completed())
        self.assertTrue(read.is_completed())
        self.assertEqual(read.get_future().wait(), [])
        self.assertEqual(destination, source)
        self.assertEqual(read_target, source)

    def test_transport_asyncio_put_get(self):
        client, server = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        stored = torch.zeros_like(source)
        destination = torch.zeros_like(source)
        source_memory = client.register_memory(source)
        stored_memory = server.register_memory(stored)

        async def run():
            await server.read_async(
                stored_memory.to_mutable_view(), source_memory.to_remote_buffer()
            )
            destination_memory = client.register_memory(destination)
            await server.write_async(
                stored_memory.to_view(), destination_memory.to_remote_buffer()
            )
            await wait_all(
                server.write(
                    stored_memory.to_view(),
                    destination_memory.to_remote_buffer(),
                    async_op=True,
                )
                for _ in range(2)
            )

        asyncio.run(run())
        self.assertEqual(stored, source)
        self.assertEqual(destination, source)

    def test_overlapping_submits_survive_registration_after_connect(self):
        transport = self.make_transport()
        transport.connect(b'{"engine_name":"peer1"}')
        transport.connect(b'{"engine_name":"peer2"}')
        remotes = [
            HIXLRemoteBuffer("peer1", 4096, 512, 0, "HOST", b'{"engine_name":"peer1"}'),
            HIXLRemoteBuffer("peer2", 8192, 512, 0, "HOST", b'{"engine_name":"peer2"}'),
        ]
        views = [
            transport.register_memory(torch.zeros(512, dtype=torch.uint8)).to_mutable_view()
            for _ in remotes
        ]
        transport._test_engine.request_state = 'WAITING'
        works = [transport.read(view, remote, async_op=True)
                 for view, remote in zip(views, remotes)]
        self.assertEqual(len(transport._pending), 2)
        for work in works:
            self.assertFalse(work.is_completed())

    def test_connect_rank_multiple_peers(self):
        transports = [self.make_transport(engine_name=f"rank{rank}") for rank in range(3)]
        store = dist.HashStore()
        calls = [(0, 1), (0, 2), (1, 0), (2, 0)]
        with ThreadPoolExecutor(len(calls)) as pool:
            futures = [
                pool.submit(transports[rank].connect_rank, peer,
                            store=store, rank=rank, tag="hixl", timeout=5)
                for rank, peer in calls
            ]
            for future in futures:
                self.assertEqual(future.result(timeout=10), 0)
        self.assertEqual(transports[0]._peers, {"rank1", "rank2"})
        source = transports[0].register_memory(torch.arange(8, dtype=torch.uint8))
        for transport in transports[1:]:
            target = torch.zeros(8, dtype=torch.uint8)
            remote = transport.register_memory(target).to_remote_buffer()
            self.assertEqual(transports[0].write(source.to_view(), remote), 0)
            self.assertEqual(target, torch.arange(8, dtype=torch.uint8))
            self.assertEqual(transport._peers, {"rank0"})

    def test_mismatched_metadata_keeps_other_peer(self):
        transport, memory, remote = self.transfer_inputs()
        transport.connect(b'{"engine_name":"other"}')
        mismatched = HIXLRemoteBuffer("other", 4096, 512, 0, "HOST", b'{"engine_name":"peer"}')
        transport._test_engine.request_state = 'WAITING'
        work = transport.write(memory.to_view(), remote, async_op=True)
        with self.assertRaisesRegex(ValueError, "different peer"):
            transport.write(memory.to_view(), mismatched, async_op=True)
        self.assertIn("peer", transport._peers)
        self.assertIn("other", transport._peers)
        self.assertFalse(transport._closing)
        self.assertEqual(len(transport._pending), 1)
        transport._test_engine.request_state = 'COMPLETED'
        self.assertTrue(work.wait())

    def _receive(self, transport, count=1):
        received = []
        while len(received) < count:
            received += transport.wait_notifications(timeout=30)
        return received

    def test_peer_id_on_transport_and_remote_buffer(self):
        first, second = self.make_transport_pair()
        memory = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        remote = memory.to_remote_buffer()
        self.assertIsInstance(remote, RemoteBuffer)
        self.assertEqual(first.peer_id, "engine-a")
        self.assertEqual(second.peer_id, "engine-b")
        self.assertEqual(remote.peer_id, second.peer_id)
        self.assertEqual(HIXLRemoteBuffer.deserialize(remote.serialize()).peer_id, second.peer_id)

    def test_notification_round_trip(self):
        first, second = self._notification_pair()
        payload = b"\x00\xff" + bytes(range(256))
        self.assertTrue(first.send_notification(second.peer_id, payload).wait())
        received = self._receive(second)
        self.assertEqual(received, [(first.peer_id, payload)])
        self.assertEqual(second.wait_notifications(timeout=0), [])
        second.send_notification(received[0].peer, b"ack").wait()
        self.assertEqual(self._receive(first), [(second.peer_id, b"ack")])

    def test_notification_validation(self):
        first, second = self._notification_pair()
        limit = first.max_notification_size()
        self.assertEqual(limit, 768)
        for payload in ("text", bytearray(b"x")):
            with self.assertRaisesRegex(TypeError, "must be bytes"):
                first.send_notification(second.peer_id, payload)
        for payload in (b"", bytes(limit + 1)):
            with self.assertRaisesRegex(ValueError, "payload must be"):
                first.send_notification(second.peer_id, payload)
        with self.assertRaisesRegex(ValueError, "not connected"):
            first.send_notification("unknown-peer", b"x")
        first.send_notification(second.peer_id, bytes(limit)).wait()
        self.assertEqual(self._receive(second), [(first.peer_id, bytes(limit))])

    def test_transfer_notifications(self):
        first, second = self._notification_pair()
        source = torch.arange(64, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        read_target = torch.zeros_like(source)
        view = first.register_memory(source).to_view()
        read_view = first.register_memory(read_target).to_mutable_view()
        remote = second.register_memory(destination).to_remote_buffer()
        self.assertEqual(remote.peer_id, second.peer_id)

        self.assertEqual(first.write(view, remote, notification=b"write"), 0)
        self.assertEqual(self._receive(second), [(first.peer_id, b"write")])
        self.assertEqual(destination, source)
        self.assertEqual(first.read(read_view, remote, notification=b"read"), 0)
        self.assertEqual(self._receive(second), [(first.peer_id, b"read")])
        self.assertEqual(read_target, source)

        destination.zero_()
        work = first.write(view, remote, async_op=True, notification=b"work")
        work.wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"work")])
        self.assertEqual(destination, source)
        destination.zero_()
        asyncio.run(first.write_async(view, remote, notification=b"coroutine"))
        self.assertEqual(self._receive(second), [(first.peer_id, b"coroutine")])
        self.assertEqual(destination, source)

        with self.assertRaisesRegex(ValueError, "zero-byte"):
            first.write(view[:0], remote, notification=b"x")
        first.send_notification(second.peer_id, b"after").wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"after")])
        self.assertEqual(second.wait_notifications(timeout=0), [])

    def test_transfer_notification_sent_without_waiting(self):
        first, second = self.make_transport_pair()
        source = torch.arange(16, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        view = first.register_memory(source).to_view()
        remote = second.register_memory(destination).to_remote_buffer()
        first.write(view, remote, async_op=True, notification=b"bg")
        self.assertEqual(self._receive(second), [(first.peer_id, b"bg")])
        self.assertEqual(destination, source)

    def test_wait_notifications(self):
        first, second = self._notification_pair()
        self.assertEqual(second.wait_notifications(timeout=0), [])
        self.assertEqual(second.wait_notifications(timeout=0.01), [])
        received = []
        waiter = threading.Thread(
            target=lambda: received.extend(second.wait_notifications(timeout=30))
        )
        waiter.start()
        first.send_notification(second.peer_id, b"late").wait()
        waiter.join(30)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(received, [(first.peer_id, b"late")])
        second.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            second.wait_notifications(timeout=0)

    def test_wait_notifications_async(self):
        first, second = self._notification_pair()

        async def run_async():
            self.assertEqual(await second.wait_notifications_async(timeout=0), [])
            self.assertEqual(await second.wait_notifications_async(timeout=0.01), [])
            waiting = asyncio.ensure_future(second.wait_notifications_async(timeout=30))
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
            first.send_notification(second.peer_id, b"asyncio").wait()
            self.assertEqual(await waiting, [(first.peer_id, b"asyncio")])

            cancelled = asyncio.ensure_future(second.wait_notifications_async(timeout=30))
            await asyncio.sleep(0)
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            first.send_notification(second.peer_id, b"kept").wait()
            self.assertEqual(self._receive(second), [(first.peer_id, b"kept")])

        asyncio.run(run_async())

    def test_concurrent_waiters_share_notifications(self):
        first, second = self._notification_pair()
        count = 100
        received = []
        lock = threading.Lock()

        def receive():
            while True:
                with lock:
                    if len(received) >= count:
                        return
                batch = second.wait_notifications(timeout=0.05)
                with lock:
                    received.extend(batch)

        waiters = [threading.Thread(target=receive) for _ in range(4)]
        for waiter in waiters:
            waiter.start()
        for i in range(count):
            first.send_notification(second.peer_id, str(i).encode()).wait()
        for waiter in waiters:
            waiter.join(30)
            self.assertFalse(waiter.is_alive())
        self.assertEqual(sorted(int(payload) for _, payload in received), list(range(count)))

    def test_notification_burst(self):
        first, second = self._notification_pair()
        count = 500
        received = []
        receiver = threading.Thread(
            target=lambda: received.extend(self._receive(second, count))
        )
        receiver.start()
        works = [
            first.send_notification(second.peer_id, str(i).encode()) for i in range(count)
        ]
        for work in works:
            work.wait()
        receiver.join(30)
        self.assertFalse(receiver.is_alive())
        self.assertEqual(sorted(int(payload) for _, payload in received), list(range(count)))
        self.assertEqual({peer for peer, _ in received}, {first.peer_id})

    def test_notifications_from_unconnected_peers(self):
        first, second = self.make_transport_pair()
        third = self.make_transport(engine_name="engine-c")
        third.connect(first.bind())
        third.send_notification(first.peer_id, b"third").wait()
        second.send_notification(first.peer_id, b"second").wait()
        self.assertEqual(
            sorted(self._receive(first, 2)),
            sorted([(third.peer_id, b"third"), (second.peer_id, b"second")]),
        )
        with self.assertRaisesRegex(ValueError, "not connected"):
            first.send_notification(third.peer_id, b"reply")

    def test_notification_error_paths_and_close_wakes_waiter(self):
        first, second = self.make_transport_pair()
        view = first.register_memory(torch.ones(8, dtype=torch.uint8)).to_view()
        remote = second.register_memory(torch.zeros(8, dtype=torch.uint8)).to_remote_buffer()

        doomed = first.register_memory(torch.ones(8, dtype=torch.uint8)).to_view()
        first._test_engine.request_state = "FAILED"
        failed_work = first.write(doomed, remote, async_op=True, notification=b"lost")
        with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed"):
            failed_work.wait(timedelta(seconds=30))
        self.assertEqual(first._test_engine.disconnects, [])
        self.assertIn(second.peer_id, first._failed)
        self.assertEqual(second.wait_notifications(timeout=0), [])
        first._test_engine.request_state = "COMPLETED"
        self.assertEqual(first._pending, {})

        with patch.object(first._backend, "NotifyDesc", side_effect=AttributeError("no NotifyDesc")):
            with self.assertRaisesRegex(AttributeError, "no NotifyDesc"):
                first.write(view, remote, notification=b"x")
        self.assertEqual(first._pending, {})

        with patch.object(first, "_send_notify", side_effect=TypeError("bad notify call")):
            work = first.write(view, remote, async_op=True, notification=b"x")
            with self.assertRaisesRegex(TypeError, "bad notify call"):
                work.wait(timedelta(seconds=30))

        second._test_engine._notifies += [_NotifyDesc("raw", "not base64!"), _NotifyDesc("ok", "b2s=")]
        self.assertEqual(second.wait_notifications(timeout=0), [("ok", b"ok")])
        second._test_engine._notifies.append(_NotifyDesc("raw", b"\xff"))
        self.assertEqual(second.wait_notifications(timeout=0), [])

        real_send = first._test_engine.send_notify
        release = threading.Event()

        def held_send(*args, **kwargs):
            release.wait(30)
            return real_send(*args, **kwargs)

        with patch.object(first._engine, "send_notify", held_send):
            work = first.send_notification(second.peer_id, b"delayed", timeout=0.05)
            with self.assertRaises(TimeoutError):
                work.wait()
            release.set()
            self.assertTrue(work.wait(timedelta(seconds=30)))
        self.assertEqual(self._receive(second), [(first.peer_id, b"delayed")])

        drained = threading.Event()
        real_drain = second._drain_notifications
        errors = []

        def drain_and_signal():
            real_drain()
            drained.set()

        def blocked():
            try:
                second.wait_notifications(timeout=30)
            except RuntimeError as error:
                errors.append(error)

        with patch.object(second, "_drain_notifications", drain_and_signal):
            waiter = threading.Thread(target=blocked)
            waiter.start()
            self.assertTrue(drained.wait(30))
            second.close()
            waiter.join(30)
        self.assertFalse(waiter.is_alive())
        self.assertRegex(str(errors[0]), "closed")

    def test_async_close_timeout_and_retry(self):
        first, second, source, remote = self.registered_pair()
        agent = first._engine

        async def run():
            with patch.object(agent, "request_state", "WAITING"):
                work = first.write(source.to_view(), remote, async_op=True)
                with self.assertRaises(TimeoutError):
                    await first.close_async(timeout=0.001)
                self.assertTrue(agent.active_registrations)
                self.assertFalse(work.is_completed())
            await first.close_async()
            self.assertTrue(work.is_completed())
            self.assertFalse(agent.active_registrations)

        asyncio.run(run())

    def test_cancellation_retains_buffers(self):
        tensor = torch.ones(8)
        ref = weakref.ref(tensor)
        first, second, source, remote = self.registered_pair(tensor)

        async def run(memory):
            with patch.object(first._engine, "request_state", "WAITING"):
                task = asyncio.create_task(first.write_async(memory.to_view(), remote))
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(first._pending)
                self.assertEqual(first._test_engine.consumed, 0)

        asyncio.run(run(source))
        del source, tensor
        gc.collect()
        self.assertIsNotNone(ref())
        first.close()
        gc.collect()
        self.assertIsNone(ref())

    def test_concurrent_waiters_release_handle_once(self):
        first, second, source, remote = self.registered_pair()
        work = first.write(source.to_view(), remote, async_op=True)
        errors = []

        def wait():
            try:
                work.wait()
            except BaseException as error:  # noqa: B036
                errors.append(error)

        threads = [threading.Thread(target=wait) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(first._test_engine.consumed, 1)

    def test_native_terminal_failure_is_released(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._engine, "request_state", "FAILED"):
            work = first.write(source.to_view(), remote, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed"):
                work.wait()
        self.assertTrue(work.is_completed())
        self.assertFalse(work.is_success())
        self.assertEqual(first._test_engine.consumed, 1)

    def test_cancelled_async_close_can_be_retried(self):
        first, second, source, remote = self.registered_pair()

        async def run():
            with patch.object(first._engine, "request_state", "WAITING"):
                work = first.write(source.to_view(), remote, async_op=True)
                task = asyncio.create_task(first.close_async())
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(first._test_engine.active_registrations)
                self.assertFalse(work.is_completed())
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    first.register_memory(torch.ones(8))
            await first.close_async()
            self.assertTrue(work.is_completed())

        asyncio.run(run())

    def test_completed_work_does_not_require_transport_lock(self):
        for state, length in (("COMPLETED", None), ("FAILED", None), ("COMPLETED", 0)):
            with self.subTest(state=state, length=length):
                self._completed_work_without_lock(state, length)

    def _completed_work_without_lock(self, state, length):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._engine, "request_state", state):
            work = first.write(source.to_view(length=length), remote, async_op=True)
            if state == "COMPLETED":
                self.assertTrue(work.wait(timedelta(seconds=30)))
            else:
                with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed: FAILED"):
                    work.wait(timedelta(seconds=30))
        future = work.get_future()
        error = work.exception()
        locked, release = threading.Event(), threading.Event()

        def hold_lock():
            with first._operation_lock:
                locked.set()
                release.wait(5)

        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(locked.wait(5))
            self.assertTrue(work.is_completed())
            self.assertEqual(work.is_success(), state == "COMPLETED")
            self.assertIs(work.exception(), error)
            self.assertIs(work.get_future(), future)
            self.assertTrue(future.done())
            if state == "COMPLETED":
                self.assertTrue(work.wait(timedelta(milliseconds=1)))
                self.assertEqual(future.wait(), [])
            else:
                with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed: FAILED"):
                    future.wait()
            self.assertEqual(first._pending, {})
            self.assertEqual(first._requests, {})
            self.assertEqual(first._test_engine.consumed, int(length != 0))
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())

    def test_error_drains_before_releasing_transfer_query(self):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        engine = first._engine
        with (
            patch.object(engine, "get_transfer_status",
                         side_effect=RuntimeError("query failed")) as check,
            self.assertRaisesRegex(RuntimeError, "query failed"),
        ):
            first.write(source.to_view(), remote, async_op=True).wait()
        self.assertEqual(check.call_count, 1)
        self.assertEqual(first._requests, {})
        self.assertEqual(first._pending, {})
        self.assertEqual(first._test_engine.disconnects, [])
        self.assertIn(second.peer_id, first._failed)

    def test_error_drains_before_releasing_transfer_dispatch(self):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        engine = first._engine
        with (
            patch.object(engine, "transfer_async", side_effect=RuntimeError("dispatch failed")),
            self.assertRaisesRegex(RuntimeError, "dispatch failed"),
        ):
            first.write(source.to_view(), remote, async_op=True).wait()
        self.assertEqual(engine.requests, {})
        self.assertEqual(engine.disconnects, [second.peer_id])

    def test_timeout_retains_pending_transfer(self):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        agent = first._engine
        with patch.object(agent, "request_state", "WAITING"):
            work = first.write(source.to_view(), remote, async_op=True, timeout=0.001)
            with self.assertRaises(TimeoutError):
                work.wait()
            self.assertFalse(work.is_completed())
            self.assertEqual(agent.consumed, 0)
            with self.assertRaises(TimeoutError):
                first.close(timeout=0.001)
            self.assertTrue(agent.active_registrations)
            self.assertIn(first, _transport._live_transports)
            self.assertIsNotNone(first._engine)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                first.bind()
        first.close(timeout=1)
        self.assertTrue(work.is_completed())
        self.assertEqual(agent.active_registrations, {})
        self.assertEqual(agent.consumed, 1)
        self.assertNotIn(first, _transport._live_transports)

    def test_batch_transfers(self):
        first, second = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        read_target = torch.zeros_like(source)
        view = first.register_memory(source).to_view()
        read_view = first.register_memory(read_target).to_mutable_view()
        remote = second.register_memory(destination).to_remote_buffer()
        writes = [(view[:32], remote[32:]), (view[32:], remote[:32])]
        reads = [(read_view[:32], remote[:32]), (read_view[32:], remote[32:])]
        swapped = source.roll(32)

        self.assertEqual(first.write_batch([*writes, (view[:0], remote)]), 0)
        self.assertEqual(destination, swapped)
        work = first.read_batch(reads, async_op=True)
        self.assertIsInstance(work, Work)
        self.assertTrue(work.wait())
        self.assertEqual(read_target, swapped)

        destination.zero_()
        read_target.zero_()
        asyncio.run(first.write_batch_async(writes))
        asyncio.run(first.read_batch_async(reads))
        self.assertEqual(destination, swapped)
        self.assertEqual(read_target, swapped)

        self.assertEqual(first.write_batch([]), 0)
        self.assertTrue(first.read_batch([], async_op=True).is_completed())
        asyncio.run(first.write_batch_async([]))

    def test_batch_validates_before_dispatch(self):
        first, second = self.make_transport_pair()
        source = torch.arange(64, dtype=torch.uint8)
        read_target = torch.zeros(32, dtype=torch.uint8)
        destination = torch.zeros(32, dtype=torch.uint8)
        view = first.register_memory(source).to_view()
        read_view = first.register_memory(read_target).to_mutable_view()
        remote = second.register_memory(destination).to_remote_buffer()

        with self.assertRaisesRegex(ValueError, "does not fit"):
            first.write_batch([(view[:32], remote), (view, remote)])
        self.assertEqual(int(destination.count_nonzero()), 0)
        destination.copy_(source[:32])
        with self.assertRaises(TypeError):
            first.read_batch([(read_view, remote), (view[:32], remote)])
        self.assertEqual(int(read_target.count_nonzero()), 0)

    def test_batch_issues_one_request_per_group(self):
        first, second = self.make_transport_pair()
        third = self.make_transport(engine_name="engine-c")
        first.connect(third.bind())
        third.connect(first.bind())

        host_src = torch.arange(32, dtype=torch.uint8)
        dev_src = torch.arange(100, 108, dtype=torch.uint8)
        host_view = first.register_memory(host_src).to_view()
        dev_view = first.register_memory(dev_src).to_view()
        dev_view._memory._registration.memory_type = "DEVICE"

        dst_b_host = torch.zeros(24, dtype=torch.uint8)
        dst_b_dev = torch.zeros(8, dtype=torch.uint8)
        dst_c = torch.zeros(8, dtype=torch.uint8)
        remote_b_host = second.register_memory(dst_b_host).to_remote_buffer()
        remote_b_dev = replace(
            second.register_memory(dst_b_dev).to_remote_buffer(),
            memory_type="DEVICE",
            metadata=b'{"engine_name":"engine-b","reg":2}',
        )
        remote_c = third.register_memory(dst_c).to_remote_buffer()

        submitted: list[tuple[str, int]] = []
        imported: list[bytes] = []
        orig_transfer = first._test_engine.transfer_async
        orig_import = first._test_engine.import_remote_md

        def record_transfer(peer, op, descriptors):
            submitted.append((peer, len(descriptors)))
            return orig_transfer(peer, op, descriptors)

        def record_import(metadata):
            imported.append(metadata)
            return orig_import(metadata)

        with patch.object(first._engine, "transfer_async", side_effect=record_transfer), \
                patch.object(first._engine, "import_remote_md", side_effect=record_import):
            first.write_batch([
                (host_view[:8], remote_b_host[:8]),
                (host_view[8:16], remote_b_dev),
                (host_view[16:24], remote_b_host[8:16]),
                (dev_view, remote_b_host[16:24]),
                (host_view[24:32], remote_c),
                (dev_view[:0], remote_b_dev),
            ])

        self.assertEqual(submitted, [
            ("engine-b", 2),
            ("engine-b", 1),
            ("engine-b", 1),
            ("engine-c", 1),
        ])
        self.assertEqual(len(imported), 3)
        self.assertEqual(first._pending, {})
        self.assertEqual(dst_b_host[:8], host_src[:8])
        self.assertEqual(dst_b_host[8:16], host_src[16:24])
        self.assertEqual(dst_b_host[16:24], dev_src)
        self.assertEqual(dst_b_dev, host_src[8:16])
        self.assertEqual(dst_c, host_src[24:32])

    def test_pending_batch_retains_every_view(self):
        first, second = self.make_transport_pair()
        sources = [torch.arange(16, dtype=torch.uint8), torch.arange(16, 32, dtype=torch.uint8)]
        memories = [first.register_memory(src) for src in sources]
        target = torch.zeros(32, dtype=torch.uint8)
        remote = second.register_memory(target).to_remote_buffer()
        first._test_engine.request_state = "WAITING"

        work = first.write_batch(
            [(memories[0].to_view(), remote[:16]), (memories[1].to_view(), remote[16:])],
            async_op=True,
        )
        with self.assertRaisesRegex(RuntimeError, "pending transfers"):
            first.unregister_memory(memories[1])
        first._test_engine.request_state = "COMPLETED"
        self.assertTrue(work.wait())
        first.unregister_memory(memories[1])
        first.unregister_memory(memories[0])

        fail_memories = [first.register_memory(src) for src in sources]
        first._test_engine.request_state = "FAILED"
        with self.assertRaisesRegex(RuntimeError, "HIXL transfer failed"):
            first.write_batch([
                (fail_memories[0].to_view(), remote[:16]),
                (fail_memories[1].to_view(), remote[16:]),
            ])
        self.assertEqual(first._test_engine.disconnects, [])
        self.assertIn(second.peer_id, first._failed)
        self.assertTrue(fail_memories[0]._registration.active)
        self.assertTrue(fail_memories[1]._registration.active)

    def test_batch_rejected_request(self):
        for rejected, expected_calls in (("engine-b", 1), ("engine-c", 2)):
            with self.subTest(rejected=rejected):
                first, second = self.make_transport_pair()
                third = self.make_transport(engine_name="engine-c")
                first.connect(third.bind())
                third.connect(first.bind())

                source = torch.arange(16, dtype=torch.uint8)
                memory = first.register_memory(source)
                view = memory.to_view()
                targets = [torch.zeros_like(source), torch.zeros_like(source)]
                remotes = [
                    second.register_memory(targets[0]).to_remote_buffer(),
                    third.register_memory(targets[1]).to_remote_buffer(),
                ]

                orig_transfer = first._test_engine.transfer_async
                calls = 0

                def fail_peer(peer, op, descriptors):
                    nonlocal calls
                    calls += 1
                    if peer == rejected:
                        return 503900, 0
                    return orig_transfer(peer, op, descriptors)

                with patch.object(first._engine, "transfer_async", side_effect=fail_peer):
                    if rejected == "engine-b":
                        with self.assertRaisesRegex(RuntimeError, "transfer_async.*503900"):
                            first.write_batch([(view, remotes[0]), (view, remotes[1])], async_op=True)
                        self.assertEqual(int(targets[0].count_nonzero()), 0)
                    else:
                        first._test_engine.request_state = "WAITING"
                        work = first.write_batch([(view, remotes[0]), (view, remotes[1])], async_op=True)
                        self.assertFalse(work.is_completed())
                        first._test_engine.request_state = "COMPLETED"
                        with self.assertRaisesRegex(RuntimeError, "transfer_async.*503900"):
                            work.wait()
                        self.assertTrue(work.is_completed())
                        self.assertEqual(targets[0], source)

                self.assertEqual(calls, expected_calls)
                self.assertEqual(int(targets[1].count_nonzero()), 0)
                self.assertEqual(first._test_engine.disconnects, [rejected])
                self.assertFalse(first._closing)
                self.assertEqual(first._pending, {})
                self.assertEqual(first._requests, {})
                fresh = torch.arange(16, 32, dtype=torch.uint8)
                fresh_view = first.register_memory(fresh).to_view()
                self.assertEqual(first.write(fresh_view, remotes[0]), 0)
                self.assertEqual(targets[0], fresh)

    def test_batch_lock_wait_past_deadline_starts_nothing(self):
        first, second = self.make_transport_pair()
        source = torch.arange(16, dtype=torch.uint8)
        target = torch.zeros_like(source)
        view = first.register_memory(source).to_view()
        remote = second.register_memory(target).to_remote_buffer()
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        real_locked = first._locked

        @contextmanager
        def slow_lock(timeout):
            with real_locked(timeout):
                clock.now = 1.0
                yield

        calls = 0
        orig_transfer = first._test_engine.transfer_async

        def count_transfer(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_transfer(*args, **kwargs)

        with patch.object(_api, "time", clock), \
                patch.object(first, "_locked", side_effect=slow_lock), \
                patch.object(first._engine, "transfer_async", side_effect=count_transfer):
            with self.assertRaisesRegex(TimeoutError, "before dispatch"):
                first.write_batch([(view, remote)], timeout=0.5)

        self.assertEqual(calls, 0)
        self.assertEqual(int(target.count_nonzero()), 0)
        self.assertEqual(first._requests, {})
        self.assertEqual(first._pending, {})

    def test_batch_deadline_checked_before_each_group(self):
        first, second = self.make_transport_pair()
        third = self.make_transport(engine_name="engine-c")
        first.connect(third.bind())
        third.connect(first.bind())

        source = torch.arange(16, dtype=torch.uint8)
        view = first.register_memory(source).to_view()
        targets = [torch.zeros_like(source), torch.zeros_like(source)]
        remotes = [
            second.register_memory(targets[0]).to_remote_buffer(),
            third.register_memory(targets[1]).to_remote_buffer(),
        ]
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        orig_transfer = first._test_engine.transfer_async
        calls = 0

        def expire_after_first(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = orig_transfer(*args, **kwargs)
            clock.now = 1.0
            return result

        first._test_engine.request_state = "WAITING"
        with patch.object(_api, "time", clock), \
                patch.object(first._engine, "transfer_async", side_effect=expire_after_first):
            work = first.write_batch([(view, remotes[0]), (view, remotes[1])], async_op=True, timeout=0.5)
        self.assertEqual(calls, 1)
        self.assertFalse(work.is_completed())
        first._test_engine.request_state = "COMPLETED"
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            work.wait()
        self.assertEqual(int(targets[1].count_nonzero()), 0)
        self.assertEqual(first._requests, {})
        self.assertEqual(first._pending, {})

        clock.now = 0.0

        def advance_per_group(*args, **kwargs):
            result = orig_transfer(*args, **kwargs)
            clock.now += 0.3
            return result

        with patch.object(_api, "time", clock), \
                patch.object(first._engine, "transfer_async", side_effect=advance_per_group):
            work = first.write_batch([(view, remotes[0]), (view, remotes[1])], async_op=True, timeout=1.0)
        self.assertAlmostEqual(work._works[0]._timeout, 1.0)
        self.assertAlmostEqual(work._works[1]._timeout, 0.7)
        self.assertTrue(work.wait())

        clock.now = 0.0
        imports = 0
        transfers = 0
        orig_import = first._test_engine.import_remote_md

        def slow_import(metadata):
            nonlocal imports
            imports += 1
            result = orig_import(metadata)
            clock.now = 1.0
            return result

        def count_transfer(*args, **kwargs):
            nonlocal transfers
            transfers += 1
            return orig_transfer(*args, **kwargs)

        with patch.object(_api, "time", clock), \
                patch.object(first._engine, "import_remote_md", side_effect=slow_import), \
                patch.object(first._engine, "transfer_async", side_effect=count_transfer):
            with self.assertRaisesRegex(TimeoutError, "before dispatch"):
                first.write_batch([(view, remotes[0]), (view, remotes[1])], timeout=0.5)
        self.assertEqual(imports, 1)
        self.assertEqual(transfers, 0)

    def test_batch_checks_metadata_before_dispatch(self):
        first, second = self.make_transport_pair()
        third = self.make_transport(engine_name="engine-c")
        first.connect(third.bind())
        third.connect(first.bind())

        source = torch.arange(16, dtype=torch.uint8)
        view = first.register_memory(source).to_view()
        targets = [torch.zeros_like(source), torch.zeros_like(source)]
        remotes = [
            second.register_memory(targets[0]).to_remote_buffer(),
            third.register_memory(targets[1]).to_remote_buffer(),
        ]
        wrong = replace(remotes[1], metadata=remotes[0].metadata)
        transfers = 0
        orig_transfer = first._test_engine.transfer_async

        def count_transfer(*args, **kwargs):
            nonlocal transfers
            transfers += 1
            return orig_transfer(*args, **kwargs)

        with patch.object(first._engine, "transfer_async", side_effect=count_transfer):
            with self.assertRaisesRegex(ValueError, "different peer"):
                first.write_batch([(view, remotes[0]), (view, wrong)])
        self.assertEqual(transfers, 0)
        self.assertEqual(int(targets[0].count_nonzero()), 0)

    def test_close_after_handled_failure_does_not_reraise(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._engine, "request_state", "FAILED"):
            with self.assertRaises(RuntimeError):
                first.write(source.to_view(), remote)
        self.assertEqual(first._pending, {})
        first.close()
        first.close()

    def test_close_async_after_handled_failure_does_not_reraise(self):
        first, second, source, remote = self.registered_pair()

        async def run():
            with patch.object(first._engine, "request_state", "FAILED"):
                with self.assertRaises(RuntimeError):
                    await first.write_async(source.to_view(), remote)
            self.assertEqual(first._pending, {})
            await first.close_async()
            await first.close_async()

        asyncio.run(run())

    def test_drain_failure_propagates(self):
        first, second = self.make_transport_pair()
        error = RuntimeError("transient native error")
        with patch.object(second._engine, "get_notifies", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "transient native error"):
                second.wait_notifications(timeout=0)
        first.send_notification(second.peer_id, b"after").wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"after")])

    def test_poller_takes_notification_from_blocked_waiter(self):
        first, second = self._notification_pair()
        waited = []
        waiter = threading.Thread(
            target=lambda: waited.extend(second.wait_notifications(timeout=1)))
        waiter.start()
        first.send_notification(second.peer_id, b"x").wait()
        polled = []
        while not polled and waiter.is_alive():
            polled += second.wait_notifications(timeout=0.001)
        waiter.join(30)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(waited + polled, [(first.peer_id, b"x")])

    def test_dropped_work_and_transport_retained_until_dma_completion(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._engine, "request_state", "WAITING"):
            work = first.write(source.to_view(), remote, async_op=True)
            ref = weakref.ref(work)
            del work
            gc.collect()
            self.assertIsNotNone(ref())
            self.assertIn(first, _transport._live_transports)
        first.close()
        gc.collect()
        self.assertIsNone(ref())


if __name__ == "__main__":
    run_tests()
