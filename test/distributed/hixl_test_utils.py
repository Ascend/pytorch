import ctypes
import json
from contextlib import nullcontext
import threading
from types import SimpleNamespace
from unittest.mock import patch


import torch
import torch_npu  # noqa: F401
from torch_npu.distributed._transport.hixl import HIXLRemoteBuffer, HIXLTransport
from torch.testing._internal.common_utils import TestCase
from torch_npu.distributed._transport.hixl import _transport


class _Descriptor:

    def __init__(self, address, length):
        self.address = address
        self.length = length


class _NotifyDesc:

    def __init__(self, name, notify_msg):
        self.name = name
        self.notify_msg = notify_msg


class _Engine:
    instances = []
    engines = {}
    initialize_status = 0

    def __init__(self):
        self.instances.append(self)
        self.name = None
        self.registered = []
        self.deregistered = []
        self.active_registrations = {}
        self.register_status = 0
        self.deregister_status = 0
        self.finalize_status = None
        self.finalized = 0
        self._notifies = []
        self._notify_lock = threading.Lock()
        self.send_notify_status = 0
        self.get_notifies_status = 0
        self.next_request = 0
        self.requests = {}
        self.aborted = set()
        self.disconnects = []
        self.disconnect_status = 0
        self.consumed = 0
        self.queries = 0
        self.request_state = 'COMPLETED'

    def initialize(self, name, options):
        self.name = name
        self.options = options
        if not self.initialize_status:
            self.engines[name] = self
        return self.initialize_status

    def register_mem(self, descriptor, memory_type):
        region = (descriptor.address, descriptor.length, memory_type)
        self.registered.append(region)
        handle = len(self.registered)
        if not self.register_status:
            self.active_registrations[handle] = region
        return self.register_status, handle

    def deregister_mem(self, handle):
        if not self.deregister_status:
            del self.active_registrations[handle]
            self.deregistered.append(handle)
        return self.deregister_status

    def export_local_md(self):
        return getattr(self, 'export_status', 0), json.dumps({"engine_name": self.name}, separators=(',', ':'))

    def import_remote_md(self, metadata):
        self.imported = metadata
        return getattr(self, 'import_status', 0), json.loads(metadata)['engine_name']

    def disconnect(self, peer):
        self.disconnects.append(peer)
        if self.disconnect_status:
            return self.disconnect_status
        # A real Disconnect aborts the link's in-flight device tasks.
        for request, owner in list(self.requests.items()):
            if owner == peer:
                del self.requests[request]
                self.aborted.add(request)
        return 0

    def _owns(self, address, length):
        return any(base <= address and address + length <= base + size
                   for base, size, _ in self.active_registrations.values())

    def transfer_async(self, peer, operation, descriptors):
        self.submit_args = (peer, operation, descriptors)
        status = getattr(self, 'submit_status', 0)
        if status:
            return status, 0
        self.next_request += 1
        self.requests[self.next_request] = peer
        target = self.engines.get(peer)
        if target is not None:
            for local, remote, length in descriptors:
                if not (self._owns(local, length) and target._owns(remote, length)):
                    continue
                if operation == 'WRITE':
                    ctypes.memmove(remote, local, length)
                else:
                    ctypes.memmove(local, remote, length)
        return 0, self.next_request

    def get_transfer_status(self, request):
        self.queries += 1
        if request in self.aborted:
            return 0, 'FAILED'
        if request not in self.requests:
            raise AssertionError("query of an unknown or consumed HIXL request")
        status = getattr(self, 'query_status', 0)
        if status:
            return status, 'FAILED'
        if self.request_state != 'WAITING':
            del self.requests[request]
            self.consumed += 1
        return 0, self.request_state

    def send_notify(self, peer, notify, timeout_in_millis=1000):
        if timeout_in_millis <= 0:
            return 103900
        if self.send_notify_status:
            return self.send_notify_status
        target = self.engines.get(peer)
        if target is not None:
            with target._notify_lock:
                target._notifies.append(notify)
        return 0

    def get_notifies(self):
        if self.get_notifies_status:
            return self.get_notifies_status, []
        with self._notify_lock:
            notifies, self._notifies = self._notifies, []
        return 0, notifies

    def finalize(self):
        self.finalized += 1
        return self.finalize_status




def requested_devices(raw):
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


class HIXLTestBase(TestCase):

    def setUp(self):
        super().setUp()
        _Engine.instances.clear()
        _Engine.engines.clear()
        _Engine.initialize_status = 0
        self.backend = SimpleNamespace(Hixl=_Engine, MemDesc=_Descriptor,
                                       NotifyDesc=_NotifyDesc,
                                       MemType=SimpleNamespace(MEM_HOST=0, MEM_DEVICE=1),
                                       TransferOp=SimpleNamespace(READ='READ', WRITE='WRITE'),
                                       TransferStatus=SimpleNamespace(WAITING='WAITING', COMPLETED='COMPLETED',
                                                                      FAILED='FAILED', TIMEOUT='TIMEOUT'),
                                       TransferOpDesc=lambda *args: args)
        for patcher in (
            patch.object(_transport, "_load_backend", return_value=self.backend),
            patch.object(_transport, "_engine_device", return_value=0),
            patch.object(_transport, "_device_context", side_effect=lambda _: nullcontext()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_transport(self, **kwargs):
        kwargs.setdefault("engine_name", "127.0.0.1:19999")
        transport = HIXLTransport(**kwargs)
        # close() drops transport._engine, as the upstream backends drop theirs. Tests that
        # check what teardown did to the engine need it to stay reachable from somewhere.
        transport._test_engine = transport._engine

        def cleanup():
            transport._test_engine.deregister_status = 0
            transport._test_engine.finalize_status = None
            transport._pending.clear()
            transport.close()
        self.addCleanup(cleanup)
        return transport

    def _notification_pair(self):
        """A connected pair, skipped when the transport cannot carry notifications.

        Mirrors the hook of upstream's shared conformance suite, which gates every
        notification case on the transport actually supporting them.
        """
        first, second = self.make_transport_pair()
        if not first.max_notification_size():
            self.skipTest("transport does not support notifications")
        return first, second

    def transfer_inputs(self):
        transport = self.make_transport()
        tensor = torch.empty(512, dtype=torch.uint8)
        memory = transport.register_memory(tensor)
        transport.connect(b'{"engine_name":"peer"}')
        remote = HIXLRemoteBuffer("peer", 4096, 512, 0, "HOST", b'{"engine_name":"peer"}')
        return transport, memory, remote

    def make_transport_pair(self):
        first = self.make_transport(engine_name="engine-a")
        second = self.make_transport(engine_name="engine-b")
        first.connect(second.bind())
        second.connect(first.bind())
        return first, second

    def registered_pair(self, tensor=None):
        first, second = self.make_transport_pair()
        tensor = torch.ones(8) if tensor is None else tensor
        source = first.register_memory(tensor)
        target = second.register_memory(torch.zeros_like(tensor))
        return first, second, source, target.to_remote_buffer()
