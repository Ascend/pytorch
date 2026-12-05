"""
Add validation cases for torch.multiprocessing APIs on NPU:
1. test/test_multiprocessing.py from PyTorch community lacks sufficient API validations, so this file is added.
2. This file validates:
    torch.multiprocessing.Array,
    torch.multiprocessing.Value,
    torch.multiprocessing.Manager,
    torch.multiprocessing.Pipe,
    torch.multiprocessing.get_start_method,
    torch.multiprocessing.set_start_method,
    torch.multiprocessing.reductions.init_reductions,
    torch.multiprocessing.reductions.reduce_tensor
    (extendable).
3. test_rebuild_npu_tensor covers the IPC storage share/rebuild path
   (torch_npu.multiprocessing.reductions.rebuild_npu_tensor): the same
   shareable handle may be imported for different devices, so both the C++
   (ipcMemHandle_to_devptr) and Python (rebuild_npu_tensor shared_cache)
   caches must be keyed on the importing device.
"""

import struct
import unittest
import torch
import torch.multiprocessing as mp
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu
from torch_npu.npu.utils import get_cann_version


def _check_driver_version():
    try:
        return get_cann_version(module="DRIVER") >= "25.3.rc1"
    except Exception:
        return False

def _worker(queue):
    # Get the current startup method in the child process and put it into the queue
    queue.put(mp.get_start_method())


def _npu_tensor_worker(tensor_queue, result_queue):
    try:
        rebuild_fn, args = tensor_queue.get()
        reconstructed = rebuild_fn(*args)
        result_queue.put(reconstructed.cpu().tolist())
    except Exception as e:
        result_queue.put(str(e))


def _share_npu_tensors_worker(queue, event, expandable, peer):
    # Producer side of the IPC share/rebuild test, mirroring
    # send_tensor_with_untyped_storage of test/test_multiprocessing.py in
    # native PyTorch. torch_npu has no TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC
    # equivalent, so only the allocator setting is configured here.
    torch_npu.npu.memory._set_allocator_settings(f"expandable_segments:{expandable}")
    torch_npu.npu.empty_cache()
    tensors = (*torch.ones(2, device="npu").chunk(2), torch.ones(1, device="npu"))
    specs = []
    for tensor in tensors * (2 if peer else 1):
        storage = tensor.untyped_storage()
        (
            storage_device,
            storage_handle,
            storage_size_bytes,
            storage_offset_bytes,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = storage._share_npu_()
        specs.append(
            {
                "tensor_cls": type(tensor),
                "tensor_size": tensor.shape,
                "tensor_stride": tensor.stride(),
                "tensor_offset": tensor.storage_offset(),
                "dtype": tensor.dtype,
                "requires_grad": tensor.requires_grad,
                "storage_cls": type(storage),
                "storage_device": storage_device,
                "storage_handle": storage_handle,
                "storage_size_bytes": storage_size_bytes,
                "storage_offset_bytes": storage_offset_bytes,
                "ref_counter_handle": ref_counter_handle,
                "ref_counter_offset": ref_counter_offset,
                "event_handle": event_handle,
                "event_sync_required": event_sync_required,
            }
        )
    queue.put((specs, tensors[2].data_ptr() - tensors[0].data_ptr()))
    event.wait()


class TestMultiprocessingAPIs(TestCase):
    def setUp(self):
        # Save the original start method to restore after test
        self.original_start_method = mp.get_start_method()

    def tearDown(self):
        # Restore the original start method
        if self.original_start_method is not None:
            mp.set_start_method(self.original_start_method, force=True)

    def test_get_set_start_method(self):
        """Test get_start_method and set_start_method APIs"""
        # Test default start method
        default_method = mp.get_start_method(allow_none=True)
        self.assertIn(default_method, [None, 'spawn', 'fork', 'forkserver'])

        # Test setting start method
        for method in ['spawn', 'fork', 'forkserver']:
            # Some platforms may not support certain start methods

            mp.set_start_method(method, force=True)
            current_method = mp.get_start_method()
            self.assertEqual(current_method, method)

            # Verify that the child process uses the correct start method
            queue = mp.SimpleQueue()
            process = mp.Process(target=_worker, args=(queue,))
            process.start()
            process.join()

            # Get the start method from the child process
            self.assertFalse(queue.empty(), "Queue should contain the start method")
            child_method = queue.get()
            self.assertEqual(
                child_method, method,
                f"Child process should use {method} start method")

            # Verify that the main process context has not changed
            self.assertEqual(mp.get_start_method(), method)


    def test_value(self):
        """Test Value API"""
        # Test Value with basic types
        def func(v):
            v.value += 1

        v = mp.Value('i', 0)
        self.assertEqual(v.value, 0)

        p = mp.Process(target=func, args=(v,))
        p.start()
        p.join()

        self.assertEqual(v.value, 1)

        # Test Value with other types
        v_float = mp.Value('f', 0.5)
        self.assertAlmostEqual(v_float.value, 0.5)

        v_double = mp.Value('d', 0.123456789)
        self.assertAlmostEqual(v_double.value, 0.123456789)

    def test_array(self):
        """Test Array API"""
        # Test Array with basic types
        def func(arr):
            for i, _ in enumerate(arr):
                arr[i] += 1

        arr = mp.Array('i', [0, 1, 2, 3, 4])
        self.assertEqual(list(arr), [0, 1, 2, 3, 4])

        p = mp.Process(target=func, args=(arr,))
        p.start()
        p.join()

        self.assertEqual(list(arr), [1, 2, 3, 4, 5])

        # Test Array with other types
        arr_float = mp.Array('f', [0.0, 1.0, 2.0])
        self.assertEqual(list(arr_float), [0.0, 1.0, 2.0])

    def test_pipe(self):
        """Test Pipe API"""
        # Create pipe
        parent_conn, child_conn = mp.Pipe()

        def send_data(conn):
            conn.send('Hello from child')
            conn.send(42)
            conn.send([1, 2, 3])
            conn.close()

        # Start child process to send data
        p = mp.Process(target=send_data, args=(child_conn,))
        p.start()

        # Receive data from parent process
        self.assertEqual(parent_conn.recv(), 'Hello from child')
        self.assertEqual(parent_conn.recv(), 42)
        self.assertEqual(parent_conn.recv(), [1, 2, 3])

        p.join()

        # Test bidirectional communication
        def send_receive(conn):
            msg = conn.recv()
            conn.send(msg + ' received')

        parent_conn, child_conn = mp.Pipe()
        p = mp.Process(target=send_receive, args=(child_conn,))
        p.start()

        parent_conn.send('Test message')
        self.assertEqual(parent_conn.recv(), 'Test message received')
        p.join()

    def test_manager(self):
        """Test Manager API"""
        # Test shared list
        def modify_list(lst):
            lst.append(4)
            lst[0] = 100

        with mp.Manager() as manager:
            shared_list = manager.list([1, 2, 3])
            self.assertEqual(list(shared_list), [1, 2, 3])

            p = mp.Process(target=modify_list, args=(shared_list,))
            p.start()
            p.join()

            self.assertEqual(list(shared_list), [100, 2, 3, 4])

            # Test shared dictionary
            shared_dict = manager.dict({'a': 1, 'b': 2})
            self.assertEqual(dict(shared_dict), {'a': 1, 'b': 2})

            # Test shared value
            shared_value = manager.Value('i', 0)
            self.assertEqual(shared_value.value, 0)

            # Test shared namespace
            shared_namespace = manager.Namespace()
            shared_namespace.x = 1
            shared_namespace.y = 'test'
            self.assertEqual(shared_namespace.x, 1)
            self.assertEqual(shared_namespace.y, 'test')

    @unittest.skipUnless(
        _check_driver_version(),
        "NPU IPC reduce/rebuild requires driver version >= 25.3.rc1"
    )
    def test_reductions(self):
        """Test torch.multiprocessing.reductions.init_reductions and reduce_tensor APIs"""
        # Test init_reductions - verify it doesn't raise any exception
        mp.reductions.init_reductions()

        # Test reduce_tensor directly for CPU tensor
        # Create a simple CPU tensor
        tensor = torch.tensor([1, 2, 3, 4])
        reduced = mp.reductions.reduce_tensor(tensor)

        # Verify the reduced form is a tuple with expected structure
        self.assertIsInstance(reduced, tuple)
        self.assertEqual(len(reduced), 2)

        # Try to reconstruct the tensor
        constructor, args = reduced
        reconstructed = constructor(*args)

        # Verify reconstruction worked
        self.assertTrue(torch.equal(tensor, reconstructed))
        self.assertEqual(tensor.device, reconstructed.device)
        self.assertEqual(tensor.dtype, reconstructed.dtype)

        # Test with NPU tensor if available
        if torch.npu.is_available():
            mp.set_start_method('spawn', force=True)

            # Verify reduce_tensor returns correct structure
            npu_tensor = torch.tensor([1, 2, 3, 4], dtype=torch.float32, device='npu:0')
            reduced_npu = mp.reductions.reduce_tensor(npu_tensor)
            self.assertIsInstance(reduced_npu, tuple)
            self.assertEqual(len(reduced_npu), 2)

            # Verify NPU tensor cross-process rebuild via reduce_tensor handle
            tensor_queue = mp.Queue()
            result_queue = mp.Queue()
            p = mp.Process(target=_npu_tensor_worker, args=(tensor_queue, result_queue))
            p.start()

            torch.npu.synchronize()
            tensor_queue.put(reduced_npu)

            result = result_queue.get()
            p.join()
            self.assertIsInstance(result, list, str(result) if isinstance(result, str) else "")
            self.assertTrue(torch.equal(npu_tensor.cpu(), torch.tensor(result, dtype=torch.float32)))

    def test_reductions_invalid_input(self):
        """Test reduction APIs with invalid inputs"""
        # Test reduce_tensor with invalid input
        with self.assertRaises(Exception):
            mp.reductions.reduce_tensor(None)

        with self.assertRaises(Exception):
            mp.reductions.reduce_tensor("not a tensor")

        # Test init_reductions multiple times (should be safe)
        mp.reductions.init_reductions()
        mp.reductions.init_reductions()

    @unittest.skipUnless(
        _check_driver_version(),
        "NPU IPC reduce/rebuild requires driver version >= 25.3.rc1"
    )
    def test_rebuild_npu_tensor(self):
        """Rebuild NPU tensors from manually shared storage handles.

        Mirrors test_rebuild_cuda_tensor of native PyTorch (regression test
        of PR #199985 / issue #198305): the same shareable handle may be
        imported for different devices, so the IPC caches must be keyed on
        the importing device. A device-blind key would make the npu:1
        rebuild wrongly reuse the npu:0 mapping (and its premature release
        would invalidate it).
        """
        if not torch_npu.npu.is_available():
            self.skipTest("NPU is not available")
        for expandable in (False, True):
            with self.subTest(expandable=expandable):
                self._rebuild_npu_tensor_case(expandable, peer=False)

    @unittest.skipUnless(
        _check_driver_version(),
        "NPU IPC reduce/rebuild requires driver version >= 25.3.rc1"
    )
    def test_rebuild_npu_tensor_peer(self):
        """Rebuild tensors shared by a producer on npu:0 for both npu:0 and
        npu:1 consumers: the same handle is imported per device."""
        if not torch_npu.npu.is_available():
            self.skipTest("NPU is not available")
        if (
            torch_npu.npu.device_count() < 2
            or not torch_npu.npu.can_device_access_peer(1, 0)
        ):
            self.skipTest("requires peer access from npu:1 to npu:0")
        for expandable in (False, True):
            with self.subTest(expandable=expandable):
                self._rebuild_npu_tensor_case(expandable, peer=True)

    def _rebuild_npu_tensor_case(self, expandable, peer):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        event = ctx.Event()

        proc = ctx.Process(
            target=_share_npu_tensors_worker,
            args=(queue, event, expandable, peer),
        )
        proc.start()

        tensors = []
        try:
            specs, ptr_delta = queue.get(timeout=30)
            handles = [s["storage_handle"] for s in specs]
            handle = handles[0]
            # Sharing storages carved from the same allocation must return
            # the handle of that (base) allocation; ipc_handle_map caches the
            # exported handle per base pointer.
            self.assertEqual(handles, [handle] * len(specs))
            # Handle layout: version byte, type byte ('c' = malloc path,
            # 'e' = expandable-segment path), see ShareableHandleType in
            # NPUCachingAllocator.cpp.
            if expandable:
                # When CANN does not support VMM, the allocator config
                # silently falls back to expandable_segments:False, so the
                # 'c' encoding is possible as well.
                self.assertIn(handle[1:2], (b"c", b"e"))
                if handle[1:2] == b"e":
                    # ShareHeader{segment_size, num_handles} is serialized
                    # right after the version and type bytes.
                    segment_size, num_handles = struct.unpack_from("=QQ", handle, 2)
                    self.assertGreater(segment_size, 0)
                    self.assertGreater(num_handles, 0)
            else:
                self.assertEqual(handle[1:2], b"c")
            for dev in range(2 if peer else 1):
                start = 3 * dev
                tensors.extend(
                    torch_npu.multiprocessing.reductions.rebuild_npu_tensor(
                        **dict(s, storage_device=dev)
                    )
                    for s in specs[start : start + 3]
                )
                # The rebuilt tensors must live on the requested device: a
                # device-blind Python cache would return the npu:0 storage.
                self.assertEqual([t.device.index for t in tensors[start:]], [dev] * 3)
                self.assertEqual(tensors[start:], [1, 1, 1])
                self.assertEqual(
                    tensors[start + 2].data_ptr() - tensors[start].data_ptr(), ptr_delta
                )
                self.assertEqual(
                    tensors[start].untyped_storage()._cdata,
                    tensors[start + 1].untyped_storage()._cdata,
                )
            # A received storage cannot be shared again: _share_npu_ raises
            # "Supported to send NPU tensor received from another process".
            with self.assertRaisesRegex(
                RuntimeError, "received from another process"
            ):
                mp.reductions.reduce_tensor(tensors[0])
            if peer:
                # Releasing the npu:0 imports must not invalidate the npu:1
                # mappings: the C++ cache entry is keyed on (device, handle).
                del tensors[:3]
                self.assertEqual(tensors, [1, 1, 1])
        finally:
            tensors.clear()
            event.set()
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.assertEqual(proc.exitcode, 0)


if __name__ == '__main__':
    run_tests()
