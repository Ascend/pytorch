#!/usr/bin/env python3
import unittest
import collections
import multiprocessing
import threading
import sys
import os
from subprocess import check_output
import subprocess
import textwrap

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.common_utils import SupportedDevices, SkipIfNotGteCANNVersion
from torch_npu.utils.collect_env import get_cann_version


class TorchNPUDeviceTestCase(TestCase):
    def test_npu_current_device(self):
        res = torch_npu.npu.current_device()
        self.assertIsInstance(res, int)

    @skipIfUnsupportMultiNPU(2)
    def test_npu_can_device_access_peer_multi_npu(self):
        res = torch_npu.npu.can_device_access_peer(0, 1)
        self.assertEqual(res, True)

    def test_npu_can_device_access_peer(self):
        res = torch_npu.npu.can_device_access_peer(0, 0)
        self.assertEqual(res, False)
        with self.assertRaisesRegex(AssertionError, "Invalid device id"):
            torch_npu.npu.can_device_access_peer(-1, 0)
        with self.assertRaisesRegex(AssertionError, "Invalid peer device id"):
            torch_npu.npu.can_device_access_peer(0, -1)

    def test_npu_device(self):
        res = torch_npu.npu.device("npu:0")
        self.assertIsInstance(res, torch_npu.npu.device)

    def test_npu_device_count(self):
        res = torch_npu.npu.device_count()
        self.assertIsInstance(res, int)

    def test_npu_device_of(self):
        x = torch.Tensor([1, 2, 3]).to("npu")
        res = torch_npu.npu.device_of(x)
        self.assertIsInstance(res, torch_npu.npu.device_of)

    def test_npu_get_device_name(self):
        res = torch_npu.npu.get_device_name(0)
        self.assertIsInstance(res, str)
        res = torch_npu.npu.get_device_name()
        self.assertIsInstance(res, str)
        res = torch_npu.npu.get_device_name("npu:0")
        self.assertIsInstance(res, str)
        device = torch.device("npu:0")
        res = torch_npu.npu.get_device_name(device)
        self.assertIsInstance(res, str)

    def test_npu_get_device_properties(self):
        props = torch_npu.npu.get_device_properties(0)
        self.assertIsInstance(props.name, str)
        self.assertIsInstance(props.total_memory, int)
        self.assertIsInstance(props.cube_core_num, int)
        self.assertIsInstance(props.vector_core_num, int)
        self.assertIsInstance(props.L2_cache_size, int)
        # ubuf_size is None when the current product/CANN combination does
        # not support the UBUF attribute; otherwise it is a positive
        # byte count.
        ubuf_size = props.ubuf_size
        if ubuf_size is not None:
            self.assertIsInstance(ubuf_size, int)
            self.assertGreater(ubuf_size, 0)

    def test_npu_get_unsupported_device_properties(self):
        props = torch_npu.npu.get_device_properties(0)
        unsupported_fields = [
            'major', 'minor', 'is_multi_gpu_board', 'is_integrated',
            'max_threads_per_multi_processor', 'warp_size', 'regs_per_multiprocessor', 'gcnArchName'
        ]
        for field in unsupported_fields:
            try:
                value = getattr(props, field)
                self.assertIsNone(value, msg=f"Field '{field}' should return None for NPU, but got {value}.")
            except Exception as e:
                self.fail(f"Accessing unsupported field '{field}' raised unexpected exception: {type(e).__name__}")

    def test_npu_get_device_capability(self):
        res = torch_npu.npu.get_device_capability()
        self.assertEqual(res, None)
        res = torch_npu.npu.get_device_capability(0)
        self.assertEqual(res, None)
        name = torch_npu.npu.get_device_properties(0).name
        res = torch_npu.npu.get_device_capability(name)
        self.assertEqual(res, None)
        device = torch_npu.npu.device("npu")
        res = torch_npu.npu.get_device_capability(device)
        self.assertEqual(res, None)

    def test_npu_get_device_capability_env_var(self):
        old_value = os.environ.get("TORCH_NPU_DEVICE_CAPABILITY")
        try:
            os.environ["TORCH_NPU_DEVICE_CAPABILITY"] = "9.0"
            res = torch_npu.npu.get_device_capability()
            self.assertEqual(res, (9, 0))

            os.environ["TORCH_NPU_DEVICE_CAPABILITY"] = "8.0"
            res = torch_npu.npu.get_device_capability(0)
            self.assertEqual(res, (8, 0))
            device = torch_npu.npu.device("npu")
            res = torch_npu.npu.get_device_capability(device)
            self.assertEqual(res, (8, 0))

            os.environ["TORCH_NPU_DEVICE_CAPABILITY"] = "8.a"
            res = torch_npu.npu.get_device_capability()
            self.assertEqual(res, None)
        finally:
            if old_value is None:
                os.environ.pop("TORCH_NPU_DEVICE_CAPABILITY", None)
            else:
                os.environ["TORCH_NPU_DEVICE_CAPABILITY"] = old_value

    def test_npu_mem_get_info(self):
        before_free_memory, before_total_memory = torch_npu.npu.mem_get_info(0)
        torch.randn(1024 * 1024 * 1024, device='npu:0')
        torch_npu.npu.synchronize()
        after_free_memory, after_total_memory = torch_npu.npu.mem_get_info(0)
        self.assertEqual(before_total_memory, after_total_memory)

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    def test_set_device_res_limit(self):
        origin_called = getattr(torch_npu.npu.set_device_limit, "called", None)
        ans_dict = {'cube_core_num': 12, 'vector_core_num': 24}
        try:
            torch_npu.npu.set_device_limit.called = False
            torch.npu.set_device_limit(torch.npu.current_device(), 12, 24)
            self.assertEqual(ans_dict, torch.npu.get_device_limit(torch.npu.current_device()))
        finally:
            if origin_called is not None:
                torch_npu.npu.set_device_limit.called = origin_called

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    def test_set_stream_res_limit(self):
        origin_called = getattr(torch_npu.npu.set_device_limit, "called", None)
        ans_dict_1 = {'cube_core_num': 13, 'vector_core_num': 25}
        ans_dict_2 = {'cube_core_num': 14, 'vector_core_num': 26}
        ans_dict_3 = {'cube_core_num': 12, 'vector_core_num': 24}
        try:
            torch_npu.npu.set_device_limit.called = False
            torch.npu.set_device_limit(torch.npu.current_device(), 12, 24)
            stream1 = torch.npu.current_stream()
            stream2 = torch.npu.Stream()
            torch.npu.set_stream_limit(stream1, 13, 25)
            torch.npu.set_stream_limit(stream2, 14, 26)
            self.assertEqual(ans_dict_1, torch.npu.get_stream_limit(stream1))
            self.assertEqual(ans_dict_2, torch.npu.get_stream_limit(stream2))
            torch.npu.reset_stream_limit(stream1)
            self.assertEqual(ans_dict_3, torch.npu.get_stream_limit(stream1))
        finally:
            if origin_called is not None:
                torch_npu.npu.set_device_limit.called = origin_called

    def test_set_device_limit_device_type_check(self):
        invalid_devices = ["0", 0.0, None, True, False]
        origin_called = getattr(torch_npu.npu.set_device_limit, "called", None)

        try:
            for device in invalid_devices:
                with self.subTest(device=device):
                    if hasattr(torch_npu.npu.set_device_limit, "called"):
                        torch_npu.npu.set_device_limit.called = False

                    with self.assertRaisesRegex(TypeError, "device must be an int"):
                        torch_npu.npu.set_device_limit(device)
        finally:
            if origin_called is not None:
                torch_npu.npu.set_device_limit.called = origin_called

    def test_get_device_limit_device_type_check(self):
        invalid_devices = ["0", 0.0, None, True, False]

        for device in invalid_devices:
            with self.subTest(device=device):
                with self.assertRaisesRegex(TypeError, "device must be an int"):
                    torch_npu.npu.get_device_limit(device)

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    def test_set_device_res_limit_from_env(self):
        code = """
import torch
import torch_npu
torch.npu.set_device(0)
ans = torch.npu.get_device_limit(torch.npu.current_device())
assert ans == {"cube_core_num": 8, "vector_core_num": 16}, f"Unexpected: {ans}"
"""
        env = os.environ.copy()
        env["NPU_DEVICE_LIMIT"] = "8,16"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0,
                         f"Subprocess failed with stderr: {proc.stderr}")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    def test_set_device_res_limit_from_env_invalid(self):
        invalid_values = [
            "invalid",
            "-2,16",
            "8,-2",
            "-2,-2",
            "-1,-1",
            "8,16abc",
            "8,abc16",
            "8,16x",
            "8, 16trailing",
        ]
        for val in invalid_values:
            with self.subTest(env_val=val):
                env = os.environ.copy()
                env["NPU_DEVICE_LIMIT"] = val
                proc = subprocess.run(
                    [sys.executable, "-c", "import torch; import torch_npu; torch.npu.set_device(0)"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, 0,
                                 f"Subprocess should not crash, val={val}, stderr: {proc.stderr}")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    @skipIfUnsupportMultiNPU(2)
    def test_set_device_res_limit_from_env_partial_invalid(self):
        """Test that when env value has valid first but invalid second (e.g. "8,abc"),
        NO device limit is set on any device (the partially parsed value should not leak)."""
        code = """
import torch
import torch_npu
torch.npu.set_device(0)
ans0 = torch_npu.npu.get_device_limit(0)

# Initialize device 1 via stream (LazySetDevice)
stream = torch_npu.npu.Stream(device=torch.device("npu:1"))
with torch_npu.npu.stream(stream):
    ans1 = torch_npu.npu.get_device_limit(1)

# The cube_core_num should NOT be partially set to 8 on either device.
# The invalid value should cause the entire setting to be skipped.
assert ans0["cube_core_num"] != 8, \
    f"Device 0 cube_core_num should not be 8, but got: {ans0}"
assert ans1["cube_core_num"] != 8, \
    f"Device 1 cube_core_num should not be 8, but got: {ans1}"
"""
        env = os.environ.copy()
        env["NPU_DEVICE_LIMIT"] = "8,abc"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0,
                         f"Subprocess failed with stderr: {proc.stderr}")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    def test_set_device_res_limit_from_env_via_lazy_set_device(self):
        # Trigger LazySetDevice via stream op instead of explicit set_device
        code = """
import torch
import torch_npu
# Use stream to trigger LazySetDevice (not explicit set_device)
s = torch_npu.npu.Stream()
with torch_npu.npu.stream(s):
    pass
ans = torch_npu.npu.get_device_limit(torch_npu.npu.current_device())
assert ans == {"cube_core_num": 8, "vector_core_num": 16}, f"Unexpected: {ans}"
"""
        env = os.environ.copy()
        env["NPU_DEVICE_LIMIT"] = "8,16"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0,
                         f"Subprocess failed with stderr: {proc.stderr}")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    @SkipIfNotGteCANNVersion("9.2.0")
    @skipIfUnsupportMultiNPU(2)
    def test_set_device_res_limit_from_env_multi_device(self):
        code = """
import torch
import torch_npu
torch.npu.set_device(0)
ans0 = torch_npu.npu.get_device_limit(0)

# Initialize device 1 via stream (LazySetDevice)
stream = torch_npu.npu.Stream(device=torch.device("npu:1"))
with torch_npu.npu.stream(stream):
    ans1 = torch_npu.npu.get_device_limit(1)

assert ans0 == {"cube_core_num": 8, "vector_core_num": 16}, f"Device 0: {ans0}"
assert ans1 == {"cube_core_num": 8, "vector_core_num": 16}, f"Device 1: {ans1}"
"""
        env = os.environ.copy()
        env["NPU_DEVICE_LIMIT"] = "8,16"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0,
                         f"Subprocess failed with stderr: {proc.stderr}")


class TorchNPUMemoryApiTestCase(TestCase):
    def test_npu_memory_stats(self):
        res = torch_npu.npu.memory_stats()
        self.assertIsInstance(res, collections.OrderedDict)

    def test_memory_stats_no_closure_cycle(self):
        """Guard against self-referential closures in memory_stats helpers.

        A recursive helper nested inside memory_stats/host_memory_stats resolves
        its own name through closure cells, creating a reference cycle that
        leaks ~20KB per call when gc is disabled. Recursive helpers must be
        defined at module level so the recursive name resolves through globals.
        """
        import torch_npu.npu.memory as npu_memory

        for func in (npu_memory.memory_stats, npu_memory.host_memory_stats):
            nested_codes = [c for c in func.__code__.co_consts
                            if hasattr(c, "co_freevars")]
            for code in nested_codes:
                self.assertNotIn(
                    code.co_name, code.co_freevars,
                    f"{func.__name__}: nested function {code.co_name} captures "
                    f"itself via closure cells (reference cycle); recursive "
                    f"helpers must be module-level")

        # The module-level helper resolves its recursive name through globals
        # and must not capture any closure cells.
        self.assertEqual(
            npu_memory._recurse_add_to_result.__code__.co_freevars, ())

    def test_npu_memory_summary(self):
        res = torch_npu.npu.memory_summary()
        self.assertIsInstance(res, str)

    def test_npu_memory_snapshot(self):
        res = torch_npu.npu.memory_snapshot()
        self.assertIsInstance(res, list)

    def test_npu_memory_allocated(self):
        res = torch_npu.npu.memory_allocated()
        self.assertIsInstance(res, int)

    def test_npu_max_memory_allocated(self):
        res = torch_npu.npu.max_memory_allocated()
        self.assertIsInstance(res, int)

    def test_npu_reset_max_memory_allocated(self):
        res = torch_npu.npu.reset_max_memory_allocated()
        self.assertIsNone(res)

    def test_npu_memory_reserved(self):
        res = torch_npu.npu.memory_reserved()
        self.assertIsInstance(res, int)

    def test_npu_max_memory_reserved(self):
        res = torch_npu.npu.max_memory_reserved()
        self.assertIsInstance(res, int)

    def test_npu_memory_cached(self):
        res = torch_npu.npu.memory_cached()
        self.assertIsInstance(res, int)

    def test_npu_max_memory_cached(self):
        res = torch_npu.npu.max_memory_cached()
        self.assertIsInstance(res, int)

    def test_npu_reset_max_memory_cached(self):
        res = torch_npu.npu.reset_max_memory_cached()
        self.assertIsNone(res)


class TorchNPUSyncApiTestCase(TestCase):
    def test_set_sync_debug_mode(self):
        with self.assertRaisesRegex(RuntimeError, "invalid value of debug_mode, expected one of 0,1,2"):
            torch.npu.set_sync_debug_mode(-1)
        with self.assertRaisesRegex(RuntimeError, "invalid value of debug_mode, expected one of `default`, `warn`, `error`"):
            torch.npu.set_sync_debug_mode("unexpected")

    def test_get_sync_debug_mode(self):
        res = torch.npu.get_sync_debug_mode()
        self.assertEqual(res, 0)
        torch.npu.set_sync_debug_mode(1)
        res = torch.npu.get_sync_debug_mode()
        self.assertEqual(res, 1)
        torch.npu.set_sync_debug_mode('error')
        res = torch.npu.get_sync_debug_mode()
        self.assertEqual(res, 2)
        with self.assertRaisesRegex(RuntimeError, "invalid value of debug_mode, expected one of 0,1,2"):
            torch.npu.set_sync_debug_mode(3)
        res = torch.npu.get_sync_debug_mode()
        self.assertEqual(res, 2)


class TorchNPUApiTestCase(TestCase):
    def test_npu_current_stream(self):
        res = torch_npu.npu.current_stream()
        self.assertIsInstance(res, torch_npu.npu.streams.Stream)

    def test_npu_default_stream(self):
        res = torch_npu.npu.default_stream()
        self.assertIsInstance(res, torch_npu.npu.streams.Stream)

    def test_npu_current_blas_handle(self):
        res = torch_npu.npu.current_blas_handle()
        self.assertIsNone(res)

    def test_npu_init(self):
        self.assertIsNone(torch_npu.npu.init())

    def test_npu_is_available(self):
        res = torch_npu.npu.is_available()
        self.assertIsInstance(res, bool)

    def test_npu_is_initialized(self):
        res = torch_npu.npu.is_initialized()
        self.assertIsInstance(res, bool)

    def test_npu_stream(self):
        s = torch_npu.npu.current_stream()
        res = torch_npu.npu.stream(s)
        self.assertIsInstance(res, torch_npu.npu.utils.StreamContext)

    def test_npu_streamcontext(self):
        s = torch_npu.npu.current_stream()

        def thread_func():
            res1 = torch_npu.npu.Stream()
            res2 = torch_npu.npu.Stream()
            with torch_npu.npu.stream(res1) as current:
                self.assertEqual(torch_npu.npu.current_stream(), res1)
            with torch_npu.npu.stream(res2) as current:
                self.assertEqual(torch_npu.npu.current_stream(), res2)
            with torch_npu.npu.stream(res1) as current:
                self.assertEqual(torch_npu.npu.current_stream(), res1)
            with torch_npu.npu.stream(res2) as current:
                self.assertEqual(torch_npu.npu.current_stream(), res2)

        thread = threading.Thread(target=thread_func)
        thread.start()
        thread.join()
        self.assertEqual(torch_npu.npu.current_stream(), s)

    def test_npu_synchronize(self):
        res = torch_npu.npu.synchronize()
        self.assertIsNone(res)

    def test_npu_stream_class(self):
        s = torch_npu.npu.Stream()
        self.assertIsInstance(s, torch_npu.npu.Stream)

    def test_npu_stream_record_evnet(self):
        s = torch_npu.npu.current_stream()
        res = s.record_event()
        self.assertIsInstance(res, torch_npu.npu.Event)

    def test_npu_stream_synchronize(self):
        s = torch_npu.npu.current_stream()
        self.assertIsNone(s.synchronize())

    def test_npu_stream_wait_event(self):
        s = torch_npu.npu.current_stream()
        e = torch_npu.npu.Event()
        self.assertIsNone(s.wait_event(e))

    @unittest.skip("skip test_npu_stream_query now")
    def test_npu_stream_query(self):
        t = torch.ones(4096, 4096).npu()
        s = torch_npu.npu.current_stream()
        # .npu() is synchronous interface, all the work has been completed.
        self.assertEqual(s.query(), True)
        t = torch.ones(4096, 4096, device='npu')
        # .ones() op asynchronous execution，work is not completed when Stream.query()
        self.assertEqual(s.query(), False)

    def test_npu_event(self):
        # The old CANN and HDK do not support IPC events, so the interprocess=True parameter is not specified here.
        res = torch_npu.npu.Event(enable_timing=True, blocking=True)
        self.assertIsInstance(res, torch_npu.npu.Event)

    def test_npu_event_elapsed_time(self):
        start_event = torch_npu.npu.Event(enable_timing=True)
        end_event = torch_npu.npu.Event(enable_timing=True)
        start_event.record()
        end_event.record()
        res = start_event.elapsed_time(end_event)
        self.assertIsInstance(res, float)

    def test_npu_event_recorded_time(self):
        event_1 = torch_npu.npu.Event(enable_timing=True)
        event_1.record()
        event_2 = torch_npu.npu.Event(enable_timing=True)
        event_2.record()
        try:
            time_stamp_1 = event_1.recorded_time()
        except RuntimeError as e:
            self.assertIn("Failed to find function aclrtEventGetTimestamp", str(e), f"{e}")
        except Exception as e:
            self.fail(f"{e}")
        else:
            self.assertIsInstance(time_stamp_1, int)
            self.assertGreater(time_stamp_1, 0)
            time_stamp_2 = event_2.recorded_time()
            self.assertIsInstance(time_stamp_2, int)
            self.assertGreater(time_stamp_2, 0)
            self.assertGreater(time_stamp_2, time_stamp_1)

    def test_npu_event_query(self):
        event = torch_npu.npu.Event()
        res = event.query()
        self.assertIsInstance(res, bool)

    def test_npu_event_record(self):
        event = torch_npu.npu.Event()
        self.assertIsNone(event.record())

    def test_npu_event_synchronize(self):
        event = torch_npu.npu.Event()
        self.assertIsNone(event.synchronize())

    def test_npu_event_wait(self):
        event = torch_npu.npu.Event()
        self.assertIsNone(event.wait())

    def test_npu_empty_cache(self):
        self.assertIsNone(torch_npu.npu.empty_cache())

    def test_npu_get_aclnn_version(self):
        res = torch_npu.npu.aclnn.version()
        self.assertEqual(res, None)

    def test_lazy_init_retries_after_reentrant_callback_failure(self):
        # Start with a fresh native initialization flag and an empty device context.
        script = textwrap.dedent("""
            import unittest
            import torch_npu

            npu = torch_npu.npu
            get_device = torch_npu._C._npu_getDevice
            devices = []

            def callback():
                devices.append(get_device())
                if len(devices) == 1:
                    raise RuntimeError("deferred callback failed")

            npu._lazy_call(callback)
            check = unittest.TestCase()
            with check.assertRaisesRegex(npu._DeferredNpuCallError, "deferred callback failed"):
                get_device()
            check.assertFalse(npu.is_initialized())

            device = get_device()
            check.assertTrue(npu.is_initialized())
            check.assertEqual(devices, [device, device])
        """)
        subprocess.run([sys.executable, "-c", script], check=True, timeout=60)

    def test_lazy_init(self):
        def run(queue):
            try:
                a = torch.tensor([2]).to('npu:0')
            except Exception as e:
                queue.put(e)

        torch_npu.npu.current_device()
        with self.assertRaisesRegex(RuntimeError, "Cannot re-initialize NPU in forked subprocess"):
            result_queue = multiprocessing.Queue()
            p = multiprocessing.Process(target=run, args=(result_queue,))
            p.start()
            p.join(timeout=100)
            if not result_queue.empty():
                raise result_queue.get()

    def test_npu_device_count_without_visible_devices(self):
        test_script = "import torch; import torch_npu; \
        count1 = torch.npu.device_count(); count2 = torch_npu._C._npu_getDeviceCount(); print(count1 == count2)"
        rc = check_output([sys.executable, '-c', test_script]).decode("ascii").strip()
        self.assertEqual(rc, "True")

    @skipIfUnsupportMultiNPU(2)
    def test_npu_device_count_with_visible_devices(self):
        for var in ['', ',', ' ,', ', ', '0,', ',0', '0, ', '0, 1', '0 ,1', '0,1', '0,32,1', '0,32,0', '0,0', '0,1,1',
                    'npu0', '1,0']:
            test_script = f"""\
import os
import torch
import torch_npu
os.environ['ASCEND_RT_VISIBLE_DEVICES'] = '{var}'
count1 = torch.npu.device_count()
count2 = torch_npu._C._npu_getDeviceCount()
print(count1 == count2)
"""
            rc = check_output([sys.executable, '-c', test_script]).decode("ascii").strip()
            self.assertEqual(rc, "True")

    @unittest.skip("CANN rts bug")
    def test_npu_lazy_init(self):
        """ Validate that no NPU calls are made during `import torch_npu` call or `torch.npu.device_count()` call"""
        VISIBLE_DEVICES = "ASCEND_RT_VISIBLE_DEVICES"
        # Check that `rts` was not called during the import
        # By using torch_npu._C._npu_getDeviceCount() because it will not change if `rts` was called
        # torch_npu.npu.device_count() will parses ASCEND_RT_VISIBLE_DEVICES and will change along with it
        test_script = f""""\
import os; import torch
import torch_npu
os.environ['{VISIBLE_DEVICES}']='32'
print(torch_npu._C._npu_getDeviceCount())
"""
        rc = check_output([sys.executable, "-c", test_script]).decode("ascii").strip()
        self.assertEqual(rc, "0")

        test_script = f"""\
import os
import torch
import torch_npu
torch.npu.device_count()
os.environ['{VISIBLE_DEVICES}']='32'
print(torch_npu._C._npu_getDeviceCount())
"""
        rc = check_output([sys.executable, "-c", test_script]).decode("ascii").strip()
        self.assertEqual(rc, "0")

    @skipIfUnsupportMultiNPU(2)
    def test_device_count_not_cached_pre_init(self):
        visible_devices = "ASCEND_RT_VISIBLE_DEVICES"
        test_script = f"""\
import torch
import torch_npu
import os
r1 = torch.npu.device_count()
os.environ['{visible_devices}'] = '0'
r2 = torch.npu.device_count()
torch.empty(10, device='npu')
print(f"{{r1}}, {{r2}}")
"""

        r = (
            check_output([sys.executable, "-c", test_script])
            .decode("ascii")
            .strip()
        )

        x = torch.npu.device_count()
        self.assertEqual(f"{x}, 1", r)

    @unittest.skipIf(get_cann_version() <= "8.5.RC1", "CANN doesn't support now.")
    def test_set_op_timeout_ms(self):
        try:
            torch_npu.npu.set_op_timeout_ms(1000)
        except Exception as e:
            self.fail(f"Unexpected exception raised for valid timeout: {e}")

    def test_set_op_timeout_ms_invalid_arg(self):
        try:
            torch_npu.npu.set_op_timeout_ms(-1)
            self.fail("Expected exception not raised for negative timeout value")
        except Exception as e:
            self.assertIn("can't convert negative value to unsigned int", str(e), f"{e}")

        try:
            torch_npu.npu.set_op_timeout_ms(2**32)
            self.fail("Expected exception not raised for large timeout value")
        except Exception as e:
            self.assertIn("Overflow when unpacking", str(e), f"{e}")

    def test_use_compatible_impl(self):
        old_enabled = torch_npu.npu.are_compatible_impl_enabled()
        torch_npu.npu.use_compatible_impl(True)
        self.assertTrue(torch_npu.npu.are_compatible_impl_enabled() is True)
        torch_npu.npu.use_compatible_impl(old_enabled)


if __name__ == "__main__":
    run_tests()
