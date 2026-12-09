import itertools
import threading
import time
import unittest

import torch
import torch_npu
import torch_npu._inductor  # noqa: F401 - register the NPU Inductor backend
from torch._inductor import config
from torch_npu.testing.testcase import TestCase, run_tests


class ConstantModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.zeros((3, 3), device="npu")

    def forward(self, value):
        return value + self.weight


@unittest.skipUnless(torch.npu.is_available(), "NPU is required")
class TestAotiConstantUpdate(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.value = torch.ones((3, 3), device="npu")
        # Exercise the AOTI constant buffer using the native NPU add kernel.
        with torch.no_grad(), config.patch({
            "always_keep_tensor_constants": True,
            "fallback_by_default": True,
        }):
            cls.so_path = torch._export.aot_compile(ConstantModel(), (cls.value,))
        cls.lhs = torch.randn((4096, 4096), device="npu", dtype=torch.float16)
        cls.rhs = torch.randn_like(cls.lhs)
        cls.workspace = torch.empty_like(cls.lhs)
        torch.mm(cls.lhs, cls.rhs, out=cls.workspace)
        torch.npu.synchronize()

    def test_update_waits_for_source(self):
        stream = torch.npu.current_stream()
        source = torch.full((3, 3), -7.0, device="npu")
        for use_inactive, user_managed, flush in itertools.product((False, True), repeat=3):
            with self.subTest(use_inactive=use_inactive, user_managed=user_managed, flush=flush):
                runner = torch_npu._C._aoti.AOTIModelContainerRunnerNpu(self.so_path, 1, "npu")
                constant_name = next(iter(runner.get_constant_names_to_original_fqns()))
                source.fill_(-7.0)
                stream.synchronize()
                # Delay the source write with earlier work on the same stream.
                for _ in range(16):
                    torch.mm(self.lhs, self.rhs, out=self.workspace)
                source.fill_(13.0)
                # Submit the host queue without waiting for device completion.
                if flush:
                    _ = stream.npu_stream
                runner.update_constant_buffer(
                    {constant_name: source}, use_inactive, True, user_managed
                )
                if use_inactive:
                    runner.swap_constant_buffer()
                output = runner.run([self.value])[0]
                stream.synchronize()
                self.assertEqual(source.cpu(), torch.full((3, 3), 13.0))
                self.assertEqual(output.cpu(), torch.full((3, 3), 14.0))

    def test_python_thread_progress_during_update(self):
        runner = torch_npu._C._aoti.AOTIModelContainerRunnerNpu(self.so_path, 1, "npu")
        name = next(iter(runner.get_constant_names_to_original_fqns()))
        weights = {name: torch.ones_like(self.value)}
        ticks = []
        stop = threading.Event()
        ready = threading.Event()

        def heartbeat():
            ready.set()
            while not stop.wait(0.001):
                ticks.append(time.monotonic())

        worker = threading.Thread(target=heartbeat)
        worker.start()
        try:
            ready.wait()
            for _ in range(64):
                torch.mm(self.lhs, self.rhs, out=self.workspace)
            start = time.monotonic()
            runner.update_constant_buffer(weights, False, True, False)
            end = time.monotonic()
        finally:
            stop.set()
            worker.join()
        self.assertTrue(any(start + 0.001 < tick < end - 0.001 for tick in ticks))


if __name__ == "__main__":
    run_tests()
