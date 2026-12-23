# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Add validation cases for torch.autograd.profiler_util.Kernel on NPU:

1. PyTorch community lacks direct tests for profiler_util.Kernel.
2. Kernel(name, device, duration) entries are attached to CPU-side operator
   events (FunctionEvent.kernels). Kernel.device is not filled in on its own:
   it is copied from the device_index of the event the timing was derived
   from, and that source depends on the profiler mode:

   * profile(use_device="npu") (marker-only fallback): the timing is derived
     from the CPU-side operator event itself, so device is the device_index of
     that operator event. Kineto identifies CPU-side events by process id,
     i.e. this value is a PID and must not be read as an NPU index.
   * profile(use_device="npu", use_kineto=True) (native tracing): only the
     device-side events (DeviceType.PrivateUse1) carry a real NPU index, which
     must match the NPU holding the inputs.

Note: the profiler cases need a real NPU device and are skipped automatically
when NPU is unavailable; the remaining cases only rely on the plain namedtuple.
"""

import os
import unittest

import torch
import torch_npu
from torch.autograd import DeviceType
from torch.autograd.profiler import profile
from torch.autograd.profiler_util import FunctionEvent, Kernel
from torch.testing._internal.common_utils import run_tests, TestCase


class TestProfilerUtilKernel(TestCase):

    @staticmethod
    def _profile_mm(**profile_kwargs):
        # Warm up first so that lazy initialization is not profiled.
        x = torch.randn(10, 10, device="npu")
        y = torch.randn(10, 10, device="npu")
        torch.mm(x, y)
        torch.npu.synchronize()

        with profile(use_device="npu", **profile_kwargs) as prof:
            torch.mm(x, y)
            torch.npu.synchronize()
        return x, prof

    @staticmethod
    def _attached_kernels(prof):
        # Return (operator event, kernel) pairs of the profiler result.
        return [
            (event, kernel)
            for event in prof.function_events
            for kernel in event.kernels
        ]

    def _assert_kernel_device_semantics(self, kernels, npu_index):
        # Kernel.device mirrors the device_index of the event the timing was
        # derived from.
        for event, kernel in kernels:
            self.assertIsInstance(kernel, Kernel)
            self.assertIsInstance(kernel.device, int)
            # Kernels are only attached to CPU-side operator events.
            self.assertEqual(event.device_type, DeviceType.CPU)
            if event.is_legacy:
                # Marker-only fallback: derived from the operator event itself.
                self.assertEqual(kernel.name, event.name)
                self.assertEqual(kernel.device, event.device_index)
                self.assertGreater(kernel.duration, 0)
            else:
                # Native tracing: derived from a device-side event.
                self.assertEqual(kernel.device, npu_index)

    @unittest.skipIf(not torch_npu.npu.is_available(), "skip when NPU is unavailable")
    def test_kernel_device_from_profiler(self):
        x, prof = self._profile_mm()
        kernels = self._attached_kernels(prof)

        mm_kernels = [kernel for event, kernel in kernels if event.name == "aten::mm"]
        self.assertTrue(mm_kernels, "Expected a kernel attached to aten::mm")

        self._assert_kernel_device_semantics(kernels, x.device.index)

        fallback_devices = {kernel.device for event, kernel in kernels if event.is_legacy}
        self.assertTrue(fallback_devices, "Expected at least one fallback kernel")

        # The device of a fallback kernel is the device_index of the CPU-side
        # operator event, which Kineto fills with the process id. It is a PID,
        # not the index of the NPU that executed the operator.
        self.assertEqual(
            fallback_devices,
            {os.getpid()},
            "Kernel.device of a fallback kernel must be the PID of the operator event",
        )

    @unittest.skipIf(not torch_npu.npu.is_available(), "skip when NPU is unavailable")
    def test_kernel_device_from_device_events(self):
        x, prof = self._profile_mm(use_kineto=True)
        npu_index = x.device.index

        device_events = [
            event
            for event in prof.function_events
            if event.device_type == DeviceType.PrivateUse1
        ]
        if not device_events:
            self.skipTest("skip when the kineto NPU backend reports no device-side event")

        # Only device-side events carry a real device index, and it must be the
        # NPU where the inputs live.
        for event in device_events:
            self.assertEqual(
                event.device_index,
                npu_index,
                "Device-side events must report the NPU holding the inputs",
            )

        self._assert_kernel_device_semantics(self._attached_kernels(prof), npu_index)

    def test_kernel_basic_fields(self):
        kernel = Kernel(name="add", device=0, duration=10)

        self.assertEqual(kernel.name, "add")
        self.assertEqual(kernel.device, 0)
        self.assertEqual(kernel.duration, 10)

    def test_kernel_index_access(self):
        kernel = Kernel(name="mm", device=1, duration=100)

        self.assertEqual(kernel[0], "mm")
        self.assertEqual(kernel[1], 1)
        self.assertEqual(kernel[2], 100)

    def test_kernel_device_boundary(self):
        kernel_cpu = Kernel(name="op", device=-1, duration=0)
        self.assertEqual(kernel_cpu.device, -1)

        kernel_npu = Kernel(name="op", device=0, duration=0)
        self.assertEqual(kernel_npu.device, 0)

    def test_kernel_device_from_append_kernel(self):
        # A kernel attached with the device index of a device-side event
        # reports exactly that index.
        event = FunctionEvent(id=0, name="aten::mm", thread=0, start_us=0, end_us=10)
        event.append_kernel("matmul", 0, 5)

        self.assertEqual(event.kernels, [Kernel(name="matmul", device=0, duration=5)])


if __name__ == "__main__":
    run_tests()
