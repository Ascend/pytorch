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
Validate torch.TypedStorage conversions on NPU.
Cover torch.TypedStorage.double across source dtypes, precision boundaries and empty storages.
NPU dtype-only casts fall back to float32 unless the source is already float64.
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestTypedStorageDouble(TestCase):
    cases = (
        (torch.bool, [False, True]),
        (torch.uint8, [0, 127, 255]),
        (torch.int8, [-128, 0, 127]),
        (torch.int16, [-32768, 0, 32767]),
        (torch.int32, [-16777217, 16777217, 2147483647]),
        (torch.int64, [-(2**53), -16777217, 16777217, 2**53 - 1, 2**53, 2**53 + 1]),
        (torch.float16, [-2.5, 0.0, 1.25]),
        (torch.bfloat16, [-2.5, 0.0, 1.25]),
        (torch.float32, [1.0000001192092896, -0.0, float("nan"), float("inf"), -float("inf")]),
        (torch.float64, [1 + 2**-52, 1e300, 1e-300, -0.0, float("nan"), float("inf")]),
        (torch.complex64, [1 + 2j, -3 + 0.5j]),
        (torch.complex128, [complex(1 + 2**-52, 2), complex(1e300, -0.5)]),
    )

    def _check_conversion(self, tensor):
        before = tensor.cpu().clone()
        expected_dtype = torch.float64
        if tensor.device.type == "npu" and before.dtype != torch.float64:
            expected_dtype = torch.float32
        expected = before.to(expected_dtype)
        source = tensor.storage()
        result = source.double()
        self.assertIsInstance(result, torch.TypedStorage)
        self.assertEqual(result.dtype, expected_dtype)
        self.assertEqual(result.device, source.device)
        self.assertEqual(result.size(), tensor.numel())
        self.assertEqual(result.nbytes(), tensor.numel() * expected.element_size())
        actual = torch.empty(0, dtype=expected_dtype).set_(result.cpu())
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertEqual(torch.signbit(actual), torch.signbit(expected))
        self.assertEqual(source.dtype, tensor.dtype)
        self.assertEqual(tensor.cpu().view(torch.uint8), before.view(torch.uint8))
        if tensor.numel():
            self.assertNotEqual(result.data_ptr(), source.data_ptr())

    def test_typed_storage_double(self):
        for dtype, values in self.cases:
            with self.subTest(dtype=dtype):
                reference = torch.tensor(values, dtype=dtype)
                tensor = reference.to(device_type)
                self.assertEqual(tensor.dtype, dtype)
                self.assertEqual(tensor.cpu(), reference, atol=0, rtol=0)
                self._check_conversion(tensor)

    def test_empty_storage(self):
        for dtype, _ in self.cases:
            with self.subTest(dtype=dtype):
                self._check_conversion(torch.empty(0, dtype=dtype, device=device_type))

    def test_invalid_arguments(self):
        source = torch.empty(0, device=device_type).storage()
        for value in (None, torch.float64, 1, [], {}, "npu"):
            with self.subTest(positional=value):
                with self.assertRaises(TypeError):
                    source.double(value)
        for keyword in ("dtype", "device", "non_blocking"):
            with self.subTest(keyword=keyword):
                with self.assertRaises(TypeError):
                    source.double(**{keyword: None})

    def test_cpu_path(self):
        for dtype, values in self.cases:
            with self.subTest(dtype=dtype):
                self._check_conversion(torch.tensor(values, dtype=dtype))


if __name__ == "__main__":
    run_tests()
