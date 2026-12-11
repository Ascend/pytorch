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
        (torch.int64, [-(2**53), 16777217, 2**53 - 1, 2**53, 2**53 + 1]),
        (torch.float16, [-2.5, 0.0, 1.25]),
        (torch.bfloat16, [-2.5, 0.0, 1.25]),
        (torch.float32, [1 + 2**-23, -0.0, float("nan"), float("inf"), -float("inf")]),
        (torch.float64, [1 + 2**-52, 1e300, 1e-300, -0.0, float("nan"), float("inf")]),
        (torch.complex64, [1 + 2j, -3 + 0.5j]),
        (torch.complex128, [complex(1 + 2**-52, 2), complex(1e300, -0.5)]),
    )

    def _check_conversion(self, tensor, reference):
        expected_dtype = torch.float64
        if tensor.device.type == "npu" and reference.dtype != torch.float64:
            expected_dtype = torch.float32
        expected = reference.to(expected_dtype)
        source = tensor.storage()
        self.assertEqual(source.dtype, reference.dtype)

        result = source.double()
        self.assertIsInstance(result, torch.TypedStorage)
        self.assertEqual(result.dtype, expected_dtype)
        self.assertEqual(result.device, source.device)
        self.assertEqual(result.size(), reference.numel())
        self.assertEqual(result.nbytes(), reference.numel() * expected.element_size())

        actual = torch.empty(0, dtype=expected_dtype).set_(result.cpu())
        self.assertTrue(torch.allclose(actual, expected, rtol=0, atol=0, equal_nan=True))
        self.assertEqual(torch.signbit(actual[actual == 0]), torch.signbit(expected[expected == 0]))
        self.assertTrue(torch.equal(tensor.cpu().view(torch.uint8), reference.view(torch.uint8)))
        if reference.numel():
            self.assertNotEqual(result.data_ptr(), source.data_ptr())

    def test_typed_storage_double(self):
        for dtype, values in self.cases:
            with self.subTest(dtype=dtype):
                reference = torch.tensor(values, dtype=dtype)
                self._check_conversion(reference.to(device_type), reference)

    def test_empty_storage(self):
        for dtype, _ in self.cases:
            with self.subTest(dtype=dtype):
                reference = torch.empty(0, dtype=dtype)
                self._check_conversion(torch.empty(0, dtype=dtype, device=device_type), reference)

    def test_invalid_arguments(self):
        storage = torch.empty(0, device=device_type).storage()
        with self.assertRaises(TypeError):
            storage.double(None)
        with self.assertRaises(TypeError):
            storage.double(dtype=torch.float64)

    def test_cpu_path(self):
        for dtype, values in self.cases:
            with self.subTest(dtype=dtype):
                reference = torch.tensor(values, dtype=dtype)
                self._check_conversion(reference.clone(), reference)


if __name__ == "__main__":
    run_tests()
