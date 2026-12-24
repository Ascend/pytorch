# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License (the "License");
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
Validate torch.TypedStorage conversions on the selected device.
Extendable torch.TypedStorage.short checks cover numeric source types, boundaries,
empty storage, copy independence, tensor views and invalid arguments.
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestTypedStorageShort(TestCase):
    def _source_dtypes(self):
        return (
            torch.bool, torch.int8, torch.int16, torch.int32, torch.int64,
            torch.uint8, torch.uint16, torch.uint32, torch.uint64,
            torch.float16, torch.bfloat16, torch.float32, torch.float64,
            torch.complex64, torch.complex128,
        )

    def _assert_conversion(self, source, cpu_source, expected):
        storage = source.storage()
        result = storage.short()
        self.assertIsInstance(result, torch.TypedStorage)
        self.assertIsNot(result, storage)
        self.assertEqual(source.dtype, cpu_source.dtype)
        self.assertEqual(result.dtype, torch.int16)
        self.assertEqual(result.device, source.device)
        self.assertEqual(result.size(), len(expected))
        self.assertEqual(result.nbytes(), len(expected) * torch.int16.itemsize)
        actual = result.cpu().tolist()
        self.assertEqual(actual, expected)
        self.assertEqual(actual, cpu_source.storage().short().tolist())
        self.assertEqual(source.cpu().tolist(), cpu_source.tolist())
        return result

    def _check_conversion(self, values, dtype, expected):
        cpu_source = torch.tensor(values, dtype=dtype)
        source = cpu_source.to(device_type)
        result = self._assert_conversion(source, cpu_source, expected)
        return source, result

    def test_short_integral_values(self):
        cases = (
            (torch.int8, [-128, -1, 0, 1, 127]),
            (torch.uint8, [0, 1, 127, 255]),
            (torch.int16, [-32768, -1, 0, 1, 32767]),
            (torch.int32, [-32768, -1, 0, 1, 32767]),
            (torch.int64, [-32768, -1, 0, 1, 32767]),
        )
        for dtype, values in cases:
            with self.subTest(dtype=dtype):
                self._check_conversion(values, dtype, values)

    def test_short_integral_narrowing(self):
        cases = (
            (torch.int32, [-65537, -32769, 32768, 65535, 65536, 65537],
             [-1, 32767, -32768, -1, 0, 1]),
            (torch.int64, [-65537, -32769, 32768, 65535, 65536, 65537],
             [-1, 32767, -32768, -1, 0, 1]),
            (torch.uint16, [0, 32767, 32768, 65535], [0, 32767, -32768, -1]),
            (torch.uint32, [0, 32767, 32768, 65535, 65536, 65537],
             [0, 32767, -32768, -1, 0, 1]),
            (torch.uint64, [0, 32767, 32768, 65535, 65536, 65537],
             [0, 32767, -32768, -1, 0, 1]),
        )
        for dtype, values, expected in cases:
            with self.subTest(dtype=dtype):
                self._check_conversion(values, dtype, expected)

    def test_short_boolean_values(self):
        self._check_conversion([False, True, False], torch.bool, [0, 1, 0])

    def test_short_finite_fractional_values(self):
        values = [-3.75, -1.5, -0.75, -0.0, 0.0, 0.75, 1.5, 3.75]
        expected = [-3, -1, 0, 0, 0, 0, 1, 3]
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype, case="fractional"):
                self._check_conversion(values, dtype, expected)

        # Keep the truncated result representable in int16 for every source dtype.
        cases = (
            (torch.float16, [-32768.0, -32752.0, 32752.0], [-32768, -32752, 32752]),
            (torch.bfloat16, [-32768.0, -32640.0, 32640.0], [-32768, -32640, 32640]),
            (torch.float32, [-32768.75, -32768.0, -32767.75, 32766.75, 32767.75],
             [-32768, -32768, -32767, 32766, 32767]),
            (torch.float64, [-32768.75, -32768.0, -32767.75, 32766.75, 32767.75],
             [-32768, -32768, -32767, 32766, 32767]),
        )
        for dtype, values, expected in cases:
            with self.subTest(dtype=dtype, case="boundary"):
                self._check_conversion(values, dtype, expected)

    def test_short_float64_preserves_truncation_near_integers(self):
        self._check_conversion([-2.99999999, 2.99999999], torch.float64, [-2, 2])

    def test_short_complex_values_discard_imaginary_part(self):
        values = [-3.75 + 2j, -0.75 - 5j, 0 + 3j, 1.5 - 2j, 3.75 + 4j]
        for dtype in (torch.complex64, torch.complex128):
            with self.subTest(dtype=dtype):
                self._check_conversion(values, dtype, [-3, 0, 0, 1, 3])

    def test_short_empty_storage(self):
        for dtype in self._source_dtypes():
            with self.subTest(dtype=dtype):
                self._check_conversion([], dtype, [])

    def test_short_copy_independence(self):
        for dtype in self._source_dtypes():
            with self.subTest(dtype=dtype):
                values = [False, True] if dtype == torch.bool else [0, 2]
                expected = [0, 1] if dtype == torch.bool else [0, 2]
                source, result = self._check_conversion(values, dtype, expected)
                self.assertNotEqual(result.data_ptr(), source.storage().data_ptr())
                result[0] = 9
                self.assertEqual(source.cpu().tolist(), values)
                changed = torch.tensor([1, values[1]], dtype=dtype)
                source.copy_(changed.to(device_type))
                self.assertEqual(source.cpu().tolist(), changed.tolist())
                self.assertEqual(result.cpu().tolist(), [9, expected[1]])

    def test_short_uses_entire_storage_of_tensor_view(self):
        for dtype in self._source_dtypes():
            with self.subTest(dtype=dtype):
                if dtype == torch.bool:
                    values = [False, True, False, True, False, True]
                    expected = [0, 1, 0, 1, 0, 1]
                elif dtype in (torch.complex64, torch.complex128):
                    values = [complex(i + 0.75, i + 1) for i in range(6)]
                    expected = list(range(6))
                elif dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    values = [i + 0.75 for i in range(6)]
                    expected = list(range(6))
                else:
                    values = list(range(6))
                    expected = values
                cpu_base = torch.tensor(values, dtype=dtype)
                base = cpu_base.to(device_type)
                view = base[1::2]
                self.assertEqual(view.numel(), 3)
                self._assert_conversion(view, cpu_base[1::2], expected)
                self.assertEqual(base.cpu().tolist(), cpu_base.tolist())

    def test_short_rejects_arguments(self):
        storage = torch.tensor([1], dtype=torch.int32).to(device_type).storage()
        for value in (None, 1, torch.int16):
            with self.subTest(positional=value):
                with self.assertRaises(TypeError):
                    storage.short(value)
        for kwargs in ({"dtype": torch.int16}, {"non_blocking": False}):
            with self.subTest(keyword=kwargs):
                with self.assertRaises(TypeError):
                    storage.short(**kwargs)


if __name__ == "__main__":
    run_tests()
