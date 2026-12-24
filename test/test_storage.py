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
Add validation cases for torch.TypedStorage and torch.UntypedStorage on NPU:
1. PyTorch community lacks sufficient and direct API validations for some APIs, so this file is added.
2. This file validates torch.UntypedStorage.fill_, torch.UntypedStorage.float,
   torch.TypedStorage.int, torch.UntypedStorage,
   torch.TypedStorage.byte, torch.TypedStorage.cpu and torch.TypedStorage.short (extendable).
"""
import torch
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_utils import run_tests


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestUntypedStorageFillNPU(TestCase):
    def test_fill_returns_self(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        result = storage.fill_(7)
        self.assertIs(result, storage)

    def test_fill_byte_value(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(7)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [7, 7, 7, 7])

    def test_fill_zero(self):
        storage = torch.full((4,), 5, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(0)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [0, 0, 0, 0])

    def test_fill_empty(self):
        storage = torch.zeros(0, dtype=torch.uint8, device=device_type).untyped_storage()
        result = storage.fill_(3)
        self.assertIs(result, storage)
        self.assertEqual(storage.nbytes(), 0)


    def test_fill_min_byte_value(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(0)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [0, 0, 0, 0])

    def test_fill_max_byte_value(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(255)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [255, 255, 255, 255])

    def test_fill_mid_byte_value(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(127)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [127, 127, 127, 127])

    def test_fill_out_of_range_high(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(256)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [0, 0, 0, 0])

    def test_fill_negative_value(self):
        storage = torch.zeros(4, dtype=torch.uint8, device=device_type).untyped_storage()
        storage.fill_(-1)
        view = torch.tensor([], dtype=torch.uint8, device=device_type).set_(storage)
        self.assertEqual(view.tolist(), [255, 255, 255, 255])


class TestUntypedStorageFloatNPU(TestCase):
    def test_float_returns_typed_storage(self):
        t = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device_type)
        storage = t.untyped_storage()
        result = storage.float()
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result.device.type, device_type)

    def test_float_length_equals_nbytes(self):
        t = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device_type)
        storage = t.untyped_storage()
        result = storage.float()
        self.assertEqual(result.size(), storage.nbytes())

    def test_float_data_correctness(self):
        t = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device_type)
        storage = t.untyped_storage()
        result = storage.float()
        view = torch.tensor([], dtype=torch.float32, device=device_type).set_(result)
        self.assertEqual(view.tolist(), [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0])

    def test_float_empty(self):
        t = torch.zeros(0, dtype=torch.int32, device=device_type)
        storage = t.untyped_storage()
        result = storage.float()
        self.assertEqual(result.size(), 0)


class TestTypedStorage(TestCase):

    def test_int_npu(self):
        # Validate TypedStorage with int for boundary sizes, consistency, and scalar read/write operations.
        for size in [0, 4, 100]:
            cpu_base_storage = torch.TypedStorage(size, dtype=torch.float32, device="cpu")
            npu_base_storage = torch.TypedStorage(size, dtype=torch.float32, device=device_type)
            cpu_storage = cpu_base_storage.int()
            npu_storage = npu_base_storage.int()
            self.assertEqual(npu_storage.size(), cpu_storage.size())
            self.assertEqual(npu_storage.dtype, torch.int)
            self.assertEqual(npu_storage.dtype, cpu_storage.dtype)
            if size > 0:
                cpu_storage.fill_(1)
                npu_storage.copy_(cpu_storage)
                npu_storage[0] = 5
                self.assertEqual(npu_storage[0], 5)


class TestUntypedStorage(TestCase):

    def test_untyped_storage_npu(self):
        # Validate UntypedStorage for boundary sizes, CPU/NPU consistency, and basic data assignment.
        for size in [0, 10, 100]:
            cpu_storage = torch.UntypedStorage(size, device="cpu")
            npu_storage = torch.UntypedStorage(size, device=device_type)
            self.assertEqual(npu_storage.size(), cpu_storage.size())
            if size > 0:
                cpu_storage[0] = 1
                npu_storage.copy_(cpu_storage)
                self.assertEqual(npu_storage[0], 1)


class TestTypedStorageResizeNPU(TestCase):

    def test_typed_storage_resize_larger(self):
        """Verify resize_ increases storage size on NPU."""
        s = torch.FloatStorage(10).npu()
        self.assertEqual(s.size(), 10)
        s.resize_(20)
        self.assertEqual(s.size(), 20)

    def test_typed_storage_resize_smaller(self):
        """Verify resize_ decreases storage size on NPU."""
        s = torch.FloatStorage(20).npu()
        s.resize_(5)
        self.assertEqual(s.size(), 5)

    def test_typed_storage_resize_same(self):
        """Verify resize_ to same size on NPU."""
        s = torch.FloatStorage(10).npu()
        s.resize_(10)
        self.assertEqual(s.size(), 10)

    def test_typed_storage_resize_zero(self):
        """Verify resize_ to zero and back on NPU."""
        s = torch.FloatStorage(10).npu()
        s.resize_(0)
        self.assertEqual(s.size(), 0)
        s.resize_(5)
        self.assertEqual(s.size(), 5)

    def test_typed_storage_resize_different_dtypes(self):
        """Verify resize_ works with different TypedStorage dtypes on NPU."""
        factories = [
            ("FloatStorage", torch.FloatStorage),
            ("LongStorage", torch.LongStorage),
            ("IntStorage", torch.IntStorage),
            ("ByteStorage", torch.ByteStorage),
            ("HalfStorage", torch.HalfStorage),
        ]
        for name, factory in factories:
            s = factory(5).npu()
            s.resize_(10)
            self.assertEqual(s.size(), 10, f"{name}.resize_(10) failed")

    def test_typed_storage_resize_preserves_data_on_shrink(self):
        """Verify resize_ to smaller size preserves remaining data on NPU."""
        s_cpu = torch.FloatStorage(10)
        for i in range(10):
            s_cpu[i] = float(i)
        s = torch.FloatStorage(s_cpu.tolist()).npu()
        s.resize_(5)
        self.assertEqual(s.size(), 5)
        self.assertEqual(s.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_typed_storage_resize_negative_size(self):
        """Verify resize_ raises RuntimeError for negative size on NPU."""
        s = torch.FloatStorage(10).npu()
        with self.assertRaises(RuntimeError):
            s.resize_(-1)

    def test_typed_storage_resize_non_integer_size(self):
        """Verify resize_ raises RuntimeError for non-integer size on NPU."""
        s = torch.FloatStorage(10).npu()
        with self.assertRaises(RuntimeError):
            s.resize_(3.5)


class TestTypedStorageByteNPU(TestCase):
    def test_byte_returns_typed_storage(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.int32, device=device_type).storage()
        result = storage.byte()
        self.assertIsInstance(result, torch.storage.TypedStorage)
        self.assertEqual(result.dtype, torch.uint8)

    def test_byte_device_npu(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.int32, device=device_type).storage()
        result = storage.byte()
        self.assertEqual(result.device.type, device_type)

    def test_byte_data_correctness(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.int32, device=device_type).storage()
        result = storage.byte()
        self.assertEqual(result.tolist(), [1, 2, 3])

    def test_byte_multiple_dtypes(self):
        for dtype in [torch.int8, torch.int32, torch.float32, torch.float16]:
            storage = torch.tensor([1, 2, 3], dtype=dtype, device=device_type).storage()
            result = storage.byte()
            self.assertEqual(result.dtype, torch.uint8)
            self.assertEqual(result.size(), 3)

    def test_byte_does_not_modify_original(self):
        storage = torch.tensor([5, 6, 7], dtype=torch.int32, device=device_type).storage()
        result = storage.byte()
        self.assertEqual(storage.tolist(), [5, 6, 7])
        self.assertEqual(result.tolist(), [5, 6, 7])


class TestTypedStorageCpuNPU(TestCase):
    def test_cpu_returns_typed_storage(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.int32, device=device_type).storage()
        result = storage.cpu()
        self.assertIsInstance(result, torch.storage.TypedStorage)
        self.assertEqual(result.device.type, "cpu")

    def test_cpu_dtype_preserved(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.float32, device=device_type).storage()
        result = storage.cpu()
        self.assertEqual(result.dtype, torch.float32)

    def test_cpu_data_correctness(self):
        storage = torch.tensor([1, 2, 3], dtype=torch.int32, device=device_type).storage()
        result = storage.cpu()
        self.assertEqual(result.tolist(), [1, 2, 3])

    def test_cpu_size_preserved(self):
        storage = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device_type).storage()
        result = storage.cpu()
        self.assertEqual(result.size(), 5)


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
