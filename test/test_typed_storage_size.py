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

"""Add validation cases for Storage APIs on NPU.

1. PyTorch community lacks focused coverage of some Storage API boundaries.
2. This file validates torch.TypedStorage.size (extendable).
"""

import warnings

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


device_type = "npu"

DTYPES = (
    torch.bool,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e8m0fnu,
    torch.float4_e2m1fn_x2,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex32,
    torch.complex64,
    torch.complex128,
)


class TestTypedStorageSize(TestCase):

    def setUp(self):
        super().setUp()
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires NPU")
        context = warnings.catch_warnings()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        warnings.filterwarnings("ignore", message=r"TypedStorage is deprecated.*", category=UserWarning)

    def test_typed_storage_size_from_tensor(self):
        for dtype in DTYPES:
            for numel in (0, 1, 7):
                tensor = torch.empty(numel, dtype=dtype, device=device_type)
                storage = tensor.storage()
                self.assertIsInstance(storage, torch.TypedStorage)
                self.assertEqual(storage.device.type, "npu")
                size = storage.size()
                self.assertIsInstance(size, int)
                self.assertEqual(size, numel)
                self.assertEqual(size, len(storage))
                self.assertEqual(size, tensor.untyped_storage().nbytes() // storage.element_size())

    def test_typed_storage_size_direct_construction(self):
        for dtype in DTYPES:
            storage = torch.TypedStorage(5, dtype=dtype, device=device_type)
            self.assertEqual(storage.device.type, "npu")
            self.assertEqual(storage.size(), 5)
            empty = torch.TypedStorage(dtype=dtype, device=device_type)
            self.assertEqual(empty.size(), 0)

    def test_typed_storage_size_of_view_is_whole_storage(self):
        base = torch.arange(12, dtype=torch.float32).to(device_type)
        view = base[3:7]
        self.assertEqual(view.numel(), 4)
        self.assertEqual(view.storage().size(), 12)
        self.assertEqual(base[3:3].storage().size(), 12)
        reshaped = base.view(3, 4).t()
        self.assertEqual(reshaped.storage().size(), 12)

    def test_typed_storage_size_matches_cpu(self):
        for dtype in DTYPES:
            cpu_storage = torch.empty(9, dtype=dtype).storage()
            npu_storage = torch.empty(9, dtype=dtype, device=device_type).storage()
            self.assertEqual(npu_storage.device.type, "npu")
            self.assertEqual(npu_storage.size(), cpu_storage.size())

    def test_typed_storage_size_after_resize(self):
        storage = torch.TypedStorage(4, dtype=torch.float32, device=device_type)
        storage.resize_(10)
        self.assertEqual(storage.size(), 10)
        storage.resize_(2)
        self.assertEqual(storage.size(), 2)
        storage.resize_(0)
        self.assertEqual(storage.size(), 0)

    def test_typed_storage_size_warns_deprecation(self):
        storage = torch.ones(3).to(device_type).storage()
        torch.storage._reset_warn_typed_storage_removal()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(storage.size(), 3)
        self.assertTrue(any("TypedStorage is deprecated" in str(w.message) for w in caught))

    def test_typed_storage_size_rejects_arguments(self):
        storage = torch.ones(3).to(device_type).storage()
        with self.assertRaises(TypeError):
            storage.size(0)
        with self.assertRaises(TypeError):
            storage.size(dim=0)


if __name__ == "__main__":
    run_tests()
