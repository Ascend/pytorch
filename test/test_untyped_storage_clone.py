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
Add validation cases for torch.UntypedStorage.clone on NPU:
1. PyTorch community coverage only exercises clone indirectly during resize tests.
2. This file validates clone results, empty CPU storage, storage independence, and
   invalid arguments.
"""

import unittest

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


_acc = torch.accelerator.current_accelerator(check_available=True)
HAS_NPU = _acc is not None and _acc.type == "npu"


class TestUntypedStorageClone(TestCase):

    def _storage(self, values, device="npu"):
        return torch.tensor(values, dtype=torch.uint8, device=device).untyped_storage()

    @unittest.skipUnless(HAS_NPU, "requires NPU")
    def test_clone_preserves_data_and_properties(self):
        values = [0, 1, 127, 128, 254, 255]
        storage = self._storage(values)
        cloned = storage.clone()

        self.assertIsInstance(cloned, torch.UntypedStorage)
        self.assertEqual(cloned.device.type, "npu")
        self.assertEqual(cloned.device, storage.device)
        self.assertEqual(cloned.size(), storage.size())
        self.assertEqual(cloned.nbytes(), storage.nbytes())
        self.assertEqual(cloned.tolist(), storage.tolist())

    def test_clone_empty_cpu_storage(self):
        storage = self._storage([], device="cpu")
        cloned = storage.clone()

        self.assertIsInstance(cloned, torch.UntypedStorage)
        self.assertEqual(cloned.device, torch.device("cpu"))
        self.assertEqual(cloned.size(), 0)
        self.assertEqual(cloned.nbytes(), 0)
        self.assertEqual(cloned.tolist(), [])

    @unittest.skipUnless(HAS_NPU, "requires NPU")
    def test_clone_is_independent(self):
        values = [3, 5, 8, 13]
        storage = self._storage(values)
        cloned = storage.clone()

        self.assertEqual(cloned.device.type, "npu")
        self.assertNotEqual(cloned.data_ptr(), storage.data_ptr())
        cloned.fill_(0)

        self.assertEqual(storage.tolist(), values)
        self.assertEqual(cloned.tolist(), [0] * len(values))

    @unittest.skipUnless(HAS_NPU, "requires NPU")
    def test_clone_invalid_arguments(self):
        storage = self._storage([1, 2, 3])
        self.assertEqual(storage.device.type, "npu")

        with self.assertRaises(TypeError):
            storage.clone(None)
        with self.assertRaises(TypeError):
            storage.clone(device="npu")


if __name__ == "__main__":
    run_tests()
