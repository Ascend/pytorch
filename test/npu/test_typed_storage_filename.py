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
Validate torch.TypedStorage.filename for ordinary and file-backed storage.
The CPU file-mapping cases check the documented source of a filename;
the copied NPU storage checks that it has no file mapping.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


_acc = torch.accelerator.current_accelerator(check_available=True)
HAS_NPU = _acc is not None and _acc.type == "npu"


class TestTypedStorageFilename(TestCase):
    def test_ordinary_cpu_storage(self):
        for size in (0, 4):
            with self.subTest(size=size):
                tensor = torch.empty(size, device="cpu")
                storage = tensor.storage()
                self.assertIsInstance(storage, torch.TypedStorage)
                self.assertIsNone(storage.filename)

    @unittest.skipUnless(HAS_NPU, "requires NPU")
    def test_ordinary_npu_storage(self):
        for size in (0, 4):
            with self.subTest(size=size):
                tensor = torch.empty(size, device="npu")
                self.assertEqual(tensor.device.type, "npu")
                storage = tensor.storage()
                self.assertIsInstance(storage, torch.TypedStorage)
                self.assertIsNone(storage.filename)

    def test_cpu_file_mapping(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "storage.bin"
            reference = torch.arange(4, dtype=torch.float32)
            reference.numpy().tofile(str(path))

            for shared in (False, True):
                with self.subTest(shared=shared):
                    mapped = torch.from_file(
                        str(path), shared=shared, size=4, dtype=torch.float32
                    )
                    storage = mapped.storage()
                    self.assertIsInstance(storage, torch.TypedStorage)
                    self.assertEqual(
                        storage.filename, str(path) if shared else None
                    )

                    self.assertEqual(mapped.device.type, "cpu")
                    self.assertEqual(mapped, reference)

    @unittest.skipUnless(HAS_NPU, "requires NPU")
    def test_file_mapping_copy_to_npu(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "storage.bin"
            reference = torch.arange(4, dtype=torch.float32)
            reference.numpy().tofile(str(path))

            for shared in (False, True):
                with self.subTest(shared=shared):
                    mapped = torch.from_file(
                        str(path), shared=shared, size=4, dtype=torch.float32
                    )
                    self.assertEqual(mapped.device.type, "cpu")
                    copied = mapped.to("npu")
                    self.assertEqual(copied.device.type, "npu")
                    copied_storage = copied.storage()
                    self.assertIsInstance(copied_storage, torch.TypedStorage)
                    self.assertIsNone(copied_storage.filename)
                    self.assertEqual(copied.cpu(), reference)


if __name__ == "__main__":
    run_tests()
