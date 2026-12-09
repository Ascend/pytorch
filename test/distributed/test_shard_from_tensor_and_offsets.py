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

"""Add validation cases for torch.distributed._shard.sharded_tensor.Shard.from_tensor_and_offsets:

1. PyTorch community lacks direct tests for this API.
2. Shard.from_tensor_and_offsets is a factory method that creates a Shard
   object from a tensor, shard_offsets and rank, packaging the tensor and
   its shard metadata (offsets, sizes, placement) for use by ShardedTensor.
3. This file validates Shard construction covering CPU/NPU devices,
   multi-dimensional tensors, dtype variants, and error paths (extendable).
"""

import torch
from torch.distributed._shard.sharded_tensor.shard import Shard
from torch.testing._internal.common_utils import run_tests, TestCase


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestShardFromTensorAndOffsets(TestCase):

    def test_basic(self):
        tensor = torch.randn(4, 4).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [0, 0], 0)

        self.assertEqual(shard.tensor, tensor)
        self.assertEqual(shard.metadata.shard_offsets, [0, 0])
        self.assertEqual(shard.metadata.shard_sizes, [4, 4])
        self.assertIn("rank:0", str(shard.metadata.placement))
        self.assertIn(device_type, str(shard.metadata.placement).lower())

    def test_offsets_and_rank(self):
        tensor = torch.randn(2, 4).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [2, 0], 1)

        self.assertEqual(shard.metadata.shard_offsets, [2, 0])
        self.assertIn("rank:1", str(shard.metadata.placement))

    def test_multidim_tensor(self):
        tensor = torch.randn(2, 3, 4, 5).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [0, 0, 0, 0], 0)

        self.assertEqual(shard.metadata.shard_sizes, [2, 3, 4, 5])
        self.assertEqual(shard.metadata.shard_offsets, [0, 0, 0, 0])

    def test_1d_tensor(self):
        tensor = torch.randn(8).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [0], 0)

        self.assertEqual(shard.metadata.shard_offsets, [0])
        self.assertEqual(shard.metadata.shard_sizes, [8])

    def test_int_dtype(self):
        tensor = torch.randint(0, 100, (4, 4), dtype=torch.int64).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [0, 0], 0)

        self.assertEqual(shard.tensor.dtype, torch.int64)
        self.assertEqual(shard.metadata.shard_sizes, [4, 4])

    def test_half_dtype(self):
        tensor = torch.randn(3, 3, dtype=torch.float16).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [0, 0], 0)

        self.assertEqual(shard.tensor.dtype, torch.float16)

    def test_nonzero_offsets(self):
        tensor = torch.randn(4, 4).to(device_type)
        shard = Shard.from_tensor_and_offsets(tensor, [2, 1], 0)

        self.assertEqual(shard.metadata.shard_offsets, [2, 1])

    def test_invalid_offsets_length_raises(self):
        tensor = torch.randn(4, 4).to(device_type)
        with self.assertRaises(ValueError):
            Shard.from_tensor_and_offsets(tensor, [0, 0, 0], 0)

    def test_negative_offset_raises(self):
        tensor = torch.randn(4, 4).to(device_type)
        with self.assertRaises(ValueError):
            Shard.from_tensor_and_offsets(tensor, [-1, 0], 0)


if __name__ == "__main__":
    run_tests()
