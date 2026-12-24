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

"""Exercise BlockMask reverse metadata on an Ascend NPU."""

import inspect
import unittest

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from torch.nn.attention.flex_attention import BlockMask
from torch.testing._internal.common_utils import TestCase, run_tests


_HAS_NPU = getattr(torch, "npu", None) is not None and torch.npu.is_available()


@unittest.skipUnless(_HAS_NPU, "an NPU is required")
class TestBlockMaskReverseMetadata(TestCase):
    _device = torch.device("npu")

    @classmethod
    def _kv_inputs(cls, rows, width=None):
        """Encode query-to-KV rows in the representation accepted by BlockMask."""
        inferred = max((max(row, default=-1) for row in rows), default=-1) + 1
        width = max(inferred, 1) if width is None else width
        counts = torch.as_tensor(
            [len(row) for row in rows], dtype=torch.int32, device=cls._device
        ).view(1, 1, -1)
        values = torch.full(
            (1, 1, len(rows), width),
            -1,
            dtype=torch.int32,
            device=cls._device,
        )
        for query, kv_ids in enumerate(rows):
            if kv_ids:
                values[0, 0, query, : len(kv_ids)] = torch.as_tensor(
                    kv_ids, dtype=torch.int32, device=cls._device
                )
        return counts, values

    @classmethod
    def _mask(cls, rows, *, width=None, block_size=(64, 128), reverse=True):
        counts, values = cls._kv_inputs(rows, width)
        options = {"BLOCK_SIZE": block_size}
        if not reverse:
            options["compute_q_blocks"] = False
        return BlockMask.from_kv_blocks(counts, values, **options)

    def test_reverse_mapping(self):
        mask = self._mask(((0, 3), (), (1, 3, 4)), width=5)
        self.assertIsInstance(mask, BlockMask)
        self.assertEqual(mask.q_num_blocks.dtype, torch.int32)
        self.assertEqual(mask.q_indices.dtype, torch.int32)
        self.assertEqual(tuple(mask.q_num_blocks.shape), (1, 1, 5))
        self.assertEqual(tuple(mask.q_indices.shape), (1, 1, 5, 3))

        # Each tuple lists the query rows containing the corresponding KV id.
        expected = ((0,), (2,), (), (0, 2), (2,))
        for kv_id, query_ids in enumerate(expected):
            self.assertEqual(
                mask.q_num_blocks[0, 0, kv_id].item(), len(query_ids)
            )
            actual = mask.q_indices[0, 0, kv_id, : len(query_ids)].tolist()
            self.assertEqual(actual, list(query_ids))

    def test_explicit_full_mapping(self):
        sparse_counts, sparse_values = self._kv_inputs(((1,),), width=2)
        full_counts, full_values = self._kv_inputs(((0,),), width=2)
        mask = BlockMask.from_kv_blocks(
            sparse_counts,
            sparse_values,
            full_counts,
            full_values,
            BLOCK_SIZE=(64, 128),
        )
        self.assertEqual(mask.q_num_blocks.tolist(), [[[0, 1]]])
        self.assertEqual(mask.full_q_num_blocks.tolist(), [[[1, 0]]])
        self.assertEqual(mask.q_indices[0, 0, 1, :1].tolist(), [0])
        self.assertEqual(mask.full_q_indices[0, 0, 0, :1].tolist(), [0])

    def test_reverse_metadata_can_be_disabled(self):
        if "compute_q_blocks" not in inspect.signature(
            BlockMask.from_kv_blocks
        ).parameters:
            self.skipTest("this version has no compute_q_blocks option")
        mask = self._mask(((0, 3), (), (1, 3, 4)), reverse=False, width=5)
        fields = ("q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices")
        for field in fields:
            self.assertIsNone(getattr(mask, field))

    def test_to_preserves_index_devices(self):
        mask = self._mask(((0, 3), (), (1, 3, 4)), width=5)
        cpu_mask = mask.to("cpu")
        self.assertEqual(cpu_mask.q_num_blocks.device.type, "cpu")
        self.assertEqual(cpu_mask.q_indices.device.type, "cpu")
        restored = cpu_mask.to(self._device)
        self.assertEqual(restored.q_num_blocks.device.type, "npu")
        self.assertEqual(restored.q_indices.device.type, "npu")


if __name__ == "__main__":
    run_tests()
