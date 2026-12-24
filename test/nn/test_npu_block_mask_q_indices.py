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

"""Small NPU-only checks for BlockMask reverse block metadata."""

import inspect
import unittest

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from torch.nn.attention.flex_attention import BlockMask
from torch.testing._internal.common_utils import TestCase, run_tests


_HAS_NPU = bool(getattr(getattr(torch, "npu", None), "is_available", lambda: False)())


@unittest.skipUnless(_HAS_NPU, "an NPU is required")
class TestBlockMaskReverseMetadata(TestCase):
    """Verify q-side metadata on an NPU-created mask."""

    _where = torch.device("npu")
    _block_shape = (64, 128)

    def _kv_tables(self, references, slots):
        counts = torch.as_tensor(
            [[len(ref) for ref in references]],
            dtype=torch.int32,
            device=self._where,
        ).reshape(1, 1, -1)
        table = torch.full(
            (1, 1, len(references), slots),
            -1,
            dtype=torch.int32,
            device=self._where,
        )
        for row, ref in enumerate(references):
            if ref:
                table[0, 0, row, : len(ref)] = torch.as_tensor(
                    ref, dtype=torch.int32, device=self._where
                )
        return counts, table

    def _from_links(self, references, slots=5, **options):
        counts, table = self._kv_tables(references, slots)
        options["BLOCK_SIZE"] = self._block_shape
        return BlockMask.from_kv_blocks(counts, table, **options)

    def test_reverse_table_is_built_from_kv_links(self):
        mask = self._from_links(((0, 3), (), (1, 3, 4)))
        self.assertIsInstance(mask, BlockMask)
        self.assertEqual(mask.q_num_blocks.dtype, torch.int32)
        self.assertEqual(mask.q_indices.dtype, torch.int32)
        self.assertEqual(mask.q_num_blocks.shape, (1, 1, 5))
        self.assertEqual(mask.q_indices.shape, (1, 1, 5, 3))
        expected = ((0,), (2,), (), (0, 2), (2,))
        self.assertEqual(mask.q_num_blocks.cpu().tolist(), [[[len(row) for row in expected]]])
        for kv_block, query_rows in enumerate(expected):
            count = len(query_rows)
            self.assertEqual(
                mask.q_indices[0, 0, kv_block, :count].cpu().tolist(),
                list(query_rows),
            )

    def test_explicit_full_tables_are_retained(self):
        sparse = self._kv_tables(((1,),), 2)
        complete = self._kv_tables(((0,),), 2)
        mask = BlockMask.from_kv_blocks(
            *sparse, *complete, BLOCK_SIZE=self._block_shape
        )
        self.assertEqual(mask.q_num_blocks.cpu().tolist(), [[[0, 1]]])
        self.assertEqual(mask.full_q_num_blocks.cpu().tolist(), [[[1, 0]]])
        self.assertEqual(mask.q_indices[0, 0, 1, 0].item(), 0)
        self.assertEqual(mask.full_q_indices[0, 0, 0, 0].item(), 0)

    def test_compute_switch_can_omit_reverse_tables(self):
        if "compute_q_blocks" not in inspect.signature(
            BlockMask.from_kv_blocks
        ).parameters:
            self.skipTest("this version has no compute_q_blocks option")
        mask = self._from_links(((0, 3), (), (1, 3, 4)), compute_q_blocks=False)
        fields = ("q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices")
        for field in fields:
            self.assertIsNone(getattr(mask, field))

    def test_to_keeps_q_metadata_on_the_same_mask(self):
        mask = self._from_links(((0, 3), (), (1, 3, 4)))
        cpu = mask.to(device="cpu")
        self.assertEqual(cpu.q_num_blocks.device.type, "cpu")
        self.assertEqual(cpu.q_indices.device.type, "cpu")
        restored = cpu.to(device=self._where)
        self.assertEqual(restored.q_num_blocks.device.type, "npu")
        self.assertEqual(restored.q_indices.device.type, "npu")


if __name__ == "__main__":
    run_tests()
