#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Guard: the 31 entries this PR removes stay out of the TE fallback lists.

They are of two kinds: 29 are platform-only (no runnable kernel on NPU), the
other 2 (``_dtensor.shard_dim_alltoall``, ``fsdp.copy_.default``) do have an
upstream lowering that the fallback entry was masking.
"""
import unittest

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    LOWERING_PRECISION_FALLBACK_NAMES,
)

REMOVED = {
    "_dtensor": (
        "_dtensor.shard_dim_alltoall",
    ),
    "aten": (
        "aten._sparse_semi_structured_mm",
        "aten.mkldnn_rnn_layer.default",
    ),
    "fsdp": (
        "fsdp.copy_.default",
    ),
    "mkldnn": (
        "mkldnn._convolution_pointwise",
        "mkldnn._convolution_pointwise_.binary",
        "mkldnn._convolution_transpose_pointwise",
        "mkldnn._linear_pointwise",
    ),
    "onednn": (
        "onednn.qconv2d_pointwise.binary",
        "onednn.qconv2d_pointwise.binary_tensor",
        "onednn.qconv_pointwise",
        "onednn.qlinear_pointwise",
    ),
    "symm_mem": (
        "symm_mem._low_contention_all_gather",
        "symm_mem._low_contention_reduce_scatter",
        "symm_mem.all_to_all_vdev",
        "symm_mem.all_to_all_vdev_2d",
        "symm_mem.all_to_all_vdev_2d_offset",
        "symm_mem.multi_root_tile_reduce",
        "symm_mem.multimem_all_gather_out",
        "symm_mem.multimem_all_reduce_",
        "symm_mem.multimem_one_shot_all_reduce",
        "symm_mem.multimem_one_shot_all_reduce_out",
        "symm_mem.multimem_one_shot_reduce_out",
        "symm_mem.one_shot_all_reduce",
        "symm_mem.one_shot_all_reduce_copy",
        "symm_mem.one_shot_all_reduce_copy_out",
        "symm_mem.one_shot_all_reduce_out",
        "symm_mem.reduce_scatter_out",
        "symm_mem.tile_reduce",
        "symm_mem.two_shot_all_reduce_",
        "symm_mem.two_shot_all_reduce_out",
    ),
}


def _matches(entry, name):
    """名单里裸包名与 overload 名混排（如 mkldnn.x 与 aten.y.default），
    两个方向都算命中，避免守卫因拼写形态不一致而静默失效。"""
    return (
        name == entry
        or name.startswith(entry + ".")
        or entry.startswith(name + ".")
    )


def _present(entries, names):
    return sorted({e for e in entries if any(_matches(e, n) for n in names)})


class TestFallbackRemovedPolicy(unittest.TestCase):
    def test_entries_absent(self):
        for group, entries in REMOVED.items():
            with self.subTest(group=group):
                present = _present(
                    entries,
                    LOWERING_FALLBACK_NAMES | LOWERING_PRECISION_FALLBACK_NAMES,
                )
                self.assertEqual(present, [], "entries came back to a TE fallback list: %s" % present)

    def test_list_still_parseable(self):
        self.assertTrue(isinstance(LOWERING_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_FALLBACK_NAMES), 0)
        self.assertTrue(isinstance(LOWERING_PRECISION_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_PRECISION_FALLBACK_NAMES), 0)


if __name__ == "__main__":
    unittest.main()
