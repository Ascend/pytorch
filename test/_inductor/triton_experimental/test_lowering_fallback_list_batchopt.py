# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch Opt.

Removes 5 entries from ``LOWERING_FALLBACK_NAMES``:
``prims._make_token.default`` / ``prims._sink_tokens.default`` (token pair),
``aten._histogramdd_bin_edges.default`` / ``aten._histogramdd_from_bin_cts.default``
and the deduped ``aten._embedding_bag_per_sample_weights_backward.default``;
keeps ``aten._histogramdd_from_bin_tensors.default`` in ``EXPLICIT_FALLBACK_LIST``.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchopt.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import unittest

import torch

from lowering_fallback_list_batch_base import AT, LoweringFallbackListBatchMixin

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    EXPLICIT_FALLBACK_LIST,
)

# Entries removed by this batch.
REMOVED = frozenset({
    "prims._make_token.default",
    "prims._sink_tokens.default",
    "aten._histogramdd_bin_edges.default",
    "aten._histogramdd_from_bin_cts.default",
    "aten._embedding_bag_per_sample_weights_backward.default",
})
# Entries that must STAY in EXPLICIT_FALLBACK_LIST (guard against
# over-deletion: removing them would break implicit_fallbacks=False
# compilation with MissingOperatorWithoutDecomp).
RETAINED_EXPLICIT = frozenset({
    "aten._histogramdd_from_bin_tensors.default",
})


class TestBatchOpt(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = frozenset()
    PRECISION_ADDED = frozenset()

    def test_retained_explicit_fallbacks_present(self):
        for key in RETAINED_EXPLICIT:
            self.assertTrue(any(str(o) == key for o in EXPLICIT_FALLBACK_LIST), key)

    def test_make_token_sink_tokens_effect_compile(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")

        def f(x):
            AT._print("batchOpt make_token/sink_tokens")
            return x + 1.0

        x = torch.randn(4, device="npu")
        compiled = torch.compile(f, backend="inductor", fullgraph=True)(x)
        torch.npu.synchronize()
        torch.testing.assert_close(compiled, f(x))

    def test_histogramdd_compile_vs_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        x = torch.randn(50, 2, device="npu")

        def f():
            return AT._histogramdd_bin_edges(x, [3, 2])

        std = f()
        compiled = torch.compile(f, backend="inductor", fullgraph=True)()
        for a, b in zip(std, compiled):
            torch.testing.assert_close(a, b)

    def test_embbag_psw_compile_vs_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        grad = torch.randn(2, 8, device="npu") * 100
        weight = torch.randn(10, 8, device="npu") * 100
        indices = torch.tensor([0, 1, 2, 3], device="npu", dtype=torch.long)
        offsets = torch.tensor([0, 4], device="npu", dtype=torch.long)
        offset2bag = torch.tensor([0, 0, 1, 1], device="npu", dtype=torch.long)

        def f():
            return AT._embedding_bag_per_sample_weights_backward(
                grad, weight, indices, offsets, offset2bag, 0, -1)

        std = f()
        compiled = torch.compile(f, backend="inductor", fullgraph=True)()
        torch.testing.assert_close(compiled, std)


if __name__ == "__main__":
    unittest.main()
