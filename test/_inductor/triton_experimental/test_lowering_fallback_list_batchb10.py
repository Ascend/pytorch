# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B10.

Removes 11 pool / sampling / embedding backward entries from
``LOWERING_FALLBACK_NAMES`` (fractional_max_pool2d/3d_backward.*,
grid_sampler_2d_backward.out, max_pool2d_with_indices_backward.grad_input,
replication_pad1d_backward.grad_input, upsample_linear1d_backward.grad_input,
_cdist_forward.out, _embedding_bag_backward.default,
_segment_reduce_backward.default); keeps 3 sibling entries blacklisted
(_pdist_backward.default/.out, max_pool2d_with_indices_backward.default).
No precision guards: all removal candidates are float backward ops with no
int64 value path.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb10.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import unittest

import torch

from lowering_fallback_list_batch_base import LoweringFallbackListBatchMixin

# Entries removed by this batch.
REMOVED = frozenset({
    "aten.fractional_max_pool2d_backward.default",
    "aten.fractional_max_pool2d_backward.grad_input",
    "aten.fractional_max_pool3d_backward.default",
    "aten.fractional_max_pool3d_backward.grad_input",
    "aten.grid_sampler_2d_backward.out",
    "aten.max_pool2d_with_indices_backward.grad_input",
    "aten.replication_pad1d_backward.grad_input",
    "aten.upsample_linear1d_backward.grad_input",
    "aten._cdist_forward.out",
    "aten._embedding_bag_backward.default",
    "aten._segment_reduce_backward.default",
})
# Sibling entries that must STAY blacklisted.
RETAINED = frozenset({
    "aten._pdist_backward.default",
    "aten._pdist_backward.out",
    "aten.max_pool2d_with_indices_backward.default",
})


class TestBatchB10(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = frozenset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        """Removed entries are backward/.out variants (unreachable in forward
        graphs); a representative forward compile must stay intact and match
        eager (review comment: assert actual lowering, not list membership)."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}
        x = torch.randn(1, 1, 16, 16, device=dev)
        rs = torch.tensor([[[0.5, 0.5]]], device=dev)

        def fp2d():
            return torch.nn.functional.fractional_max_pool2d(
                x, kernel_size=2, output_size=(4, 4), _random_samples=rs)

        ref = fp2d()
        torch.npu.synchronize()
        got = torch.compile(fp2d, backend="inductor", fullgraph=True, options=opts)()
        torch.npu.synchronize()
        torch.testing.assert_close(ref, got)


if __name__ == "__main__":
    unittest.main()
