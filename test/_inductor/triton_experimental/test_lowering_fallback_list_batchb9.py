# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B9.

Removes 14 pool / conv-out / pad / histogram / index / nonzero / scatter
entries from ``LOWERING_FALLBACK_NAMES`` (_adaptive_avg_pool2d_backward.out,
_adaptive_avg_pool3d.out, adaptive_max_pool3d_backward.grad_input,
histogram.bin_ct, index.(Tensor|Tensor_out), nonzero.default,
scatter.(reduce|reduce_out|src_out|value_out|value_reduce|value_reduce_out),
scatter_.reduce) and keeps 6 siblings blacklisted (_adaptive_avg_pool2d.default/
.out, _convolution.out, _unsafe_index_put.default/.hacked_twin,
constant_pad_nd.out). 9 int64-truncating index/scatter overloads are moved to
``LOWERING_PRECISION_FALLBACK_NAMES`` as full-overload guards.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb9.py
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
    "aten._adaptive_avg_pool2d_backward.out",
    "aten._adaptive_avg_pool3d.out",
    "aten.adaptive_max_pool3d_backward.grad_input",
    "aten.histogram.bin_ct",
    "aten.index.Tensor",
    "aten.index.Tensor_out",
    "aten.nonzero.default",
    "aten.scatter.reduce",
    "aten.scatter.reduce_out",
    "aten.scatter.src_out",
    "aten.scatter.value_out",
    "aten.scatter.value_reduce",
    "aten.scatter.value_reduce_out",
    "aten.scatter_.reduce",
})
# Sibling entries that must STAY blacklisted.
RETAINED = frozenset({
    "aten._adaptive_avg_pool2d.default",
    "aten._adaptive_avg_pool2d.out",
    "aten._convolution.out",
    "aten._unsafe_index_put.default",
    "aten._unsafe_index_put.hacked_twin",
    "aten.constant_pad_nd.out",
})
# Precision guards added with this batch (released overloads that truncate
# high-bit int64 through the i32 demotion).
PRECISION_ADDED = frozenset({
    "aten.index.Tensor",
    "aten.index.Tensor_out",
    "aten.scatter.reduce",
    "aten.scatter.reduce_out",
    "aten.scatter.value_reduce",
    "aten.scatter.value_reduce_out",
    "aten.scatter_.reduce",
    "aten.scatter.src_out", "aten.scatter.value_out",
})


class TestBatchB9(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = PRECISION_ADDED

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        """Removed entry compiles via the real lowering and matches eager."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}

        nz_x = torch.randn(16, device=dev)
        nz_x[::3] = 0

        def nonzero():
            return nz_x.nonzero()

        sc_x = torch.tensor([1., 2., 3., 4.], device=dev)
        sc_idx = torch.tensor([0, 2], device=dev, dtype=torch.int64)
        sc_src = torch.tensor([9., 9.], device=dev)

        def scatter_():
            y = sc_x.clone()
            y.scatter_(0, sc_idx, sc_src)
            return y

        for fn in (nonzero, scatter_):
            ref = fn()
            torch.npu.synchronize()
            got = torch.compile(fn, backend="inductor", fullgraph=True, options=opts)()
            torch.npu.synchronize()
            torch.testing.assert_close(ref, got)


if __name__ == "__main__":
    unittest.main()
