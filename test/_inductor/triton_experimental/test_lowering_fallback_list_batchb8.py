# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B8.

Removes 17 scatter / logical / prims-comparison entries from
``LOWERING_FALLBACK_NAMES`` (scatter_.src/.value/.value_reduce, scatter_add_.default,
scatter_reduce.two, segment_reduce.default, logical_or.(default|out|_.default),
logical_xor.(default|out|_.default), prims.(eq|ge|gt|le|lt|ne).default) and keeps
3 int64-truncating / nondeterministic siblings blacklisted (scatter_add.out,
logical_xor_.default, scatter_reduce_.two). 6 precision guards are added
(logical_or/logical_xor overloads + scatter_reduce.two moved from the blacklist
to ``LOWERING_PRECISION_FALLBACK_NAMES``); 10 already-guarded ops are verified to
keep their guards.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb8.py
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
    "aten.scatter_.src",
    "aten.scatter_.value",
    "aten.scatter_.value_reduce",
    "aten.scatter_add_.default",
    "aten.scatter_reduce.two",
    "aten.segment_reduce.default",
    "aten.logical_or.default",
    "aten.logical_or.out",
    "aten.logical_or_.default",
    "aten.logical_xor.default",
    "aten.logical_xor.out",
    "prims.eq.default",
    "prims.ge.default",
    "prims.gt.default",
    "prims.le.default",
    "prims.lt.default",
    "prims.ne.default",
})
# Sibling entries that must STAY blacklisted.
RETAINED = frozenset({
    "aten.scatter_add.out", "aten.logical_xor_.default", "aten.scatter_reduce_.two",
})
# Precision guards added with this batch (moved from the blacklist where the
# released overload truncates int64).
PRECISION_ADDED = frozenset({
    "aten.logical_or.default",
    "aten.logical_or.out",
    "aten.logical_or_.default",
    "aten.logical_xor.default",
    "aten.logical_xor.out",
    "aten.scatter_reduce.two",
})
# Already-guarded ops this batch only verifies.
VERIFY_ONLY = frozenset({
    "aten._unsafe_masked_index.default",
    "aten.scatter.value",
    "aten.scatter_add.default",
    "aten.__lshift__.Scalar",
    "aten.bitwise_left_shift.Scalar_Tensor",
    "aten.bitwise_left_shift.Tensor_Scalar",
    "prims.bitwise_and.default",
    "prims.bitwise_not.default",
    "prims.bitwise_or.default",
})


class TestBatchB8(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = PRECISION_ADDED
    PRECISION_VERIFY_ONLY = VERIFY_ONLY

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        """Removed entry compiles via the real lowering and matches eager."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}

        lo_a = torch.rand(8, device=dev) > 0.5
        lo_b = torch.rand(8, device=dev) > 0.5

        def logical_or():
            return torch.logical_or(lo_a, lo_b)

        sr_x = torch.randn(8, device=dev)
        sr_len = torch.tensor([3, 2, 3], device=dev, dtype=torch.int64)

        def segment_reduce():
            return torch._segment_reduce(sr_x, "max", lengths=sr_len)

        for fn in (logical_or, segment_reduce):
            ref = fn()
            torch.npu.synchronize()
            got = torch.compile(fn, backend="inductor", fullgraph=True, options=opts)()
            torch.npu.synchronize()
            torch.testing.assert_close(ref, got)


if __name__ == "__main__":
    unittest.main()
