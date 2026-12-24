# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B7.

Removes 26 view / allocation / reshape / in-place / out / copy-family aten
overloads from ``LOWERING_FALLBACK_NAMES`` (empty_like/empty_strided/new_empty/
_efficientzerotensor/_unsafe_view/broadcast_tensors/diagonal_copy/expand_as/
lift/lift_fresh/resize_/resize_as_/squeeze_/squeeze_copy/view_as_complex) and
keeps ``aten.unfold.default`` blacklisted. No precision guards are added this
batch (view/alloc/reshape-only, no arithmetic); 4 verify-only prims
(copy_strided / inductor_force_stride_order / rev / scalar_tensor) keep their
existing guards in ``LOWERING_PRECISION_FALLBACK_NAMES`` and are asserted to
remain.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb7.py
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
    "aten._efficientzerotensor.default",
    "aten._efficientzerotensor.out",
    "aten._unsafe_view.default",
    "aten._unsafe_view.out",
    "aten.broadcast_tensors.default",
    "aten.diagonal_copy.default",
    "aten.diagonal_copy.out",
    "aten.empty_like.default",
    "aten.empty_strided.default",
    "aten.empty_strided.out",
    "aten.expand_as.default",
    "aten.lift.default",
    "aten.lift_fresh.default",
    "aten.new_empty.default",
    "aten.resize_.default",
    "aten.resize_as_.default",
    "aten.squeeze_.default",
    "aten.squeeze_.dim",
    "aten.squeeze_.dims",
    "aten.squeeze_copy.default",
    "aten.squeeze_copy.dim",
    "aten.squeeze_copy.dim_out",
    "aten.squeeze_copy.dims",
    "aten.squeeze_copy.dims_out",
    "aten.squeeze_copy.out",
    "aten.view_as_complex.default",
})
# Sibling entry that must STAY blacklisted.
RETAINED = frozenset({
    "aten.unfold.default",
})
# Existing precision guards this batch only verifies (present + active).
VERIFY_ONLY = frozenset({
    "prims.copy_strided.default",
    "prims.inductor_force_stride_order.default",
    "prims.rev.default",
    "prims.scalar_tensor.default",
})


class TestBatchB7(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = frozenset()
    PRECISION_VERIFY_ONLY = VERIFY_ONLY

    # --- behavioral guard (review comment #203546575) ---
    # The set-assertions above only check string membership. They cannot see a
    # compile-time missing lowering (MissingOperatorWithoutDecomp) or a value
    # mismatch once the 26 entries move from eager fallback to upstream
    # lowering. Fullgraph-compile the highest-risk removed ops and compare
    # against eager (repo convention: test_repeat.py / test_embedding_fallback.py
    # op_calc + torch.compile(backend="inductor")).

    def _check_compile_vs_eager(self, op_calc, args, compare="values", fullgraph=True):
        std = op_calc(*args)
        compiled = torch.compile(op_calc, backend="inductor", fullgraph=fullgraph)(*args)
        if compare == "shape":
            self.assertEqual(std.size(), compiled.size())
            self.assertEqual(std.stride(), compiled.stride())
            self.assertEqual(std.device, compiled.device)
            self.assertEqual(std.dtype, compiled.dtype)
        elif isinstance(std, (tuple, list)):
            self.assertEqual(len(std), len(compiled))
            for a, b in zip(std, compiled):
                torch.testing.assert_close(a, b)
        else:
            torch.testing.assert_close(std, compiled)

    def _squeeze_(self, x):
        y = x.clone()
        return y.squeeze_()

    def _squeeze_copy_dims_out(self, x, out):
        return torch.ops.aten.squeeze_copy.dims_out(x, [0], out=out)

    def _empty_strided_out(self, x):
        out = torch.empty_strided(x.size(), x.stride(), device=x.device, dtype=x.dtype)
        return torch.ops.aten.empty_strided.out(x.size(), x.stride(), out=out)

    def _resize_(self, x):
        y = x.clone()
        return y.resize_((2, 2))

    def _broadcast_tensors(self, a, b):
        return torch.broadcast_tensors(a, b)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        # squeeze_.default: in-place view, behavior flip.
        x = torch.randn(1, 4, device="npu")
        self._check_compile_vs_eager(self._squeeze_, (x,))
        # squeeze_copy.dims_out: out-variant copy, behavior flip.
        x = torch.randn(1, 4, device="npu")
        out = torch.empty(4, device="npu")
        self._check_compile_vs_eager(self._squeeze_copy_dims_out, (x, out))
        # empty_strided.out: alloc out-variant, storage uninitialized -> shape.
        x = torch.randn(2, 3, device="npu")
        self._check_compile_vs_eager(self._empty_strided_out, (x,), compare="shape")
        # resize_.default: in-place resize. Upstream Dynamo cannot trace
        # Tensor.resize_() at all (Unsupported Tensor.resize_() call, gb0126) --
        # independent of the LFL entry, so fullgraph compile is impossible in any
        # configuration. Assert the default (graph-break) mode: compiles + matches
        # eager.
        x = torch.randn(4, device="npu")
        self._check_compile_vs_eager(self._resize_, (x,), fullgraph=False)
        # broadcast_tensors.default: tuple output, behavior flip.
        a = torch.randn(1, 4, device="npu")
        b = torch.randn(3, 1, device="npu")
        self._check_compile_vs_eager(self._broadcast_tensors, (a, b))


if __name__ == "__main__":
    unittest.main()
