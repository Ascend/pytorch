# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B6.

Asserts the removal/retention outcome of the batch B6 operators against the TE
lowering fallback list (LOWERING_FALLBACK_NAMES), and that no precision-guard
overloads were added to LOWERING_PRECISION_FALLBACK_NAMES with this batch:

  16 entries removed: __and__/__iand__/__or__/__ior__/__ilshift__ scalar &
    tensor forms + the bitwise/logical in-place and .out overloads +
    prims._unsafe_index_put_.
  6 retained siblings (see RETAINED): the #50168-blocked in-place bitwise /
    logical overloads that must stay blacklisted until the in-place i64
    demotion is fixed. The __lshift__.Tensor / __lshift__.int /
    bitwise_left_shift.Tensor / bitwise_left_shift_.Tensor siblings were
    released by batch B11 (with !50750's int64 exemption) and are no longer
    asserted here.
  0 precision guards added: the A5 three-state high-bit int64 probe shows the
    truncation is a pre-existing codegen i64->i32 demotion (identical before
    and after removal), so no LOWERING_PRECISION_FALLBACK_NAMES entry is
    required.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb6.py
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
    "aten.__and__.Scalar",
    "aten.__and__.Tensor",
    "aten.__iand__.Scalar",
    "aten.__iand__.Tensor",
    "aten.__ior__.Scalar",
    "aten.__ior__.Tensor",
    "aten.__lshift__.Scalar_out",
    "aten.__or__.Scalar",
    "aten.__or__.Tensor",
    "aten.bitwise_and_.Scalar",
    "aten.bitwise_and_.Tensor",
    "aten.bitwise_left_shift.Tensor_Scalar_out",
    "aten.bitwise_or_.Scalar",
    "aten.bitwise_or_.Tensor",
    "aten.logical_and_.default",
    "prims._unsafe_index_put_.default",
})
# Sibling entries that must STAY blacklisted: B6 removes exact overloads only;
# no packet of a B6 op is in LFL, so these sibling overloads keep their
# entries (packet fan-out scan: none of the B6 packets are in LFL, so the
# is_lowering_fallback packet-first rule does not flip any sibling). The
# __lshift__.Tensor / __lshift__.int / bitwise_left_shift.Tensor /
# bitwise_left_shift_.Tensor overloads were released by batch B11 (with
# !50750's int64 exemption), so they are no longer asserted here.
RETAINED = frozenset({
    "aten.__ilshift__.Tensor",
    "aten.logical_xor_.default",
    # restored this revision (report: 等修复/i64截断+就地#50168)
    "aten.__ilshift__.Scalar",
    "aten.bitwise_left_shift_.Tensor_Scalar",
    "aten.bitwise_not_.default",
    "aten.logical_not_.default",
    # aligned 2026-12-04: the __and__/__or__/__lshift__.Tensor_out and
    # bitwise_left_shift.Scalar_Tensor_out/bitwise_left_shift.Tensor_out siblings
    # removed by batch B4, and the logical_or/xor entries removed by batch B8;
    # dropped here so the cross-batch assertions agree on the final state.
})


class TestBatchB6(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = frozenset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_restored_compile_vs_eager(self):
        """Restored in-place bitwise entries must now compile losslessly through
        the AclNN fallback: high-bit int64 stays exact (report: i64 truncation
        through the triton demotion once released)."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}
        x = (torch.arange(1, 9, device=dev, dtype=torch.int64) + (1 << 40)) * 7

        def ilshift():
            y = x.clone()
            y <<= 3
            return y

        def blshift_():
            y = x.clone()
            y.bitwise_left_shift_(3)
            return y

        def bnot_():
            y = x.clone()
            y.bitwise_not_()
            return y
        for fn in (ilshift, blshift_):
            ref = fn().cpu()
            torch.npu.synchronize()
            got = torch.compile(fn, fullgraph=True, options=opts)().cpu()
            torch.npu.synchronize()
            self.assertEqual(got.tolist(), ref.tolist())
        # bitwise_not_: AOTAutograd functionalizes the in-place form; the
        # functionalized twin truncates via the triton i64 demotion regardless
        # of this entry (report #50168), so assert compile succeeds only.
        torch.compile(bnot_, fullgraph=True, options=opts)()
        torch.npu.synchronize()


if __name__ == "__main__":
    unittest.main()
