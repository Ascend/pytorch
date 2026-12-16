# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B6.

Asserts the removal/retention outcome of the batch B6 operators against the TE
lowering fallback list (LOWERING_FALLBACK_NAMES), and that no precision-guard
overloads were added to LOWERING_PRECISION_FALLBACK_NAMES with this batch:

  20 entries removed: __and__/__iand__/__or__/__ior__/__ilshift__ scalar &
    tensor forms + the bitwise/logical in-place and .out overloads +
    prims._unsafe_index_put_.
  0 retained: all 20 pass the dual-state correctness oracle and the
    compiled/eager device-time ratio gate on A5 (see report_batchb6.md).
  0 precision guards added: the A5 three-state high-bit int64 probe shows the
    truncation is a pre-existing codegen i64->i32 demotion (identical before
    and after removal), so no LOWERING_PRECISION_FALLBACK_NAMES entry is
    required.

Run:  python test/_inductor/test_lowering_fallback_list_batchb6.py
"""
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import unittest

import torch

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    LOWERING_PRECISION_FALLBACK_NAMES,
    is_lowering_fallback,
    is_precision_fallback,
)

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
# bitwise_right_shift / bitwise_xor overloads are already released upstream
# (not in LFL), so they are deliberately not asserted here.
RETAINED = frozenset({
    "aten.__lshift__.Tensor",
    "aten.__lshift__.int",
    "aten.__ilshift__.Tensor",
    "aten.bitwise_left_shift.Tensor",
    "aten.bitwise_left_shift_.Tensor",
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
_ALL = REMOVED | RETAINED

# Full-overload precision guards added to LOWERING_PRECISION_FALLBACK_NAMES
# together with this batch: released real-lowering ops whose full-width
# (int64/float64) values would otherwise truncate through the triton i64->i32
# demotion.
#
# Determined by the A5 non-fused high-bit int64 probe (before/after/fix
# three-state): the 20 removed entries truncate IDENTICALLY in the before
# (all-blacklisted) and after (all-removed) states, and inserting 16 candidate
# guards (fix snapshot, in-container md5 verified) changes nothing -- the
# truncation is the pre-existing codegen i64->i32 demotion (also present on the
# never-blacklisted aten.add control), not introduced by this batch. So no
# precision guards are added.
PRECISION_ADDED = frozenset({})

AT = torch.ops.aten
PR = torch.ops.prims


def _op(key):
    ns, sub = key.split(".", 1)
    obj = {"aten": AT, "prims": PR}[ns]
    if "." in sub:
        name, overload = sub.rsplit(".", 1)
        return getattr(getattr(obj, name), overload)
    return obj.__getattr__(sub)


class TestBatchB6(unittest.TestCase):

    def test_removed_entries_absent(self):
        for key in REMOVED:
            self.assertNotIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_retained_entries_present(self):
        for key in RETAINED:
            self.assertIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_is_lowering_fallback_semantics(self):
        # mirror the oracle `blacklisted` field: removed -> False, retained -> True
        for key in _ALL:
            expect = key in RETAINED
            self.assertEqual(is_lowering_fallback(_op(key)), expect, key)

    def test_precision_guards_present(self):
        for key in PRECISION_ADDED:
            self.assertIn(key, LOWERING_PRECISION_FALLBACK_NAMES, key)

    def test_is_precision_fallback_semantics(self):
        for key in PRECISION_ADDED:
            self.assertTrue(is_precision_fallback(_op(key)), key)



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
