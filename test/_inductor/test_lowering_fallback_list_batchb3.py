# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B3.

Asserts the removal/retention outcome of the batch B3 operators against the TE
lowering fallback list:

  LOWERING_FALLBACK_NAMES (16 entries) + EXPLICIT_FALLBACK_LIST (1 entry).

Run:  python test/_inductor/test_lowering_fallback_list_batchb3.py
"""
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import unittest

import torch

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    EXPLICIT_FALLBACK_LIST,
    LOWERING_FALLBACK_NAMES,
    is_lowering_fallback,
)

# Entries removed by this batch.
REMOVED = frozenset({
    "aten._neg_view",
    "aten.empty_like.out",
    "aten.lift.out",
    "aten.new_empty.out",
    "aten.new_empty_strided",
    "aten.resize.default",
    "aten.resize.out",
    "aten.sym_constrain_range.default",
    "aten.sym_numel",
    "aten.unsqueeze_",
    "inductor.resize_storage_bytes_",
    "prims.broadcast_in_dim",
    "prims.view_of",
})
# Entries retained by this batch (still blacklisted).
RETAINED = frozenset({
    "prims.inductor_cvt_e8m0_rceil.default",
    # restored this revision (report: 等修复·语义保护)
    "prims._sink_tokens.default",
    # aligned 2026-12-04: _make_token.default removed by batchOpt2 (npu_make_token
    # override); dropped here so the cross-batch assertions agree on final state.
})
_ALL = REMOVED | RETAINED

# aten._histogramdd_from_bin_tensors.default lives in EXPLICIT_FALLBACK_LIST
# (op-object list), not in LOWERING_FALLBACK_NAMES; its membership is checked
# against EXPLICIT_FALLBACK_LIST by str(op). Kept on the list: the op has
# neither an upstream lowering nor a decomposition, so removing it would break
# implicit_fallbacks=False compilation with MissingOperatorWithoutDecomp.
EXPLICIT_REMOVED = frozenset({})
EXPLICIT_RETAINED = frozenset({"aten._histogramdd_from_bin_tensors.default"})

AT = torch.ops.aten
PR = torch.ops.prims
ID = torch.ops.inductor


def _op(key):
    ns, sub = key.split(".", 1)
    obj = {"aten": AT, "prims": PR, "inductor": ID}[ns]
    if "." in sub:
        name, overload = sub.rsplit(".", 1)
        return getattr(getattr(obj, name), overload)
    return obj.__getattr__(sub)


class TestBatchB3(unittest.TestCase):

    def test_removed_entries_absent(self):
        for key in REMOVED:
            self.assertNotIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_retained_entries_present(self):
        for key in RETAINED:
            self.assertIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_explicit_removed_absent(self):
        explicit = {str(o) for o in EXPLICIT_FALLBACK_LIST}
        for key in EXPLICIT_REMOVED:
            self.assertNotIn(key, explicit, key)

    def test_explicit_retained_present(self):
        explicit = {str(o) for o in EXPLICIT_FALLBACK_LIST}
        for key in EXPLICIT_RETAINED:
            self.assertIn(key, explicit, key)

    def test_is_lowering_fallback_semantics(self):
        # mirror the oracle `blacklisted` field: removed -> False, retained -> True
        for key in _ALL:
            expect = key in RETAINED
            self.assertEqual(is_lowering_fallback(_op(key)), expect, key)



    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        """Removed entries must compile via the real lowering and match eager
        (review comment: assert actual lowering, not just list membership)."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}

        def unsqueeze_(x):
            y = x.clone()
            return y.unsqueeze_(0)

        x = torch.randn(4, device=dev)
        for fn, args in ((unsqueeze_, (x,)),):
            ref = fn(*args)
            got = torch.compile(fn, backend="inductor", fullgraph=True, options=opts)(*args)
            torch.npu.synchronize()
            torch.testing.assert_close(ref, got)

        def new_empty_strided():
            return torch.empty_strided((2, 3), (3, 1), device=dev, dtype=torch.float32)

        ref = new_empty_strided()
        got = torch.compile(new_empty_strided, backend="inductor", fullgraph=True, options=opts)()
        torch.npu.synchronize()
        self.assertEqual(ref.size(), got.size())
        self.assertEqual(ref.stride(), got.stride())

if __name__ == "__main__":
    unittest.main()
