# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Tests for the aten.index_select wrap_neg indirect-load lowering and the
x[idx] simple-row-gather routing: registration state, numerical correctness
across dims/ranks/dtypes/index dtypes, negative indices and slice-offset
gathers (including fusion into reduction kernels), and the aclnn-extern forms
(precision-fallback dtypes, 0-dim index).
"""

import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor.decomposition import decompositions
from torch._inductor.lowering import lowerings
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental import lowering

aten = torch.ops.aten

requires_npu = unittest.skipUnless(torch.npu.is_available(), "requires an NPU")


class TestIndexSelectLowering(TestCase):
    # -- registration -------------------------------------------------
    def test_index_select_removed_from_decompositions(self):
        # npu_index_select owns aten.index_select; the upstream decomp must be gone.
        for op in (aten.index_select, aten.index_select.default):
            self.assertNotIn(op, decompositions)

    def test_index_select_has_npu_lowering(self):
        fn = lowerings.get(aten.index_select.default)
        self.assertIsNotNone(fn, "aten.index_select.default has no registered lowering")
        self.assertIs(getattr(fn, "__wrapped__", None), lowering.npu_index_select)

    def test_index_select_out_not_registered(self):
        # The 3-arg lowering must not bind the 4-arg aten.index_select.out.
        self.assertNotIn(aten.index_select.out, lowerings)

    # -- numerics -----------------------------------------------------
    def _check(self, fn, *args, rtol=None, atol=None):
        compiled = torch.compile(fn, options={"npu_backend": "triton_experimental"})
        torch.testing.assert_close(compiled(*args), fn(*args), rtol=rtol, atol=atol)

    @requires_npu
    def test_index_select_leading_dim(self):
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    @requires_npu
    def test_index_select_non_leading_dim(self):
        # Non-leading dim lowers to the same wrap_neg indirect load.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([2, 15, 0], device="npu")
        self._check(lambda x, i: torch.index_select(x, 1, i), x, idx)

    @requires_npu
    def test_index_select_rank3(self):
        # Non-leading dim on a rank-3 tensor: also the wrap_neg indirect load.
        x = torch.randn(4, 8, 16, device="npu")
        idx = torch.tensor([1, 3, 0], device="npu")
        self._check(lambda x, i: torch.index_select(x, 1, i), x, idx)

    @requires_npu
    def test_index_select_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(8, 16, device="npu", dtype=dtype)
                idx = torch.tensor([3, 0, 7, 1], device="npu")
                self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    @requires_npu
    def test_index_select_int32_index(self):
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu", dtype=torch.int32)
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    @requires_npu
    def test_simple_row_gather_index(self):
        # x[idx] with a single leading-dim 1-D int index == index_select(x, 0, idx)
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 7, 1], device="npu")
        self._check(lambda x, i: x[i], x, idx)

    @requires_npu
    def test_simple_row_gather_does_not_overmatch(self):
        # x[:, idx] is non-leading, so it must not take the leading-dim path.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([2, 15, 0], device="npu")
        self._check(lambda x, i: x[:, i], x, idx)

    @requires_npu
    def test_simple_row_gather_large_bf16(self):
        # bf16 [256,3072] gathered by a 2048-row index, several seeds against
        # one compiled fn (multi-seed nondeterminism check, kept light for
        # CI). x[idx] routes to the same wrap_neg indirect-load lowering as
        # index_select.
        def gather(x, i):
            return x[i]

        def sel(x, i):
            return torch.index_select(x, 0, i)

        cg = torch.compile(gather, options={"npu_backend": "triton_experimental"})
        cs = torch.compile(sel, options={"npu_backend": "triton_experimental"})
        for seed in range(4):
            torch.manual_seed(seed)
            x = torch.randn(256, 3072, device="npu", dtype=torch.bfloat16)
            idx = torch.randint(0, 256, (2048,), device="npu")
            torch.testing.assert_close(cg(x, idx), gather(x, idx))
            torch.testing.assert_close(cs(x, idx), sel(x, idx))

    # -- dtype guard: uint8/bool are masks in x[idx], not row indices --------
    def test_integer_index_dtype_excludes_byte_and_bool_mask(self):
        # uint8/bool are byte masks in x[idx], not integer row indices.
        for dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            self.assertTrue(lowering._is_integer_index_dtype(dtype), dtype)
        for dtype in (torch.bool, torch.uint8):
            self.assertFalse(lowering._is_integer_index_dtype(dtype), dtype)

    @requires_npu
    def test_simple_row_gather_uint8_byte_mask(self):
        # uint8 is a byte mask, not an integer row index; torch 2.15 rejects
        # uint8 indices at fake-tensor time, so assert the gate + use bool form.
        x = torch.randn(8, 16, device="npu")
        mask = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], device="npu", dtype=torch.uint8)
        self.assertFalse(lowering._is_integer_index_dtype(torch.uint8))
        self._check(lambda x, m: x[m.bool()], x, mask)

    @requires_npu
    def test_simple_row_gather_fused_pointwise(self):
        # x[idx] fused with pointwise ops must stay correct in a subgraph.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: (x[i] + 1.0) * 2.0, x, idx)

    @requires_npu
    def test_index_select_fused_pointwise(self):
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i) * 2.0 + 1.0, x, idx)

    # -- forms kept on the aclnn extern (precision dtypes / degenerate 0-d) ---
    @requires_npu
    def test_index_select_negative_dim(self):
        # dim=-1 canonicalizes to a non-leading dim: wrap_neg indirect load.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7], device="npu")
        self._check(lambda x, i: torch.index_select(x, -1, i), x, idx)

    @requires_npu
    def test_index_select_zero_dim_index(self):
        # 0-dim index stays on the aclnn extern.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor(3, device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    # -- indirect-load fallback (inner dim dynamic/large) must not wrap idx=0 --
    @requires_npu
    def test_large_weight_row_gather_does_not_wrap_zero(self):
        # Large weight forces the indirect-load fallback; idx=0 must not be
        # wrapped as negative (wrap_neg=False regression).
        x = torch.randn(4096, 64, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)
        self._check(lambda x, i: x[i], x, idx)

    # -- review fixes: negative index / slice offset / f64-i64-bool guard -----
    @requires_npu
    def test_simple_row_gather_negative_index(self):
        # x[idx] supports negative indices; idx==0 must not be remapped (wrap_neg=True).
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([-1, -2, 0, 3], device="npu")
        self._check(lambda x, i: x[i], x, idx)

    @requires_npu
    def test_index_select_slice_offset(self):
        # Sliced view's storage_offset must not be dropped by the gather lowering.
        a = torch.randn(12, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda a, i: torch.index_select(a[2:10], 0, i), a, idx)
        self._check(lambda a, i: a[2:10][i], a, idx)

    @requires_npu
    def test_index_select_slice_offset_dynamic(self):
        # dynamic=True models the slice offset as a symbolic stride (2*ks0), not a
        # static +32; the wrap_neg indirect load must stay correct either way.
        a = torch.arange(256, device="npu", dtype=torch.float32).reshape(16, 16)
        idx = torch.tensor([3, 0, 7, 1], device="npu")

        def fn(a, i):
            return torch.index_select(a[2:10], 0, i)

        compiled = torch.compile(fn, dynamic=True, options={"npu_backend": "triton_experimental"})
        torch.testing.assert_close(compiled(a, idx), fn(a, idx))

    @requires_npu
    def test_index_select_f64(self):
        # f64 data must not compile-crash (kept on the aclnn extern).
        x = torch.randn(8, 16, device="npu", dtype=torch.float64)
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    @requires_npu
    def test_index_select_i64_large(self):
        # i64 data > 2^31 must not be silently truncated to i32.
        x = (10 ** 12 + torch.arange(8 * 16, device="npu", dtype=torch.int64)).reshape(8, 16)
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    @requires_npu
    def test_index_select_bool(self):
        # bool data must be gathered correctly (plain indirect load).
        x = (torch.arange(8 * 16, device="npu") % 2 == 0).reshape(8, 16)
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i), x, idx)

    # -- fused into a reduction kernel: gather lowering must stay correct -----
    @requires_npu
    def test_index_select_sum_last(self):
        # gather + sum(dim=-1) in one reduction kernel.
        x = torch.randn(64, 128, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i).sum(dim=-1), x, idx)
        self._check(lambda x, i: x[i].sum(dim=-1), x, idx)

    @requires_npu
    def test_index_select_mean_last(self):
        # gather + mean(dim=-1) in one reduction kernel.
        x = torch.randn(64, 128, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i).mean(dim=-1), x, idx)

    @requires_npu
    def test_index_select_softmax_last(self):
        # gather + softmax(dim=-1) in one reduction kernel. Force the amax/exp/sum
        # decomposition: the online-softmax form needs
        # triton_helpers.online_softmax_combine, which the bisheng compiler can't
        # inline (AttributeError NoneType), and it isn't what this test pins.
        import torch._inductor.config as inductor_config

        prev = inductor_config.online_softmax
        inductor_config.online_softmax = False
        try:
            x = torch.randn(64, 128, device="npu")
            idx = torch.tensor([3, 0, 7, 1], device="npu")
            self._check(lambda x, i: torch.softmax(torch.index_select(x, 0, i), dim=-1), x, idx)
        finally:
            inductor_config.online_softmax = prev

    @requires_npu
    def test_index_select_amax_dim0(self):
        # gather + amax(dim=0) reduces over gathered rows.
        x = torch.randn(8, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda x, i: torch.index_select(x, 0, i).amax(dim=0), x, idx)

    # -- regression: t1==1 offset-doubling on plain indirect loads -----------
    @requires_npu
    def test_index_select_slice_offset_sum_last(self):
        # Storage-offset gather fused with a reduction must stay correct on the
        # wrap_neg indirect load (historical t1==1 constant-addend doubling).
        a = torch.randn(16, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda a, i: torch.index_select(a[2:10], 0, i).sum(dim=-1), a, idx)
        self._check(lambda a, i: (torch.index_select(a[2:10], 0, i) * 2).sum(dim=-1), a, idx)

    @requires_npu
    def test_index_select_slice_offset_sum_h512(self):
        # fp32 H=512: the historical doubling repro shape; wrap_neg indirect
        # load is correct on current triton-ascend (verified Ascend950DT).
        a = torch.randn(16, 512, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda a, i: torch.index_select(a[2:10], 0, i).sum(dim=-1), a, idx)
        self._check(lambda a, i: a[2:10][i].sum(dim=-1), a, idx)

    @requires_npu
    def test_index_select_slice_offset_sum_last_dynamic(self):
        a = torch.arange(256, device="npu", dtype=torch.float32).reshape(16, 16)
        idx = torch.tensor([3, 0, 7, 1], device="npu")

        def fn(a, i):
            return torch.index_select(a[2:10], 0, i).sum(dim=-1)

        compiled = torch.compile(fn, dynamic=True, options={"npu_backend": "triton_experimental"})
        torch.testing.assert_close(compiled(a, idx), fn(a, idx))

    @requires_npu
    def test_index_select_slice_offset_sum_last_large(self):
        b = torch.randn(64, 128, device="npu")
        idx = torch.tensor([40, 17, 55, 9], device="npu")  # view b[4:60] has 56 rows
        self._check(lambda b, i: torch.index_select(b[4:60], 0, i).sum(dim=-1), b, idx)

        def fn(b, i):
            return torch.index_select(b[4:60], 0, i).sum(dim=-1)

        compiled = torch.compile(fn, dynamic=True, options={"npu_backend": "triton_experimental"})
        torch.testing.assert_close(compiled(b, idx), fn(b, idx))

    @requires_npu
    def test_index_select_slice_offset_wide_h_pointwise(self):
        # H=8192 fp32 wide-row gather: plain indirect load. Sums allow fp32
        # accumulation slack (compiled reduction order differs from eager).
        w = torch.randn(16, 8192, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda w, i: torch.index_select(w[2:10], 0, i), w, idx)
        self._check(lambda w, i: w[2:10][i], w, idx)
        # Sums: compiled reduction order differs from eager; allow fp32 slack.
        self._check(lambda w, i: torch.index_select(w[2:10], 0, i).sum(dim=-1), w, idx,
                    rtol=1e-4, atol=1e-4)
        self._check(lambda w, i: w[2:10][i].sum(dim=-1), w, idx, rtol=1e-4, atol=1e-4)

    @requires_npu
    def test_index_select_slice_offset_various_h(self):
        # pow2 / wide H rows of several dtypes all stay on the plain indirect
        # load and must remain correct.
        for dtype, h in ((torch.float32, 1024), (torch.float32, 512),
                         (torch.float16, 2048), (torch.float16, 1024),
                         (torch.bfloat16, 2048), (torch.int32, 1024)):
            w = torch.randn(16, h, device="npu").to(dtype)
            idx = torch.tensor([3, 0, 7, 1], device="npu")
            self._check(lambda w, i: torch.index_select(w[2:10], 0, i), w, idx)
            self._check(lambda w, i: w[2:10][i], w, idx)

    @requires_npu
    def test_index_select_computed_index_reduction(self):
        # index_select(a, 0, i + 2): sympy folds the constant into the gather
        # address, hitting the t1==1 offset-doubling without the fix.
        a = torch.randn(16, 16, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(lambda a, i: torch.index_select(a, 0, i + 2).sum(dim=-1), a, idx)

        def fn(a, i):
            return torch.index_select(a, 0, i + 2).sum(dim=-1)

        compiled = torch.compile(fn, dynamic=True, options={"npu_backend": "triton_experimental"})
        torch.testing.assert_close(compiled(a, idx), fn(a, idx))

    @requires_npu
    def test_embedding_computed_index_reduction(self):
        # F.embedding(i + 2, w) + reduction: constant addend must not fold into
        # the gather address.
        w = torch.randn(16, 32, device="npu")
        idx = torch.tensor([3, 0, 7, 1], device="npu")
        self._check(
            lambda w, i: torch.nn.functional.embedding(i + 2, w).sum(dim=-1), w, idx
        )


if __name__ == "__main__":
    run_tests()
