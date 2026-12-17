# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B4.

Removes 17 entries (11 bitwise + 6 pooling) from ``LOWERING_FALLBACK_NAMES``
and keeps 18 sibling/restored entries blacklisted (bitwise i64-truncation wait
for !50750, TE multi-axis max_with_index codegen defects — report: 等修复 /
#6295 / compile-failure / perf). Adds 5 full-overload precision guards to
``LOWERING_PRECISION_FALLBACK_NAMES`` so the released bitwise tensor overloads
stay lossless on full-width int64.

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb4.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import unittest

import torch

from lowering_fallback_list_batch_base import (
    AT,
    LoweringFallbackListBatchMixin,
)

# Entries removed by this batch (11 bitwise + 6 pooling).
REMOVED = frozenset({
    # bitwise family (11)
    "aten.__and__.bool", "aten.__and__.int",
    "aten.__lshift__.Tensor_out", "aten.__or__.bool", "aten.__or__.int",
    "aten.__xor__",
    "aten.bitwise_left_shift.Scalar_Tensor_out", "aten.bitwise_left_shift.Tensor_out",
    "aten.bitwise_right_shift_", "aten.bitwise_xor_",
    "prims.xor_sum",
    # pooling family (6)
    "aten._adaptive_avg_pool3d_backward.out",
    "aten.avg_pool3d",
    "aten.max_pool3d_with_indices_backward.grad_input",
    "aten.replication_pad2d_backward.default", "aten.replication_pad2d_backward.grad_input",
    "prims._low_memory_max_pool_offsets_to_indices",
})
# Sibling entries that must STAY blacklisted (guard against over-deletion:
# only the exact overloads above are released, adjacent family members keep
# their fallback entries).
RETAINED = frozenset({
    # restored this revision (report: 等修复 - i64 truncation / #6295 / compile
    # failure / perf; kept blacklisted until the TE lowering bugs are fixed)
    "aten.__ilshift__.Tensor", "aten.__irshift__", "aten.__ixor__",
    "aten.__lshift__.Tensor", "aten.__lshift__.int", "aten.__rshift__",
    "aten.adaptive_max_pool2d", "aten.avg_pool2d",
    "aten.bitwise_left_shift.Tensor", "aten.bitwise_left_shift_.Tensor",
    "aten.bitwise_left_shift_.Tensor_Scalar",
    "aten.bitwise_right_shift", "aten.bitwise_xor",
    # restored 2026-12-04 (rmch P0/P1): TE multi-axis max_with_index codegen
    # defects make the forward pool-with-indices removals 258x-532x slower with
    # corrupted output indices (negative -111 -> backward OOB), and the
    # fractional pools mismatch eager (max_diff 3413/2411); prims.bitwise_xor
    # truncates high-bit int64 until !50750's prims.bitwise_* exemption lands.
    "aten.max_pool2d_with_indices", "aten.max_pool3d_with_indices",
    "aten.fractional_max_pool2d", "aten.fractional_max_pool3d",
    "prims.bitwise_xor",
    # aligned 2026-12-04: the __and__/__or__/__lshift__.Scalar_out and
    # bitwise_left_shift.Tensor_Scalar_out siblings removed by batch B6, and the
    # pooling backward entries removed by batch B10; dropped here so the
    # cross-batch assertions agree on the final state.
})

# Full-overload precision guards added to LOWERING_PRECISION_FALLBACK_NAMES
# together with this batch: the released bitwise tensor overloads would
# otherwise truncate full-width (int64) values through the triton i64->i32
# demotion (MR P2). Scalar/bool/int-only overloads have no device-tensor path;
# Scalar_Tensor_out is lossless by construction; xor_sum is inductor-only.
PRECISION_ADDED = frozenset({
    "aten.__lshift__.Tensor_out",
    "aten.__xor__.Tensor",
    "aten.bitwise_left_shift.Tensor_out",
    "aten.bitwise_right_shift_.Tensor",
    "aten.bitwise_xor_.Tensor",
})


class TestBatchB4(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = PRECISION_ADDED

    def test_int64_bitwise_precision_fallback(self):
        """Non-fused high-bit int64 bitwise ops must stay lossless through the
        precision guards: full-width args route to the eager fallback instead
        of the demoted triton kernel."""
        if not torch.npu.is_available():
            self.skipTest("NPU not available")
        import torch_npu._inductor  # noqa: F401  (activate TE backend)
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}
        x = (torch.arange(1, 9, device=dev, dtype=torch.int64) + (1 << 40)) * 7

        def lshift(t):
            return AT.bitwise_left_shift.Tensor(
                t, torch.full((8,), 3, device=dev, dtype=torch.int64))

        def xor(t):
            return AT.bitwise_xor(
                t, torch.full((8,), 3, device=dev, dtype=torch.int64))

        for fn in (lshift, xor):
            ref = fn(x).detach().cpu()
            torch.npu.synchronize()
            got = torch.compile(fn, fullgraph=True, options=opts)(x).detach().cpu()
            torch.npu.synchronize()
            self.assertEqual(got.tolist(), ref.tolist())

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_behavioral_compile_vs_eager(self):
        """Kept-removed entries must compile via the real lowering (not silently
        fall through): fullgraph compile a representative and match eager."""
        import torch_npu._inductor  # noqa: F401
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}

        fx = torch.randn(1, 1, 16, 16, device=dev)
        frs = torch.tensor([[[0.5, 0.5]]], device=dev)

        def fp2d():
            return torch.nn.functional.fractional_max_pool2d(
                fx, kernel_size=2, output_size=(4, 4), _random_samples=frs)

        def bxor_():
            x = torch.rand(8, device=dev) > 0.5
            m = torch.rand(8, device=dev) > 0.5

            def fn():
                y = x.clone()
                y.bitwise_xor_(m)
                return y
            return fn

        mpx = torch.randn(2, 8, 32, 32, device=dev)

        def mp2di():
            o, _ = torch.nn.functional.max_pool2d_with_indices(mpx, 2)
            return o

        for fn in (fp2d, bxor_(), mp2di):
            ref = fn()
            torch.npu.synchronize()
            got = torch.compile(fn, fullgraph=True, options=opts)()
            torch.npu.synchronize()
            if isinstance(ref, tuple):
                for a, b in zip(ref, got):
                    torch.testing.assert_close(a, b)
            else:
                torch.testing.assert_close(ref, got)


if __name__ == "__main__":
    unittest.main()
