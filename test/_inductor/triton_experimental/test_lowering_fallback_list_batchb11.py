# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B11.

Removes 8 bitwise/shift entries from ``LOWERING_FALLBACK_NAMES`` that were kept
blacklisted by batch B4 pending the int64 bitwise demotion fix (#6295): once
!50750 (TE int64 bitwise kernel exemption, Closes #6295) landed, the released
overloads lower through the upstream pointwise path and keep a native *i64
signature, so full-width int64 is lossless. The in-place / xor / not siblings
still gated by #50168 stay in the blacklist (asserted by batch B4's RETAINED).

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb11.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import unittest

import torch

from lowering_fallback_list_batch_base import LoweringFallbackListBatchMixin

# Entries released by this batch (previously #6295-blocked in batch B4).
REMOVED = frozenset({
    "aten.__rshift__",
    "aten.__lshift__.Tensor",
    "aten.__lshift__.int",
    "aten.bitwise_left_shift.Tensor",
    "aten.bitwise_left_shift_.Tensor",
    "aten.bitwise_right_shift",
    "aten.bitwise_xor",
    "prims.bitwise_xor",
})


class TestBatchB11(LoweringFallbackListBatchMixin, unittest.TestCase):
    REMOVED = REMOVED
    RETAINED = frozenset()
    PRECISION_ADDED = frozenset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int64_bitwise_lossless_after_release(self):
        """The released bitwise/shift overloads must stay lossless on full-width
        int64 through the upstream real lowering (native *i64, no i32 demotion):
        high-bit (bit 40) operands must survive compile-vs-eager."""
        import torch_npu._inductor  # noqa: F401  (activate TE backend)
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        opts = {"npu_backend": "triton_experimental"}
        n = 8
        x = (torch.arange(1, n + 1, device=dev, dtype=torch.int64) + (1 << 40)) * 7
        m = torch.full((n,), (1 << 40) | 0x0F0F, dtype=torch.int64, device=dev)
        st = torch.full((n,), 3, dtype=torch.int64, device=dev)

        cases = {
            "aten.bitwise_xor": lambda: torch.bitwise_xor(x, m),
            "aten.bitwise_right_shift": lambda: torch.bitwise_right_shift(x, 3),
            "aten.bitwise_left_shift.Tensor": lambda: torch.bitwise_left_shift(x, st),
            "aten.bitwise_left_shift_.Tensor": lambda: (lambda y: (y.bitwise_left_shift_(st), y)[1])(x.clone()),
            "aten.__lshift__.Tensor": lambda: x << st,
            "aten.__lshift__.int": lambda: x << 3,
            "aten.__rshift__": lambda: x >> 3,
            "prims.bitwise_xor": lambda: torch.ops.prims.bitwise_xor(x, m),
        }
        for key, fn in cases.items():
            ref = fn().detach().cpu()
            torch.npu.synchronize()
            got = torch.compile(fn, fullgraph=True, options=opts)().detach().cpu()
            torch.npu.synchronize()
            self.assertEqual(got.tolist(), ref.tolist(), key)


if __name__ == "__main__":
    unittest.main()
