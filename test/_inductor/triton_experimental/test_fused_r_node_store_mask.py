# Copyright (c) 2026 Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

# Regression for https://gitcode.com/Ascend/pytorch/issues/5146
# A fused r-node store address (registered in tree_node_mapping, e.g. r0_2 =
# 14*r0_4 + r0_3) was treated as an outer scalar, so the store lost r0_mask
# and pad lanes wrote through the row boundary. SAM window-attention softmax
# then produced full NaN rows. See MR !47195.

import re
import unittest

import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401


def _ta_compiles_online_softmax():
    """The scalar-accumulator online-softmax kernel forms this regression
    exercises compile only on triton-ascend >= 3.6: the 3.2.x bisheng cannot
    inline triton_helpers.online_softmax_combine for them (AttributeError
    NoneType during type inference). Escape path: verify on a TA 3.6+
    environment."""
    try:
        import triton

        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
        return (major, minor) >= (3, 6)
    except Exception:
        return False


@unittest.skipUnless(
    _ta_compiles_online_softmax(),
    "requires triton-ascend >= 3.6 (the 3.2.x bisheng cannot compile the "
    "scalar-accumulator online-softmax kernel forms this test produces; "
    "verify on a triton-ascend 3.6+ environment)",
)
class TestFusedRNodeStoreMask(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def test_rel_pos_softmax_store_keeps_reduction_mask(self):
        # 196 = 14 x 14 with R0_BLOCK=16 leaves 2 pad lanes per segment;
        # batch 400 (25 windows x 16 heads) makes autotune pick a pad-lane
        # config, which is required to trigger.
        bh, qh, kw, wn = 400, 14, 14, 196

        def window_attn_prob(scores, rel_h, rel_w):
            x = scores.view(bh, qh, kw, qh, kw)
            x = x + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]
            x = x.view(bh, wn, wn)
            return x.softmax(dim=-1)

        torch.manual_seed(0)
        scores = torch.randn(bh, wn, wn, device="npu")
        scores[7] = float("-inf")
        scores[100] = float("-inf")
        rel_h = torch.randn(bh, qh, kw, qh, device="npu")
        rel_w = torch.randn(bh, qh, qh, kw, device="npu")
        expected = window_attn_prob(scores, rel_h, rel_w)

        actual, codes = run_and_get_code(
            torch.compile(
                window_attn_prob,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                options={"npu_backend": "triton_experimental"},
            ),
            scores,
            rel_h,
            rel_w,
        )

        source = "\n".join(codes)
        stores = [line for line in source.splitlines() if "tl.store" in line]
        self.assertTrue(stores, "expected at least one tl.store in the kernel")
        masked = [line for line in stores if re.search(r"r0_mask|r0mask", line)]
        self.assertTrue(
            masked,
            "store lost the reduction mask (issue #5146 / MR !47195 reproduced)",
        )
        self.assertEqual(actual, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    run_tests()
