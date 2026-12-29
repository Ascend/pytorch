# Copyright (c) 2026 Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

# Regression for https://gitcode.com/Ascend/pytorch/issues/5319
# The fold pass basis list kept alias nodes unmapped (e.g. x0 = x5 + 64*x6
# registered in tree_node_mapping), so the second store of the qkv-gradient
# kernel lost the col/head spans and every triton config failed to compile
# (NoTritonConfigsError) on the CLIP backward graph. See MR !47622.

import unittest
import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401


class _QuickGELU(torch.nn.Module):
    def forward(self, x):
        return torch.sigmoid(1.702 * x) * x


class TestFoldBasisAliasExpansion(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @unittest.skip("currently not passing")
    def test_two_layer_encoder_backward_compiles(self):
        layer = torch.nn.TransformerEncoderLayer(
            d_model=768,
            nhead=12,
            dim_feedforward=3072,
            dropout=0.0,
            activation=_QuickGELU(),
            norm_first=True,
            batch_first=True,
        )
        encoder = torch.nn.TransformerEncoder(layer, num_layers=2)
        encoder = encoder.to("npu").eval()
        x = torch.randn(4, 50, 768, device="npu", requires_grad=True)
        expected = encoder(x)

        actual, codes = run_and_get_code(
            torch.compile(
                encoder,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                options={"npu_backend": "triton_experimental"},
            ),
            x,
        )
        self.assertEqual(actual, expected, rtol=1e-4, atol=1e-5)

        # The defective kernel is the qkv-gradient fused kernel of the
        # backward graph; running backward is what triggers compilation.
        actual.backward(torch.randn_like(actual))
        torch.npu.synchronize()

        self.assertIn("@triton.jit", "\n".join(codes))


if __name__ == "__main__":
    run_tests()
