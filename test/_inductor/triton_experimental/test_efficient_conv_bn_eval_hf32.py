# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

import unittest

import torch
from torch import nn
from torch._dynamo.utils import counters
from torch._inductor import config as inductor_config

import torch_npu  # noqa: F401


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestEfficientConvBNEvalPrecision(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        self._saved_allow_hf32 = torch.npu.conv.allow_hf32
        counters["inductor"].clear()

    def tearDown(self):
        torch.npu.conv.allow_hf32 = self._saved_allow_hf32
        torch._dynamo.reset()

    @staticmethod
    def _make_model(device):
        conv = nn.Conv3d(3, 32, 3, stride=2, bias=True).to(device).eval()
        bn = nn.BatchNorm3d(32).to(device).eval()
        with torch.no_grad():
            bn.running_mean.normal_()
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.normal_()
            bn.bias.normal_()
        return conv, bn

    def _check(self, allow_hf32, atol, rtol):
        torch.npu.conv.allow_hf32 = allow_hf32
        device = "npu"
        conv, bn = self._make_model(device)
        x = torch.rand(2, 3, 48, 48, 48, device=device)

        with torch.no_grad():
            expected = bn(conv(x))

        counters["inductor"].clear()
        torch._dynamo.reset()
        with inductor_config.patch(
            {
                "efficient_conv_bn_eval_fx_passes": True,
                "force_disable_caches": True,
            }
        ):
            compiled = torch.compile(lambda t: bn(conv(t)))
            with torch.no_grad():
                actual = compiled(x)

        self.assertGreaterEqual(
            counters["inductor"]["efficient_conv_bn_eval"], 1
        )
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_ieee_precision(self):
        self._check(allow_hf32=False, atol=1e-5, rtol=1e-5)

    def test_hf32_precision(self):
        self._check(allow_hf32=True, atol=3e-3, rtol=3e-3)


if __name__ == "__main__":
    unittest.main()
