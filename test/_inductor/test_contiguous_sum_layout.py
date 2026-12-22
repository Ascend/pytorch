import unittest
import torch
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)

import torch_npu  # noqa: F401
from version_mark import runIfVersion


@unittest.skipUnless(torch.npu.is_available(), "NPU is not available")
class TestContiguousSumLayoutNPU(TestCase):
    @runIfVersion(max="2.13")
    @parametrize("dynamic", (False, True))
    @parametrize("width", (63, 64))
    @parametrize("consume_result", (False, True))
    def test_bias_gradient_and_broadcast_consumer(self, dynamic, width, consume_result):
        def fn(value):
            grouped = value.reshape(4, 12, 128, width)
            bias = grouped.permute(0, 2, 1, 3).reshape(512, 12 * width).sum(0)
            if consume_result:
                return bias, grouped + bias.reshape(1, 12, 1, width)
            return bias

        torch.manual_seed(0)
        value = torch.randn((48, 128, width), device="npu", dtype=torch.float32)
        expected = fn(value)
        try:
            compiled = torch.compile(fn, backend="inductor", dynamic=dynamic, fullgraph=True)
            actual = compiled(value)
            torch.npu.synchronize()
            self.assertEqual(actual, expected, atol=2e-4, rtol=1e-3)
        finally:
            torch._dynamo.reset()


instantiate_parametrized_tests(TestContiguousSumLayoutNPU)


if __name__ == "__main__":
    run_tests()
