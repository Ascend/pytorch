import os

import torch
from torch.testing._internal.common_utils import run_tests
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

from testutils import TestUtils
from version_mark import runIfVersion


os.environ["NPU_INDUCTOR_FALLBACK_LIST"] = "aten.div,aten.add.Tensor"


class TestFallback(TestUtils):

    def add_op(self, x, y):
        return x / y

    @runIfVersion(max="2.13")
    def test_add_fallback_detection(self):

        compiled_add = torch.compile(self.add_op, backend="inductor")

        x = torch.randn(4, 4, dtype=torch.float32).to("npu")
        y = torch.randn(4, 4, dtype=torch.float32).to("npu")

        _ , codes = run_and_get_code(compiled_add, x, y)

        self.assertTrue('unk_fused_div' not in codes[0])

    @config.patch(force_disable_caches=True)
    def test_select_backward_fallback(self):
        def select_backward(grad):
            return torch.ops.aten.select_backward.default(grad, [grad.size(0), 2], -1, 0)

        grad = torch.randn(257, device="npu")
        compiled = torch.compile(select_backward, fullgraph=True)
        actual, codes = run_and_get_code(compiled, grad)

        self.assertIn("aten.select_backward.default(", "\n".join(codes))
        self.assertEqual(actual, select_backward(grad))


if __name__ == "__main__":
    run_tests()
