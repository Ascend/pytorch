import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
from torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass import (
    fold_reduce,
)


class TestFoldReduce(TestUtils):
    def _check_mean(self, fn, x, *, folded):
        gm = make_fx(fn, tracing_mode="fake")(x)
        expected = gm(x)

        fold_reduce(gm.graph)

        has_mean = any(n.target is torch.ops.aten.mean.dim for n in gm.graph.nodes)
        self.assertEqual(has_mean, not folded)
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(x), expected, rtol=0, atol=0)

    def test_singleton_mean_is_folded(self):
        x = torch.arange(6, dtype=torch.float16).reshape(2, 1, 3, 1)
        for dims in ([1], [-1, -3]):
            for keepdim in (False, True):
                with self.subTest(dims=dims, keepdim=keepdim):
                    self._check_mean(lambda t: t.mean(dims, keepdim), x, folded=True)

    def test_mean_keeps_reduction_or_cast(self):
        x = torch.arange(6, dtype=torch.float16).reshape(2, 1, 3)
        self._check_mean(lambda t: t.mean(2), x, folded=False)
        self._check_mean(lambda t: t.mean(1, dtype=torch.float32), x, folded=False)


if __name__ == "__main__":
    run_tests()
