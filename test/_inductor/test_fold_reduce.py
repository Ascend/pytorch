import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
from torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass import (
    fold_reduce,
)


class TestFoldReduce(TestUtils):
    def _check_reduction(self, fn, x, target, *, folded):
        gm = make_fx(fn, tracing_mode="fake")(x)
        self.assertTrue(any(n.target is target for n in gm.graph.nodes))
        expected = gm(x)

        fold_reduce(gm.graph)

        has_reduce = any(n.target is target for n in gm.graph.nodes)
        self.assertEqual(has_reduce, not folded)
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(x), expected, rtol=0, atol=0)

    def test_singleton_mean_is_folded(self):
        x = torch.arange(6, dtype=torch.float16).reshape(2, 1, 3, 1)
        target = torch.ops.aten.mean.dim
        for dims in ([1], [-1, -3]):
            for keepdim in (False, True):
                with self.subTest(dims=dims, keepdim=keepdim):
                    self._check_reduction(lambda t: t.mean(dims, keepdim), x, target, folded=True)

    def test_mean_keeps_reduction_or_cast(self):
        x = torch.arange(6, dtype=torch.float16).reshape(2, 1, 3)
        target = torch.ops.aten.mean.dim
        self._check_reduction(lambda t: t.mean(2), x, target, folded=False)
        self._check_reduction(lambda t: t.mean(1, dtype=torch.float32), x, target, folded=False)

    def test_singleton_amax_amin_are_folded(self):
        x = torch.tensor([-3.0, 0.0, 2.0]).reshape(1, 3, 1)
        for target in (torch.ops.aten.amax.default, torch.ops.aten.amin.default):
            for dims in ([0], [-1, -3]):
                for keepdim in (False, True):
                    with self.subTest(target=target, dims=dims, keepdim=keepdim):
                        self._check_reduction(lambda t: target(t, dims, keepdim), x, target, folded=True)
            with self.subTest(target=target, dims=[1]):
                self._check_reduction(lambda t: target(t, [1]), x, target, folded=False)

    def test_singleton_prod_is_folded(self):
        target = torch.ops.aten.prod.dim_int
        for x in (torch.tensor([-3.0, 0.0, 2.0]).reshape(1, 3, 1), torch.ones(1, 1, 1)):
            for dim in (0, -1):
                for keepdim in (False, True):
                    with self.subTest(shape=x.shape, dim=dim, keepdim=keepdim):
                        self._check_reduction(lambda t: t.prod(dim, keepdim), x, target, folded=True)

    def test_prod_keeps_reduction_or_cast(self):
        x = torch.tensor([2, 3, 4], dtype=torch.int32).reshape(1, 3, 1)
        target = torch.ops.aten.prod.dim_int
        self._check_reduction(lambda t: t.prod(1, dtype=torch.int32), x, target, folded=False)
        self._check_reduction(lambda t: t.prod(0), x, target, folded=False)
        self._check_reduction(lambda t: t.prod(0, dtype=torch.int32), x, target, folded=True)


if __name__ == "__main__":
    run_tests()
