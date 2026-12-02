import unittest
from types import SimpleNamespace

import sympy
import torch
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv

from torch_npu._inductor.codegen.ir import remove_zero_terms_impl


class TestPointwiseCatIndexing(unittest.TestCase):
    def setUp(self):
        self.p = sympy.Symbol("p", integer=True, nonnegative=True)
        self.enterContext(V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())))

    def enterContext(self, context):
        result = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return result

    def test_negative_floor_division_is_preserved(self):
        expr = FloorDiv(-self.p, 2)
        result = remove_zero_terms_impl(expr, {self.p: 3})
        self.assertEqual([result.subs(self.p, i) for i in range(3)], [0, -1, -1])

    def test_only_proven_zero_quotients_are_removed(self):
        self.assertEqual(remove_zero_terms_impl(FloorDiv(self.p, 4), {self.p: 3}), 0)
        for expr in (FloorDiv(self.p - 1, 4), FloorDiv(self.p, 2)):
            result = remove_zero_terms_impl(expr, {self.p: 3})
            self.assertEqual(
                [result.subs(self.p, i) for i in range(3)],
                [expr.subs(self.p, i) for i in range(3)],
            )


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestPointwiseCatFlipNPU(unittest.TestCase):
    def test_cat_view_slice_flip_forward_and_backward(self):
        def forward(a, b):
            cat = torch.ops.aten.cat.default([a, b], 1)
            view = torch.ops.aten.view.default(cat, [4])
            sliced = torch.ops.aten.slice.Tensor(view, 0, 0, 3)
            return (torch.ops.aten.flip.default(sliced, [0]),)

        for force in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(force_pointwise_cat=force, dtype=dtype):
                    torch._dynamo.reset()
                    with config.patch(
                        force_pointwise_cat=force, force_disable_caches=True
                    ):
                        compiled = torch.compile(forward, fullgraph=True)
                        for seed in range(5):
                            torch.manual_seed(seed)
                            a = torch.randn(
                                2, 1, device="npu", dtype=dtype, requires_grad=True
                            )
                            b = torch.randn(
                                2, 1, device="npu", dtype=dtype, requires_grad=True
                            )
                            expected = forward(a, b)
                            actual = compiled(a, b)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            # Independent CPU oracle for both values and gradients.
                            cpu = torch.stack(
                                (
                                    a[1, 0].detach().cpu(),
                                    b[0, 0].detach().cpu(),
                                    a[0, 0].detach().cpu(),
                                )
                            )
                            torch.testing.assert_close(
                                actual[0].detach().cpu(), cpu, rtol=0, atol=0
                            )
                            grad = torch.tensor([1, 2, 3], device="npu", dtype=dtype)
                            da, db = torch.autograd.grad(actual[0], (a, b), grad)
                            torch.testing.assert_close(
                                da.cpu(),
                                torch.tensor([[3], [1]], dtype=dtype),
                                rtol=0,
                                atol=0,
                            )
                            torch.testing.assert_close(
                                db.cpu(),
                                torch.tensor([[2], [0]], dtype=dtype),
                                rtol=0,
                                atol=0,
                            )


if __name__ == "__main__":
    unittest.main()
