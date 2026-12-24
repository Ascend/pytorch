import unittest
from types import SimpleNamespace

import torch
from torch._inductor import config
from torch._inductor.codegen.triton import HelperFunctions, TritonCSEVariable
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.shape_propagation import get_broadcasted_shape
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V, ops
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils._sympy.value_ranges import ValueRanges

from torch_npu._inductor.codegen.kernel_analysis import ReductionAnalysis
from torch_npu._inductor.ir import num_splits
from test_linear_codegen_execution_plan import LinearKernelFixture
import test_linear_codegen_axis_analysis as fixtures


class TestScanSplitting(TestCase):
    def test_split_selection(self):
        graph = SimpleNamespace(sizevars=SizeVarAllocator(), has_feature=lambda *_: False)
        cases = (
            ("npu", "scan", [], (ReductionHint.INNER, 1)),
            ("npu", "scan", [31], (ReductionHint.DEFAULT, 1)),
            ("cuda", "scan", [], (ReductionHint.INNER, 100)),
            ("npu", "sum", [], (ReductionHint.INNER, 100)),
        )
        with V.set_graph_handler(graph), config.patch(split_reductions=True):
            for device, reduction_type, ranges, expected in cases:
                with self.subTest(device=device, reduction_type=reduction_type, ranges=ranges):
                    actual = num_splits(
                        device=torch.device(device),
                        dst_dtype=torch.float32,
                        src_dtype=torch.float32,
                        inner_fn=None,
                        ranges=ranges,
                        reduction_ranges=[100],
                        reduction_type=reduction_type,
                        reduction_numel=100,
                    )
                    self.assertEqual(actual, expected)


class TestScanCodegen(LinearKernelFixture, TestCase):
    node = fixtures.TestCoordinateLinearization.node

    def run_scan(self, axes, *, whole, length=197, dtype=torch.float32, broadcast=False):
        space = (31,) * (len(axes) - 1)

        def combine(left, right):
            return (ops.add(left[0], right[0]),)

        def scan(i, r):
            row = i[0] if len(i) == 1 else i[0] * 31 + i[1]
            index = row * length + r[0]
            (value,) = ops.scan((dtype,), combine, (ops.load("input", index),))
            return ops.store("out", index, value)

        node = self.node("scan", space, (length,), fn=scan)
        kernel = self.kernel(whole=whole, space=space, reduction=(length,), vector_axes=axes)
        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        self.graph.get_dtype = lambda _: dtype
        (fact,) = ReductionAnalysis.collect_reduction_facts(
            node._body, node.get_name(), 0, self.sizevars, self.graph.get_dtype
        )
        bindings = tuple(zip(node._body.var_ranges, (root.axis_id for root in kernel.execution_plan.roots)))
        plan = ReductionAnalysis.plan_reduction(
            fact, kernel.execution_plan, bindings, self.sizevars, upcast_low_precision=True
        )
        kernel.current_node = node
        kernel.reduction_plans = {node.get_name(): plan}
        kernel.helper_functions = HelperFunctions()
        shape = ("1",) * len(axes) if broadcast else tuple(kernel.dense_size_list())
        value = TritonCSEVariable("input_value", ValueRanges.unknown(), dtype, shape)

        def add(left, right):
            return kernel.cse.generate(
                kernel.compute,
                f"{left} + {right}",
                dtype=left.dtype,
                shape=get_broadcasted_shape(left.shape, right.shape),
            )

        with V.set_ops_handler(SimpleNamespace(add=add)):
            result = kernel.scan((dtype,), combine, (value,))[0]
        return kernel, result

    def test_scan_broadcasts_shapes_and_upcasts_values(self):
        for axes in (("r:0", "s:0"), ("s:0", "r:0")):
            for dtype in (torch.float16, torch.float32, torch.int64):
                with self.subTest(axes=axes, dtype=dtype):
                    kernel, result = self.run_scan(axes, whole=True, dtype=dtype, broadcast=True)
                    self.assertEqual(tuple(result.shape), tuple(kernel.dense_size_list()))
                    self.assertEqual(result.dtype, torch.float32 if dtype == torch.float16 else dtype)
                    dim = axes.index("r:0")
                    self.assertIn(f"), {dim}, _triton_helper_fn_add", kernel.compute.getvalue())
                    self.assertIn("arg0_0 + arg1_0", kernel.helper_functions[0])

    def test_loop_carried_scan_uses_the_actual_reduction_dimension(self):
        for axes in (("r:0", "s:0"), ("s:0", "r:0"), ("s:0", "r:0", "s:1")):
            with self.subTest(axes=axes):
                kernel, result = self.run_scan(axes, whole=False)
                dim = axes.index("r:0")
                dense_shape = kernel.dense_size_list()
                self.assertEqual(tuple(result.shape), tuple(dense_shape))
                reduced_shape = dense_shape.copy()
                reduced_shape[dim] = "1"
                select_line = next(
                    line for line in kernel.compute.getvalue().splitlines()
                    if "triton_helpers.select_one" in line
                )
                partial = kernel.cse.varname_map[select_line.split(" = ", 1)[0]]
                self.assertEqual(tuple(partial.shape), tuple(1 if i == dim else s for i, s in enumerate(dense_shape)))
                self.assertIn(f"dim={dim}, keep_dims=True", select_line)
                self.assertIn(f"tl.full([{', '.join(reduced_shape)}]", kernel.body.getvalue())
                axis = kernel._planned_entry_symbols[-1].name
                self.assertIn(f"loop_{axis} * {axis.upper()}BLOCK_SUB", select_line)
                self.assertIn(f"tl.minimum({axis.upper()}BLOCK_SUB, {axis}_numel", select_line)

    def test_scan_results_keep_required_npu_axis_masks(self):
        for whole, length, masked in ((False, 197, True), (False, 256, False), (True, 197, False)):
            with self.subTest(whole=whole, length=length):
                kernel, result = self.run_scan(("s:0", "r:0"), whole=whole, length=length)
                spatial, reduction = kernel.range_trees
                expected = {spatial.mask_name()}
                if masked:
                    expected.add(reduction.mask_name())
                self.assertEqual(set(result.mask_vars), expected)


@unittest.skipUnless(torch.npu.is_available(), "NPU is not available")
class TestCumsumNPU(TestCase):
    def check_compiled(self, fn, args, expected):
        try:
            actual, codes = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), *args
            )
            torch.npu.synchronize()
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
            code = "\n".join(
                line for source in codes for line in source.splitlines()
                if not line.lstrip().startswith("#")
            )
            self.assertIn("tl.associative_scan", code)
            self.assertNotIn("torch.ops.aten.cumsum.", code)
        finally:
            torch._dynamo.reset()

    def test_non_power_of_two_scan_on_both_axes(self):
        for dim, shape in ((0, (197, 31)), (1, (31, 197))):
            with self.subTest(dim=dim):
                value = torch.randn(shape, device="npu")
                self.check_compiled(
                    lambda x: torch.cumsum(x, dim),
                    (value,),
                    torch.cumsum(value.cpu(), dim),
                )

    def test_integer_default_and_explicit_dtype(self):
        value = torch.randint(0, 4, (31, 197), dtype=torch.int32, device="npu")
        for dtype in (None, torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                self.check_compiled(
                    lambda x: torch.cumsum(x, 1, dtype=dtype),
                    (value,),
                    torch.cumsum(value.cpu(), 1, dtype=dtype),
                )

    def test_out_variant(self):
        value = torch.randn((31, 197), device="npu")
        output = torch.empty_like(value)
        self.check_compiled(
            lambda x, out: torch.cumsum(x, 1, out=out),
            (value, output),
            torch.cumsum(value.cpu(), 1),
        )


if __name__ == "__main__":
    run_tests()
