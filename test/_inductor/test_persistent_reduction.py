import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.utils._sympy.value_ranges import ValueRanges

import torch_npu  # noqa: F401
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.npu_kernel_features import NumelList
from torch_npu._inductor.codegen.triton import NPUIndexTritonKernel
from torch_npu._inductor.codegen.triton_utils import NPUKernelType


class TestStaticPersistentReduction(unittest.TestCase):
    def setUp(self):
        self.env = ShapeEnv()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(self.env))))
        stack.enter_context(config.patch({
            "triton.persistent_reductions": True, "triton.multi_kernel": 0,
        }))
        stack.enter_context(patch.object(npu_config, "is_ascend950", True))

    def symbol(self, lower, upper):
        symbol = self.env.create_unbacked_symint().node.expr
        self.env.var_to_range[symbol] = ValueRanges(lower, upper)
        return symbol

    def kernel(self, reduction):
        k = object.__new__(NPUIndexTritonKernel)
        k.inside_reduction = True
        k.cooperative_reduction = False
        k.features = SimpleNamespace(
            reduction_numel=reduction, numel=self.symbol(64, 4096),
            get_reduction_hint=lambda: ReductionHint.DEFAULT,
        )
        k.npu_kernel_type = NPUKernelType.SIMT_TEMPLATE
        return k

    def test_bounded_symbolic_reduction_uses_loop(self):
        symbol = self.symbol(192, 229)
        for extent in (symbol, NumelList((symbol,)), NumelList((symbol, 2)), NumelList((symbol, 0))):
            with self.subTest(extent=extent):
                self.assertFalse(self.kernel(extent).should_use_persistent_reduction())

    def test_symbolic_reduction_extent_must_already_be_an_integer(self):
        symbol = self.symbol(192, 229)
        self.env.replacements[symbol] = sympy.Integer(192)
        for extent in (symbol, NumelList((symbol, 2))):
            with self.subTest(extent=extent):
                self.assertFalse(self.kernel(extent).should_use_persistent_reduction())

    def test_static_reduction_keeps_persistent_with_symbolic_outer_axis(self):
        self.assertTrue(self.kernel(sympy.Integer(1536)).should_use_persistent_reduction())
        axes = NumelList((sympy.Integer(3), sympy.Integer(512)))
        self.assertTrue(self.kernel(axes).should_use_persistent_reduction())

    def test_static_reduction_still_respects_existing_size_limit(self):
        self.assertFalse(self.kernel(sympy.Integer(4097)).should_use_persistent_reduction())

    def test_unified_kernel_emits_exact_static_axes(self):
        for mode in (NPUKernelType.SIMT_ONLY, NPUKernelType.SIMD_SIMT_MIX):
            with self.subTest(mode=mode):
                kernel = self.kernel(sympy.Integer(1536))
                kernel.npu_kernel_type = mode
                kernel.persistent_reduction = True
                kernel.optimize_mask = True
                r = sympy.Symbol("r0", integer=True)
                node = SimpleNamespace(
                    name="r0", length=sympy.Integer(1536), is_reduction=True,
                    is_no_loop_axis=False, is_vectorized_split=False,
                )
                kernel.range_tree_nodes = {r: node}
                kernel.reduction_axis_list = lambda: [r]
                kernel.sorted_axis = [SimpleNamespace(
                    name="x0", length=sympy.Integer(3), is_no_loop_axis=True,
                ), node]
                code = IndentedBuffer()
                kernel.codegen_static_numels(code)
                self.assertIn("R0BLOCK_SUB: tl.constexpr = 1536", code.getvalue())
                self.assertIn("X0BLOCK_SUB: tl.constexpr = 3", code.getvalue())
                self.assertTrue(kernel._has_constant_axis_mask(node))


class TestPersistentSoftmaxPadding(unittest.TestCase):
    @unittest.skipUnless(torch.npu.is_available(), "requires NPU")
    def test_dynamic_masked_softmax_tail(self):
        self._check_dynamic_masked_softmax(31, [(229, seed) for seed in (0, 1, 2)], repeats=4)

    @unittest.skipUnless(torch.npu.is_available(), "requires NPU")
    def test_dynamic_masked_softmax_reuses_graph(self):
        self._check_dynamic_masked_softmax(192, [(width, width) for width in (192, 193, 229, 192)])

    def _check_dynamic_masked_softmax(self, min_width, cases, repeats=0):
        if not npu_config.is_ascend950:
            self.skipTest("requires Ascend 950 template kernels")

        def attention(query, key, mask, value):
            batch, width = mask.shape
            scores = torch.bmm(query, key).reshape(batch, 4, 3, width)
            full = torch.full((batch, 3), 1, device=query.device, dtype=query.dtype)
            weights = torch.bmm(full.unsqueeze(2), mask.unsqueeze(1)).unsqueeze(1)
            logits = (scores * 0.125 + (1 - weights) * -10000).float()
            exp = (logits - logits.amax(dim=-1, keepdim=True)).exp()
            probabilities = (exp / exp.sum(dim=-1, keepdim=True) * weights).half()
            return torch.bmm(probabilities.reshape(4 * batch, 3, width), value)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        # Compile each declared range independently of prior tests' graph cache entries.
        with config.patch(
            force_disable_caches=True, max_autotune=True, compile_threads=1, cpp_wrapper=False,
        ):
            counter = CompileCounterWithBackend("inductor")
            compiled = torch.compile(attention, backend=counter, fullgraph=True)
            for step, (width, seed) in enumerate(cases):
                generator = torch.Generator().manual_seed(seed)
                query = torch.randn(1024, 3, 64, generator=generator).half().npu()
                key = torch.randn(1024, 64, width, generator=generator).half().npu()
                lengths = torch.randint(31, width + 1, (256,), generator=generator)
                mask = (torch.arange(width)[None, :] < lengths[:, None]).half().npu()
                value = torch.randn(1024, width, 64, generator=generator).half().npu()
                for tensor, axes in (
                    (query, (0,)), (key, (0, 2)), (mask, (0, 1)), (value, (0, 1))
                ):
                    for axis in axes:
                        if tensor is mask and axis == 1:
                            torch._dynamo.mark_dynamic(tensor, axis, min=min_width, max=229)
                        else:
                            torch._dynamo.mark_dynamic(tensor, axis)
                args = query, key, mask, value
                expected = attention(*args)
                if step == 0:
                    actual, sources = run_and_get_code(compiled, *args)
                    source = "\n".join(sources)
                    self.assertNotIn("@triton_heuristics.persistent_reduction(", source)
                    self.assertIn("@triton_heuristics.reduction(", source)
                    self.assertRegex(source, r"for loop_r\d+ in range\(loops_r\d+\)")
                    self.assertRegex(source, r"tl\.load\([^\n]*r\d+_mask")
                    self.assertRegex(source, r"tl\.store\([^\n]*r\d+_mask")
                    self.assertRegex(source, r"tl\.where\([^\n]*r\d+_mask")
                else:
                    actual = compiled(*args)
                torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0)
                if repeats:
                    first = actual.clone()
                    for _ in range(repeats):
                        actual = compiled(*args)
                        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0)
                        torch.testing.assert_close(actual, first, atol=0, rtol=0)
            self.assertEqual(counter.frame_count, 1)


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestPersistentSumPadding(unittest.TestCase):
    def _check_embedding_variance(self, width):
        if not npu_config.is_ascend950:
            self.skipTest("requires the Ascend 950 unified SIMT path")

        def normalize(indices, table, weight, bias):
            indices = torch.ops.aten.reshape.default(indices, [-1])
            x = torch.ops.aten.embedding.default(table, indices).unsqueeze(1)
            variance = torch.ops.aten.var.correction(x, [-1], correction=0, keepdim=True)
            scale = torch.rsqrt(variance + 1e-5) * weight
            scaled_x = x * scale
            mean = torch.ops.aten.mean.dim(x, [-1], True)
            return scaled_x + (bias - mean * scale)

        generator = torch.Generator().manual_seed(0)
        indices = torch.randint(8193, (60, 64), generator=generator)
        # A nonzero mean makes squared deviations in padded lanes nonzero.
        table = torch.empty(8193, width).normal_(1.0, 0.2, generator=generator)
        args = indices, table, torch.ones(1, 1, width), torch.zeros(1, 1, width)
        with torch.no_grad(), config.patch(
            force_disable_caches=True, max_autotune=True,
            compile_threads=1, cpp_wrapper=False,
        ):
            expected = normalize(*args)
            inputs = tuple(tensor.npu() for tensor in args)
            compiled = torch.compile(normalize, fullgraph=True, dynamic=False)
            actual, sources = run_and_get_code(compiled, *inputs)
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)

        source = "\n".join(sources)
        self.assertIn("@triton_heuristics.persistent_reduction(", source)
        self.assertIn("'npu_kernel_type': 'simd_simt_mix'", source)
        self.assertRegex(source, rf"R\d+BLOCK_SUB: tl.constexpr = {width}\b")

    def test_embedding_variance_non_power_of_two_reduction(self):
        self._check_embedding_variance(1536)

    def test_embedding_variance_full_reduction_block(self):
        self._check_embedding_variance(1024)

    def test_embedding_sum_non_power_of_two_reduction(self):
        if not npu_config.is_ascend950:
            self.skipTest("requires the Ascend 950 SIMT path")

        def embedding_sum(table, indices):
            return torch.ops.aten.embedding.default(table, indices).sum(dim=-1)

        generator = torch.Generator().manual_seed(0)
        table = torch.randn(43, 229, generator=generator)
        indices = torch.randint(43, (13, 3), generator=generator)
        with torch.no_grad(), config.patch(
            force_disable_caches=True, max_autotune=True,
            compile_threads=1, cpp_wrapper=False,
        ):
            compiled = torch.compile(embedding_sum, fullgraph=True, dynamic=False)
            actual, sources = run_and_get_code(compiled, table.npu(), indices.npu())
        torch.testing.assert_close(actual.cpu(), embedding_sum(table, indices), atol=1e-4, rtol=1e-4)
        source = "\n".join(sources)
        self.assertIn("@triton_heuristics.persistent_reduction(", source)
        self.assertIn("'npu_kernel_type': 'simt_only'", source)
        self.assertRegex(source, r"R\d+BLOCK_SUB: tl.constexpr = 229\b")

    def test_indexed_count_nonzero_non_power_of_two_reduction(self):
        if not npu_config.is_ascend950:
            self.skipTest("requires the Ascend 950 unified SIMT path")

        rows, width = 4952, 544
        row_stride = width + 1

        def select_and_count_nonzero(groups, prefix, group_sizes, values):
            columns = torch.ops.aten.slice.Tensor(values, 2, 1, row_stride).select(1, 0)
            base_index = torch.ops.prims.iota.default(
                rows, start=0, step=1, dtype=torch.int32,
                device=values.device, requires_grad=False,
            )
            offsets = prefix - (group_sizes - group_sizes)
            selected = columns[base_index + offsets[groups]]
            return selected, selected.ne(0).sum(dim=-1)

        group_sizes = torch.tensor([1651, 1651, 1650], dtype=torch.int64)
        groups = torch.ops.aten.repeat_interleave.Tensor(group_sizes, output_size=rows)
        prefix = torch.zeros_like(group_sizes)
        values = torch.empty_strided(
            (rows, 1, row_stride), (row_stride, row_stride, 1), dtype=torch.float16,
        )
        samples = ((torch.arange(values.numel()) % 17) - 8).to(torch.float16).div(8)
        values.copy_(samples.reshape(values.shape))
        inputs = tuple(tensor.npu() for tensor in (groups, prefix, group_sizes, values))

        with torch.no_grad(), config.patch(
            force_disable_caches=True, max_autotune=True, coordinate_descent_tuning=True,
            compile_threads=1, cpp_wrapper=False,
        ):
            expected = select_and_count_nonzero(*inputs)
            compiled = torch.compile(select_and_count_nonzero, fullgraph=True, dynamic=False)
            actual, sources = run_and_get_code(compiled, *inputs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)

        source = "\n".join(sources)
        self.assertIn("@triton_heuristics.persistent_reduction(", source)
        self.assertRegex(source, rf"R\d+BLOCK_SUB: tl.constexpr = {width}\b")


if __name__ == "__main__":
    unittest.main()
