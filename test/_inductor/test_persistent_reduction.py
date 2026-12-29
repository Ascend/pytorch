import contextlib
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import DisableReduction, EnableReduction, SIMDKernelFeatures
from torch._inductor.dependencies import MemoryDep
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.utils._sympy.value_ranges import ValueRanges

import torch_npu  # noqa: F401
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.codegen_contracts import CoordinatePlan
from torch_npu._inductor.codegen.split_tiling import SplitTiling, _AxisSelection
from torch_npu._inductor.codegen.triton import NPUIterationRangesRoot, NPULinearTritonKernel


def make_reduction_kernel(spatial_extent, reduction_axes, *, nodes=(), hint=ReductionHint.DEFAULT):
    kernel = object.__new__(NPULinearTritonKernel)
    kernel.inside_reduction = True
    kernel.features = SIMDKernelFeatures(nodes, spatial_extent, sympy.prod(reduction_axes))
    kernel.features.get_reduction_hint = lambda: hint
    kernel._planned_roots = (
        SimpleNamespace(role="spatial", extent=spatial_extent),
        *(SimpleNamespace(role="reduction", extent=axis) for axis in reduction_axes),
    )
    return kernel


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

    def kernel(self, *reduction_axes):
        return make_reduction_kernel(self.symbol(64, 4096), reduction_axes)

    def test_bounded_symbolic_reduction_uses_loop(self):
        symbol = self.symbol(192, 229)
        for axes in ((symbol,), (symbol, sympy.Integer(2)), (symbol, sympy.S.Zero)):
            with self.subTest(axes=axes):
                self.assertFalse(self.kernel(*axes).should_use_persistent_reduction())

    def test_symbolic_reduction_extent_must_already_be_an_integer(self):
        symbol = self.symbol(192, 229)
        self.env.replacements[symbol] = sympy.Integer(192)
        for axes in ((symbol,), (symbol, sympy.Integer(2))):
            with self.subTest(axes=axes):
                self.assertFalse(self.kernel(*axes).should_use_persistent_reduction())

    def test_static_reduction_keeps_persistent_with_symbolic_outer_axis(self):
        self.assertTrue(self.kernel(sympy.Integer(1536)).should_use_persistent_reduction())
        self.assertTrue(
            self.kernel(sympy.Integer(3), sympy.Integer(512)).should_use_persistent_reduction()
        )

    def test_static_reduction_still_respects_existing_size_limit(self):
        self.assertFalse(self.kernel(sympy.Integer(4097)).should_use_persistent_reduction())

    def test_whole_axes_emit_exact_static_blocks(self):
        spatial = sympy.Integer(3)
        reduction = sympy.Integer(1536)
        coordinate = CoordinatePlan("identity", ((spatial,), (reduction,)), ())
        roots = SplitTiling.build_roots(coordinate, V.graph.sizevars)
        axes = tuple(root.axis_id for root in roots)
        kernel = make_reduction_kernel(spatial, (reduction,))
        kernel.execution_plan = SplitTiling.build_execution(
            roots, _AxisSelection(axes, (), axes, axes)
        )
        kernel.range_trees = []
        kernel.range_tree_nodes = {}
        kernel.iter_vars_count = itertools.count()
        kernel.optimize_mask = True
        kernel.fixed_config = None
        with V.set_kernel_handler(kernel):
            for index, root in enumerate(kernel.execution_plan.roots):
                tree = NPUIterationRangesRoot(
                    f"{root.prefix}index", root.extent, root.prefix, index, kernel,
                    is_loop=False, tensor_dim=root.tensor_dim, grid_dim=None, has_zdim=False,
                )
                tree.plan = root
                kernel.range_trees.append(tree)
            kernel._planned_entry_symbols = tuple(
                tree.full_range().symbol() for tree in kernel.range_trees
            )

        code = IndentedBuffer()
        kernel.codegen_static_numels(code)
        x, r = kernel._planned_entry_symbols
        self.assertIn(f"{x.name.upper()}BLOCK_SUB: tl.constexpr = 3", code.getvalue())
        self.assertIn(f"{r.name.upper()}BLOCK_SUB: tl.constexpr = 1536", code.getvalue())
        for tree in kernel.range_trees:
            self.assertTrue(kernel._has_constant_mask(tree))


class TestPersistentReductionThreshold(unittest.TestCase):
    @staticmethod
    def dep(name, index=0):
        return MemoryDep(name, sympy.Integer(index), (), ())

    @staticmethod
    def node(reads, writes=()):
        return SimpleNamespace(read_writes=SimpleNamespace(reads=reads, writes=writes))

    @staticmethod
    def graph(dtypes, unspec=()):
        return SimpleNamespace(
            sizevars=SizeVarAllocator(),
            get_dtype=dtypes.__getitem__,
            is_unspec_arg=lambda name: name in unspec,
        )

    def kernel(self, reduction_numel, nodes):
        return make_reduction_kernel(
            sympy.Integer(32), (sympy.sympify(reduction_numel),),
            nodes=nodes, hint=ReductionHint.INNER,
        )

    def test_watermark_boundary_and_mixed_dtypes(self):
        names = [f"input{i}" for i in range(65)]
        dtypes = {name: torch.float16 for name in names}
        graph = self.graph(dtypes)
        with (
            V.set_graph_handler(graph),
            patch.object(npu_config, "is_ascend950", True),
            config.patch({"triton.persistent_reductions": True, "triton.multi_kernel": False}),
        ):
            exact = self.node([self.dep(name) for name in names[:64]])
            over = self.node([self.dep(name) for name in names])
            self.assertTrue(
                self.kernel(2048, [exact]).should_use_persistent_reduction()
            )
            self.assertFalse(self.kernel(2048, [over]).should_use_persistent_reduction())

            dtypes[names[0]] = torch.float32
            self.assertFalse(self.kernel(2048, [exact]).should_use_persistent_reduction())

    def test_estimate_ignores_duplicate_internal_scalar_and_epilogue_reads(self):
        source = self.dep("input")
        produced = self.dep("intermediate")
        nodes = [
            self.node([source, source, self.dep("input", 1), self.dep("scalar")], [produced]),
            self.node([source, produced]),
            DisableReduction,
            self.node([self.dep("epilogue")]),
            EnableReduction,
        ]
        graph = self.graph({"input": torch.float32, "scalar": torch.int64}, unspec={"scalar"})
        with V.set_graph_handler(graph):
            self.assertEqual(
                NPULinearTritonKernel._estimate_reduction_input_bytes(nodes, 2048),
                2048 * 2 * 4,
            )

    def test_high_load_threshold_is_950_specific(self):
        names = [f"input{i}" for i in range(81)]
        node = self.node([self.dep(name) for name in names])
        graph = self.graph({name: torch.float32 for name in names})
        with V.set_graph_handler(graph), config.patch(
            {"triton.persistent_reductions": True, "triton.multi_kernel": False}
        ):
            with patch.object(npu_config, "is_ascend950", True):
                self.assertTrue(self.kernel(1024, [node]).should_use_persistent_reduction())
                self.assertFalse(self.kernel(2048, [node]).should_use_persistent_reduction())
            with patch.object(npu_config, "is_ascend950", False):
                self.assertFalse(self.kernel(2048, [node]).should_use_persistent_reduction())

    def test_bounded_symbolic_reduction_uses_loop(self):
        names = [f"input{i}" for i in range(81)]
        node = self.node([self.dep(name) for name in names])
        graph = self.graph({name: torch.float32 for name in names})
        unknown = sympy.Symbol("s0", positive=True, integer=True)
        with (
            V.set_graph_handler(graph),
            patch.object(npu_config, "is_ascend950", True),
            config.patch({"triton.persistent_reductions": True, "triton.multi_kernel": False}),
        ):
            kernel = self.kernel(sympy.Min(unknown, 4096), [node])
            with patch.object(
                graph.sizevars,
                "statically_known_leq",
                side_effect=lambda _, limit: limit >= 4096,
            ):
                self.assertFalse(kernel.should_use_persistent_reduction())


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
                    # Linear and no-linear codegen spell the runtime R loop differently.
                    self.assertRegex(
                        source,
                        r"for loop_(r[\d_]+) in range\(loops_\1\)"
                        r"|for r(\d+)_offset in tl\.range\(0, r\2_numel, R\2_BLOCK\)",
                    )
                    self.assertRegex(source, r"tl\.load\([^\n]*r[\d_]+_mask")
                    self.assertRegex(source, r"tl\.store\([^\n]*r[\d_]+_mask")
                    self.assertRegex(source, r"tl\.where\([^\n]*r[\d_]+_mask")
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
        self.assertRegex(source, rf"R[\d_]+BLOCK_SUB: tl.constexpr = {width}\b")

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
        self.assertIn("'npu_kernel_type': 'simd_simt_mix'", source)
        self.assertRegex(source, r"R[\d_]+BLOCK_SUB: tl.constexpr = 229\b")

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
        self.assertRegex(source, rf"R[\d_]+BLOCK_SUB: tl.constexpr = {width}\b")


if __name__ == "__main__":
    unittest.main()
