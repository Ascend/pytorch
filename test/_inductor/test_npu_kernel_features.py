import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch._inductor import config, ir
from torch._inductor.codegen.simd import DisableReduction, EnableReduction, SIMDKernel, SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.triton import TritonKernel
from torch._inductor.loop_body import LoopBody
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V, ops
from torch.utils._ordered_set import OrderedSet

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.kernel_analysis import CannotPlanReduction
from torch_npu._inductor.codegen.scheduling import (
    NPUNoLinearTritonScheduling,
    NPUTritonScheduling,
    _canonical_group_size,
)
from torch_npu._inductor.codegen.triton import NPULinearTritonKernel
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.catlass.catlass_kernel import CATLASSTemplateBuffer
from torch_npu._inductor.kernel.flex_attention_dispatch import FlexAttentionDispatchTemplateBuffer
from test_nolinear_fallback_fusion import _Node


class TestScalarKernelFeatures(unittest.TestCase):
    def setUp(self):
        self.graph = SimpleNamespace(
            sizevars=SizeVarAllocator(), removed_buffers=OrderedSet(),
            get_dtype=lambda name: torch.float32,
            wrapper_code=None,
        )
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_graph_handler(self.graph))
        self.addCleanup(SIMDScheduling.candidate_tilings.cache_clear)
        self.scheduler = SimpleNamespace()
        self.linear = NPUTritonScheduling(self.scheduler)
        self.community = NPUNoLinearTritonScheduling(self.scheduler)

    def node(self, name, space, reduction=(), reads=()):
        node = _Node(self.scheduler, name, (space, reduction), reads, bool(reduction))
        node.group = (torch.device("cpu"), self.linear.group_fn(node._sizes))
        return node

    def make_schedule(self):
        producer = self.node("producer", [10, 15], reads=["input"])
        main = self.node("main", [10], [15], reads=["producer"])
        post = self.node("post", [10], reads=["main"])
        main.ancestors.add("producer")
        post.ancestors.update(["producer", "main"])
        main.node = ir.ComputedBuffer(
            name="main",
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, [10]),
            data=ir.Reduction(
                device=torch.device("cpu"), dtype=torch.float32,
                inner_fn=lambda index, rindex: ops.constant(1, torch.float32),
                ranges=[10], reduction_ranges=[15], reduction_type="sum",
                src_dtype=torch.float32, reduction_hint=ReductionHint.INNER,
            ),
        )
        return [producer, main, post]

    def test_scalar_products_empty_groups_and_symbolic_simplification(self):
        s = sympy.Symbol("s", positive=True, integer=True)
        cases = (
            (([10, 15], []), (150, 1)),
            (([10], [15]), (10, 15)),
            (([], []), (1, 1)),
            (([0, s], []), (0, 1)),
            (([10], [0]), (10, 0)),
            (((s + 1, s - 1), ()), (s**2 - 1, 1)),
        )
        for sizes, expected in cases:
            with self.subTest(sizes=sizes):
                actual = self.linear.group_fn(sizes)
                self.assertEqual(actual, self.community.group_fn(sizes))
                self.assertEqual(actual, tuple(self.graph.sizevars.simplify(v) for v in expected))
                self.assertTrue(all(isinstance(v, sympy.Expr) for v in actual))

    def test_welford_row_eligibility_matches_legacy_selection(self):
        from torch_npu._inductor.codegen.codegen_contracts import RootPlan

        def node(kind, index):
            result = self.node(f"reduction{index}", [13], [15])
            result.node = ir.ComputedBuffer(
                name=result.get_name(),
                layout=ir.FixedLayout(torch.device("cpu"), torch.float32, [13]),
                data=ir.Reduction(
                    device=torch.device("cpu"), dtype=torch.float32,
                    inner_fn=lambda i, r: ops.constant(1, torch.float32),
                    ranges=[13], reduction_ranges=[15], reduction_type=kind,
                    src_dtype=torch.float32, reduction_hint=ReductionHint.INNER,
                ),
            )
            return result

        dynamic = sympy.Symbol("r", integer=True, positive=True)
        cases = (
            (("welford_reduce",), True, True, sympy.Integer(15), True),
            (("welford_reduce",), False, True, sympy.Integer(15), False),
            (("welford_reduce",), True, False, sympy.Integer(15), False),
            (("welford_reduce",), True, True, dynamic, False),
            (("welford_combine",), True, True, sympy.Integer(15), False),
            (("sum", "welford_reduce"), True, True, sympy.Integer(15), False),
            (("welford_reduce", "sum"), True, True, sympy.Integer(15), True),
            ((), True, True, sympy.Integer(15), False),
        )
        for kinds, enabled, persistent, extent, expected in cases:
            schedule = [self.node("producer", [13, 15])]
            schedule.extend(node(kind, i) for i, kind in enumerate(kinds))
            kernel = SimpleNamespace(
                persistent_reduction=persistent,
                _planned_roots=(RootPlan(
                    "r:0", "reduction", extent, "r0_", sympy.Symbol("r0"),
                ),),
                features=SIMDKernelFeatures(schedule, sympy.Integer(13), extent),
            )
            for ascend950 in (False, True):
                with (
                    self.subTest(kinds=kinds, enabled=enabled, persistent=persistent,
                                 extent=extent, ascend950=ascend950),
                    mock.patch.object(npu_config, "enable_welford", enabled),
                    mock.patch.object(npu_config, "is_ascend950", ascend950),
                ):
                    self.assertEqual(
                        NPULinearTritonKernel._should_vectorize_welford_rows(kernel),
                        expected,
                    )

    def test_schedule_keeps_producer_reduction_and_post_domains(self):
        for backend in (self.linear, self.community):
            with self.subTest(backend=type(backend).__name__):
                nodes = self.make_schedule()
                groups = [n.group for n in nodes]
                with mock.patch.object(npu_config, "enable_welford", False):
                    schedule = backend.generate_node_schedule(nodes, 10, 15)
                self.assertEqual(schedule, [*nodes[:2], DisableReduction, nodes[2], EnableReduction])
                self.assertEqual([n.group for n in nodes], groups)
                features = SIMDKernelFeatures(schedule, 10, 15)
                self.assertEqual((features.numel, features.reduction_numel), (10, 15))
                self.assertEqual(list(features.scheduler_nodes()), nodes)
                self.assertEqual(list(EnableReduction.filter(schedule)), nodes[:2])

    def test_welford_symbolic_domains_and_consecutive_reduction_markers(self):
        nodes = self.make_schedule()
        first = nodes[1]
        second = self.node("second", [10], [15], reads=["main"])
        second.node = first.node
        second.ancestors.add("main")
        first.node._torch_npu_welford_output_group = object()
        a = sympy.Symbol("a", positive=True, integer=True)
        first.group = (first.group[0], (10 * a + 10, sympy.Integer(15)))
        second.group = (second.group[0], (10 * (a + 1), sympy.Integer(15)))
        groups = [n.group for n in (first, second)]
        with mock.patch.object(npu_config, "enable_welford", True):
            schedule = self.linear.generate_node_schedule([first, second], 10 * (a + 1), 15)
        self.assertEqual(schedule, [first, DisableReduction, EnableReduction, second])
        self.assertEqual([n.group for n in (first, second)], groups)
        self.assertEqual(_canonical_group_size(10 * (a + 1)), 10 * a + 10)

    def test_codegen_hands_original_schedule_to_community_features(self):
        nodes = self.make_schedule()
        fused = SimpleNamespace(get_nodes=lambda: nodes)
        with (
            mock.patch.object(npu_config, "enable_welford", False),
            mock.patch.object(self.linear, "codegen_node_schedule") as emit,
        ):
            self.linear.codegen_node(fused)
        features, original_nodes, _ = emit.call_args.args
        self.assertIs(type(features), SIMDKernelFeatures)
        self.assertIs(original_nodes, nodes)
        self.assertEqual(features.node_schedule, [*nodes[:2], DisableReduction, nodes[2], EnableReduction])
        self.assertEqual([node.group[1] for node in nodes], [(150, 1), (10, 15), (10, 1)])

    def test_same_total_extent_does_not_override_range_compatibility(self):
        producer, main, _ = self.make_schedule()
        with (
            config.patch({"triton.tiling_prevents_reduction_fusion": False}),
            mock.patch.object(SIMDKernel, "is_compatible", return_value=False) as check,
        ):
            self.assertFalse(self.linear.can_fuse(producer, main))
        check.assert_called_once_with((10, 15), producer.get_ranges())

    def test_fusion_tiling_gate_consumes_scalars(self):
        producer, main, _ = self.make_schedule()
        with (
            config.patch({"triton.tiling_prevents_reduction_fusion": True}),
            mock.patch.object(SIMDKernel, "is_compatible", return_value=True),
            mock.patch.object(self.linear, "select_tiling", return_value={"x": 150, "r0_": 1}),
        ):
            self.assertTrue(self.linear.can_fuse(producer, main))
        with (
            config.patch({"triton.tiling_prevents_reduction_fusion": True}),
            mock.patch.object(SIMDKernel, "is_compatible", return_value=True),
            mock.patch.object(self.linear, "select_tiling", return_value={"y": 5, "x": 30, "r0_": 1}),
        ):
            self.assertFalse(self.linear.can_fuse(producer, main))

    def test_community_tiling_keeps_compatible_producers_fusible(self):
        # A contiguous high-rank body should use a flattened scheduling tiling;
        # the linear kernel chooses its Roots independently during emission.
        for shape, transposed in (
            ((16, 2048, 2048), False),
            ((2, 3, 5, 7, 11, 13), False),
            ((512, 150), True),
        ):
            with self.subTest(shape=shape, transposed=transposed):
                shape = tuple(map(sympy.Integer, shape))
                total = sympy.prod(shape)
                reduction = shape[-1]
                producer = self.node("producer", shape, reads=["input"])
                main = self.node("main", [total / reduction], [reduction], ["producer"])
                variables = sympy.symbols(f"i:{len(shape)}", integer=True, nonnegative=True)

                def fn(index, rindex):
                    offset = sum(v * sympy.prod(shape[n + 1:]) for n, v in enumerate(index))
                    read_offset = index[0] + shape[0] * index[1] if transposed else offset
                    return ops.store("producer", offset, ops.load("input", read_offset))

                producer._body = LoopBody(fn, (variables, []), dict(zip(variables, shape)), variables, [])
                with config.patch({"triton.tiling_prevents_reduction_fusion": True}):
                    expected = (
                        {"y": shape[0], "x": shape[1], "r0_": 1}
                        if transposed else {"x": total, "r0_": 1}
                    )
                    self.assertEqual(self.linear.select_tiling([producer], total), expected)
                    self.assertTrue(self.linear.can_fuse(producer, main))

    def test_cooperative_configuration_does_not_change_npu_features(self):
        with config.patch({
            "triton.cooperative_reductions": True,
            "triton.force_cooperative_reductions": True,
        }):
            for backend in (self.linear, self.community):
                features = backend.get_backend_features(torch.device("npu"))
                self.assertNotIn(BackendFeature.REDUCE_TO_SINGLE_ELEMENT, features)
                self.assertIn(BackendFeature.SCAN, features)

    def split_scan_node(self):
        def fn(index):
            return ops.constant(1, torch.float32)

        node = self.node("scan", [2], [16], reads=["input"])
        scan = ir.SplitScan(
            device=torch.device("cpu"), dtype=torch.float32, inner_fn=fn,
            ranges=[2], scan_ranges=[16], size=[2, 16],
            combine_fn=lambda left, right: (left[0] + right[0],),
            reindex=lambda index, scan_index: [*index, *scan_index],
            reduction_hint=ReductionHint.INNER, output_index=0,
            dtypes=(torch.float32,), inner_fns=(fn,),
        )
        node.node = ir.ComputedBuffer(
            name="scan", layout=ir.FixedLayout(torch.device("cpu"), torch.float32, [2, 16]),
            data=scan,
        )
        node.is_split_scan = SchedulerNode.is_split_scan.__get__(node)
        return node

    def test_community_factory_applies_required_feature_rules(self):
        class ParentReached(Exception):
            pass

        unknown = sympy.Symbol("r", integer=True, positive=True)
        for rnumel, sort, expected in (
            (sympy.Integer(32), True, True),
            (sympy.Integer(8192), True, True),
            (unknown, False, False),
            (sympy.Integer(32), False, None),
        ):
            features = SIMDKernelFeatures([], 8, rnumel)
            with self.subTest(sort=sort, rnumel=rnumel):
                with (
                    config.patch({"triton.persistent_reductions": False}),
                    mock.patch.object(features, "contains_op", side_effect=lambda op: sort and op == "sort"),
                    mock.patch.object(TritonKernel, "__init__", side_effect=ParentReached) as parent,
                ):
                    with self.assertRaises(ParentReached):
                        self.community.create_kernel_choices(
                            features, [{"x": 8, "r0_": rnumel}], {"features": features}
                        )
                if expected is None:
                    self.assertNotIn("override_persistent_reduction", parent.call_args.kwargs)
                else:
                    self.assertIs(parent.call_args.kwargs["override_persistent_reduction"], expected)

    def test_linear_kernel_requires_a_bound_execution_plan(self):
        features = SIMDKernelFeatures([], 8, sympy.Integer(32))
        with mock.patch.object(TritonKernel, "__init__") as parent:
            with self.assertRaisesRegex(CannotPlanReduction, "requires a coordinate plan and logical Roots"):
                self.linear.create_kernel_choices(
                    features, [{"x": 8, "r0_": features.reduction_numel}], {"features": features}
                )
        parent.assert_not_called()

    def test_sort_without_static_rblock_is_not_downgraded_to_nonpersistent(self):
        features = SIMDKernelFeatures([], 8, sympy.Symbol("r", integer=True, positive=True))
        with (
            mock.patch.object(features, "contains_op", side_effect=lambda op: op == "sort"),
            mock.patch.object(TritonKernel, "__init__") as parent,
        ):
            with self.assertRaises(AssertionError):
                self.community.create_kernel_choices(
                    features, [{"x": 8, "r0_": features.reduction_numel}], {"features": features}
                )
            parent.assert_not_called()

    def test_fusion_aliases_keep_template_restrictions_and_scan_rejection(self):
        template = self.node("template", [10])
        template.node = object.__new__(FlexAttentionDispatchTemplateBuffer)
        post = self.node("post", [10], reads=["template"])
        scan = self.split_scan_node()
        main = self.make_schedule()[1]
        for fuse in (self.linear.can_fuse, self.linear.can_fuse_vertical, self.linear.can_fuse_horizontal):
            self.assertFalse(fuse(template, post))
            self.assertFalse(fuse(scan, main))
        # An ordinary Triton template still uses the community acceptance path.
        template.node = object.__new__(ir.TritonTemplateBuffer)
        self.assertTrue(self.linear.can_fuse(template, post))

    def test_flex_attention_epilogue_cannot_read_another_template(self):
        template = self.node("template", [10])
        template.node = object.__new__(ir.TritonTemplateBuffer)
        template.node._npu_flex_attention_template = True
        other = self.node("other", [10])
        other.node = object.__new__(ir.TritonTemplateBuffer)
        self.scheduler.name_to_buf = {"other": SimpleNamespace(defining_op=other)}
        post = self.node("post", [10], reads=["template", "other"])
        self.assertFalse(self.linear.can_fuse(template, post))

    def test_community_fusion_and_kernel_ranges_agree_on_partial_group_split(self):
        producer = self.node("producer", [6, 10], reads=["input"])
        main = self.node("main", [2], [30], reads=["producer"])
        with config.patch({"triton.tiling_prevents_reduction_fusion": False}):
            self.assertTrue(self.linear.can_fuse(producer, main))
        self.assertEqual(
            SIMDKernel._split_iteration_ranges((2, 30), ([6, 10], []))[0],
            [[2], [3, 10]],
        )

    def test_high_rank_index_binding_uses_the_planned_entries(self):
        kernel = object.__new__(NPULinearTritonKernel)
        kernel._planned_entry_symbols = sympy.symbols("s0 s1 s2 r0 r1")
        spatial, reduction = kernel.split_and_set_ranges(((2, 3, 5), (7, 11)))
        self.assertEqual(spatial, list(kernel._planned_entry_symbols[:3]))
        self.assertEqual(reduction, list(kernel._planned_entry_symbols[3:]))


class TestCombinedTemplateRouting(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())))
        self.scheduler = SimpleNamespace(nodes=[])
        self.combined = NPUCombinedScheduling(self.scheduler)
        self.catlass = self.combined._catlass_scheduling
        self.triton = self.combined._triton_scheduling
        self.template = self.node("template")
        self.template.node = object.__new__(CATLASSTemplateBuffer)
        self.post = self.node("post", reads=["template"])
        self.other = self.node("other")

    def node(self, name, reads=()):
        node = _Node(self.scheduler, name, ([10], []), reads)
        node.group = (torch.device("cpu"), self.triton.group_fn(node._sizes))
        return node

    def test_backend_selection_uses_the_catlass_template_predicate(self):
        self.assertIs(self.combined.choose_node_backend(self.template), self.catlass)
        self.assertIs(self.combined.choose_node_backend(self.other), self.triton)

    def test_vertical_catlass_rejection_cannot_be_overridden_by_triton(self):
        for pair in ((self.template, self.other), (self.other, self.template)):
            with self.subTest(template_first=pair[0] is self.template):
                with (
                    mock.patch.object(self.catlass, "can_fuse_vertical", return_value=False) as catlass,
                    mock.patch.object(self.triton, "can_fuse_vertical", return_value=True) as triton,
                ):
                    self.assertFalse(self.combined.can_fuse_vertical(*pair))
                catlass.assert_called_once_with(*pair)
                triton.assert_not_called()

    def test_catlass_acceptance_and_ordinary_triton_decisions_are_preserved(self):
        with (
            mock.patch.object(self.catlass, "can_fuse_vertical", return_value=True),
            mock.patch.object(self.triton, "can_fuse_vertical") as triton,
        ):
            self.assertTrue(self.combined.can_fuse_vertical(self.template, self.other))
        triton.assert_not_called()
        for direction in ("vertical", "horizontal"):
            for accepted in (False, True):
                with self.subTest(direction=direction, accepted=accepted):
                    with (
                        mock.patch.object(self.catlass, "can_fuse_" + direction, return_value=False),
                        mock.patch.object(self.triton, "can_fuse_" + direction, return_value=accepted) as triton,
                    ):
                        self.assertIs(getattr(self.combined, "can_fuse_" + direction)(self.post, self.other), accepted)
                    triton.assert_called_once_with(self.post, self.other)

    def test_horizontal_catlass_rejection_stays_with_catlass(self):
        for pair in ((self.template, self.other), (self.other, self.template)):
            with self.subTest(template_first=pair[0] is self.template):
                with (
                    mock.patch.object(self.catlass, "can_fuse_horizontal", wraps=self.catlass.can_fuse_horizontal) as catlass,
                    mock.patch.object(self.triton, "can_fuse_horizontal", return_value=True) as triton,
                ):
                    self.assertFalse(self.combined.can_fuse_horizontal(*pair))
                catlass.assert_called_once_with(*pair)
                triton.assert_not_called()


class TestScalarSchedulingNPU(unittest.TestCase):
    def test_default_dynamic_compile_consumes_scalar_features(self):
        def fn(x):
            return x.sin().sum(dim=1) + 1

        observed = []
        codegen = NPUTritonScheduling.codegen_node_schedule

        def record(backend, features, nodes, *args, **kwargs):
            self.assertIs(type(features), SIMDKernelFeatures)
            self.assertIsInstance(features.numel, sympy.Expr)
            self.assertIsInstance(features.reduction_numel, sympy.Expr)
            for node in nodes:
                self.assertTrue(all(isinstance(size, sympy.Expr) for size in node.group[1]))
            observed.append(features)
            return codegen(backend, features, nodes, *args, **kwargs)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        with (
            config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}),
            mock.patch.object(NPUTritonScheduling, "codegen_node_schedule", record),
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            for shape in ((10, 15), (12, 15)):
                x = torch.randn(shape, device="npu")
                torch.testing.assert_close(compiled(x), fn(x))
        self.assertTrue(observed)


if __name__ == "__main__":
    unittest.main()
