"""I1: proven coordinates -> real SchedulerNodes -> scoped emission/restoration."""

import collections
import contextlib
import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
import torch_npu  # noqa: F401
from torch._inductor import config, ir, metrics
from torch._inductor.codegen.simd import SIMDKernelFeatures, SIMDScheduling
from torch._inductor.codegen.triton import TritonKernel
from torch._inductor.dependencies import MemoryDep, StarDep, WeakDep
from torch._inductor.loop_body import LoopBodyBlock
from torch._inductor.optimize_indexing import convert_index_expr_to_value_expr
from torch._inductor.scheduler import (
    FusedSchedulerNode,
    GroupedSchedulerNode,
    SchedulerNode,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V, ops
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import CoordinatePlan, ExecutionPlan, RootPlan
from torch_npu._inductor.codegen.kernel_analysis import CannotPlanReduction
from torch_npu._inductor.codegen.loop_body import reindex_loop_body
from torch_npu._inductor.codegen.loop_emitter import LoopEmitter
from torch_npu._inductor.codegen.scheduling import (
    NPUTritonScheduling,
    UnsupportedLinearSchedule,
)
from test_linear_codegen_loop_body import snapshot


def bodies_for(plan, nodes, sizevars):
    by_name = {node.get_name(): node for node in nodes}
    return {
        by_name[item.node_name]: reindex_loop_body(
            by_name[item.node_name]._body, item, sizevars
        )
        for item in plan.node_maps
    }


class TestLoopBodyScope(unittest.TestCase):
    def setUp(self):
        self.sizevars = SizeVarAllocator()
        self.buffers = {}
        self.graph = SimpleNamespace(
            sizevars=self.sizevars,
            get_dtype=lambda name: torch.float32,
            has_feature=lambda *args: False,
            name_to_buffer=self.buffers,
            removed_buffers=OrderedSet(),
            removed_operations=OrderedSet(),
            inplaced_to_remove=OrderedSet(),
            unaligned_buffers=OrderedSet(["input"]),
            get_buffer=lambda name: self.buffers[name],
        )
        self.scheduler = SimpleNamespace(
            _loop_mutation_trackers=[],
            available_buffer_names=OrderedSet(["input"]),
            nodes=[],
            name_to_fused_node={},
            name_to_buf={},
            mutation_real_name={},
            mutation_renames={},
        )
        self.backend = NPUTritonScheduling(self.scheduler)
        self.scheduler.get_backend = lambda device: self.backend
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_graph_handler(self.graph))
        stack.enter_context(config.patch({"constant_and_index_propagation": False}))
        self.analyzer = NPUAxisAnalyzer(self.sizevars)

    def node(self, name, reduction=False, *, with_projections=True):
        def value(index):
            if not with_projections:
                return ops.load("input", index[-1])
            return ops.add(
                ops.load("input", ModularIndexing(index[-1], 1, 6)),
                ops.index_expr(FloorDiv(index[-1], 6), torch.int32),
            )

        device = torch.device("npu:0")
        if reduction:
            data = ir.Reduction(
                device=device,
                dtype=torch.float32,
                inner_fn=lambda i, r: value(r),
                ranges=[sympy.Integer(2)],
                reduction_ranges=[sympy.Integer(24)],
                reduction_type="sum",
                src_dtype=torch.float32,
                reduction_hint=ReductionHint.INNER,
            )
        else:
            data = ir.Pointwise(
                device=device,
                dtype=torch.float32,
                inner_fn=value,
                ranges=[sympy.Integer(24)],
            )
        buffer = ir.ComputedBuffer(
            name=name,
            layout=ir.FixedLayout(device, torch.float32, data.get_size()),
            data=data,
        )
        buffer.operation_name = name
        self.buffers[name] = buffer
        self.buffers.setdefault(
            "input",
            ir.InputBuffer(
                name="input",
                layout=ir.FixedLayout(
                    device, torch.float32, [sympy.Integer(6 if with_projections else 24)]
                ),
            ),
        )
        node = SchedulerNode(self.scheduler, buffer)
        node.min_order = node.max_order = len(self.scheduler.nodes)
        self.scheduler.nodes.append(node)
        self.scheduler.name_to_fused_node[node.get_name()] = node
        for output in node.outputs:
            self.scheduler.name_to_buf[output.get_name()] = output
        return node

    def bodies(self, nodes):
        plan = self.analyzer.build_best_plan(nodes)
        self.assertIsInstance(plan, CoordinatePlan, plan)
        return plan, bodies_for(plan, nodes, self.sizevars)

    def assert_restored(self, states):
        for node, state in states.items():
            for old, current in zip(state, node.snapshot_loop_state()):
                self.assertIs(current, old)

    def _set_loop_listener(self, node, listener):
        # PyTorch 2.16 moved loop mutation tracking from the node to the scheduler.
        if hasattr(node, "_loop_mutation_listener"):
            node._loop_mutation_listener = listener
        else:
            self.scheduler._loop_mutation_trackers.clear()
            if listener is not None:
                self.scheduler._loop_mutation_trackers.append(SimpleNamespace(track=lambda: listener(node)))

    def test_install_refresh_features_second_pass_and_restore(self):
        node = self.node("out")
        plan, bodies = self.bodies([node])
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        original = node._body
        before = snapshot(original)
        states = {node: node.snapshot_loop_state()}
        previous_features = SIMDKernelFeatures([node], sympy.Integer(24))
        old_accesses = previous_features.buf_accesses()
        observed = []
        self._set_loop_listener(node, lambda changed: observed.append(changed._body))
        with self.backend._use_loop_bodies([node, node], bodies):
            self.assertIs(node._body, bodies[node])
            self.assertEqual(node._sizes, ((4, 6), ()))
            self.assertEqual(node.group[1], (24, 1))
            features = SIMDKernelFeatures([node], sympy.Integer(24))
            self.assertIsNot(features.buf_accesses(), old_accesses)
            self.assertTrue(
                any(
                    isinstance(dep, MemoryDep) and len(dep.size) == 2
                    for dep in node.read_writes.reads
                )
            )
            convert_index_expr_to_value_expr(node._body)
            self.assertTrue(
                any(op.target == "value_expr" for op in node._body.get_nodes())
            )
        self.assertEqual(observed, [original])
        self.assert_restored(states)
        self.assertEqual(snapshot(original), before)

    def test_projection_free_source_preparation_reuses_original_nodes(self):
        node = self.node("out", with_projections=False)
        original = node._body
        features = SIMDKernelFeatures([node], sympy.Integer(24))
        result = object()

        def assemble(working, coordinate, roots, *, check_ttir, simt_only_indirect_sum):
            self.assertFalse(simt_only_indirect_sum)
            self.assertIs(working, features)
            self.assertIs(node._body, original)
            self.assertIs(node._body.root_block.graph, original.root_block.graph)
            self.assertIs(node._body.indexing_exprs, original.indexing_exprs)
            self.assertTrue(coordinate.reuse_original_bodies)
            self.assertEqual(tuple(root.extent for root in roots), (24,))
            self.assertFalse(check_ttir)
            return result

        with (
            V.set_graph_handler(self.graph),
            mock.patch.object(self.backend, "_codegen_schedule_source", side_effect=assemble),
            mock.patch.object(self.backend, "_use_loop_bodies") as install,
            mock.patch.object(NPUAxisAnalyzer, "_select_layout") as merges,
        ):
            self.assertIs(self.backend._schedule_source(features, [node], source_only=True), result)
        self.assertIs(node._body, original)
        install.assert_not_called()
        merges.assert_not_called()

    def test_original_body_emission_failure_clears_active_indexing(self):
        node = self.node("out", with_projections=False)
        original = node._body
        features = SIMDKernelFeatures([node], sympy.Integer(24))

        def assemble(*args, **kwargs):
            self.assertIs(node._body, original)
            variables = [sympy.Symbol("working_index", integer=True)]
            with mock.patch.object(
                LoopBodyBlock, "__call__", side_effect=RuntimeError("body fault")
            ):
                original(variables, [])

        with (
            mock.patch.object(self.backend, "_codegen_schedule_source", assemble),
            self.assertRaisesRegex(RuntimeError, "body fault"),
        ):
            self.backend._schedule_source(features, [node])
        self.assertIs(node._body, original)
        self.assertIsNone(original.indexing)
        self.assertTrue(self.analyzer.build_best_plan([node]).reuse_original_bodies)

    def test_controlled_rejection_restores_scope_without_another_coordinate(self):
        node = self.node("out")
        features = SIMDKernelFeatures([node], sympy.Integer(24))
        selected = self.analyzer.build_best_plan([node])
        original = node.snapshot_loop_state()
        before_count = metrics.generated_kernel_count
        before_precomputed = self.sizevars.precomputed_replacements.copy()
        before_inverse = self.sizevars.inv_precomputed_replacements.copy()
        unaligned = self.graph.unaligned_buffers
        self.graph.wrapper_code = SimpleNamespace(lines=["existing"], computed_sizes=OrderedSet())
        seen = []

        def assemble(working, coordinate, roots, *, check_ttir=True, simt_only_indirect_sum):
            self.assertFalse(simt_only_indirect_sum)
            self.assertEqual(check_ttir, not source_only)
            self.assertIsNot(node._body, original[0])
            self.assertEqual(metrics.generated_kernel_count, before_count)
            self.assertEqual(self.sizevars.precomputed_replacements, before_precomputed)
            self.assertEqual(self.sizevars.inv_precomputed_replacements, before_inverse)
            self.assertEqual(self.graph.unaligned_buffers, OrderedSet(["input"]))
            self.assertIsNot(self.graph.unaligned_buffers, unaligned)
            seen.append(coordinate)
            expr = sympy.Symbol("s99") + 1
            binding = sympy.Symbol("ps99")
            self.sizevars.precomputed_replacements[expr] = binding
            self.sizevars.inv_precomputed_replacements[binding] = expr
            self.graph.wrapper_code.lines.append("compute ps99")
            self.graph.wrapper_code.computed_sizes.add(binding)
            self.graph.unaligned_buffers.add("rejected")
            metrics.generated_kernel_count += 1
            raise CannotPlanReduction("alias", "injected controlled rejection")

        for source_only in (True, False):
            seen.clear()
            with (
                self.subTest(source_only=source_only),
                mock.patch.object(
                    self.backend, "_coordinate_plan", return_value=(selected, (), False),
                ) as select,
                mock.patch.object(self.backend, "_codegen_schedule_source", assemble),
                mock.patch.object(self.backend, "_publish_node_schedule") as publish,
                self.assertRaisesRegex(UnsupportedLinearSchedule, "injected controlled rejection"),
            ):
                if source_only:
                    self.backend.generate_kernel_code_from_nodes([node])
                else:
                    self.backend.codegen_node_schedule(features, [node])
            select.assert_called_once()
            publish.assert_not_called()
            self.assertEqual(seen, [selected])
            self.assertIs(self.graph.unaligned_buffers, unaligned)
            self.assertEqual(unaligned, OrderedSet(["input"]))
            self.assertEqual(self.sizevars.precomputed_replacements, before_precomputed)
            self.assertEqual(self.sizevars.inv_precomputed_replacements, before_inverse)
            self.assertEqual(self.graph.wrapper_code.lines, ["existing"])
            self.assertFalse(self.graph.wrapper_code.computed_sizes)
            self.assertEqual(metrics.generated_kernel_count, before_count)
            self.assert_restored({node: original})

    def test_publication_failure_never_retries_or_hands_off(self):
        self.graph.wrapper_code = None
        node = self.node("out")
        features = SIMDKernelFeatures([node], sympy.Integer(24))
        for stage in ("define_kernel", "mark_run", "call_kernel"):
            kernel = mock.Mock(removed_buffers=set(), inplaced_to_remove=set())
            handoff = mock.Mock()
            with (
                self.subTest(stage=stage),
                mock.patch.object(self.backend, "_schedule_source", return_value=(kernel, "source")) as prepare,
                mock.patch.object(self.backend, "define_kernel", return_value=("kernel", "source")) as define,
                mock.patch.object(node, "mark_run") as mark,
                mock.patch.object(self.backend, "codegen_comment"),
            ):
                fault = {"define_kernel": define, "mark_run": mark, "call_kernel": kernel.call_kernel}[stage]
                fault.side_effect = UnsupportedLinearSchedule(stage)
                with self.assertRaisesRegex(UnsupportedLinearSchedule, stage):
                    self.backend.codegen_node_schedule(features, [node], on_unsupported=handoff)
                fault.assert_called_once()
                prepare.assert_called_once()
                handoff.assert_not_called()

    def test_welford_retry_changes_only_execution_coverage(self):
        node = self.node("out")
        features = SIMDKernelFeatures([node], sympy.Integer(24))
        plan = self.analyzer.build_best_plan([node])
        errors = (
            CannotPlanReduction("welford_whole_alias", "whole Welford crosses a mutation"),
            CannotPlanReduction("loop_reduction", "cannot plan loop Welford"),
        )

        with (
            mock.patch.object(
                self.backend,
                "_coordinate_plan", return_value=(plan, (), False),
            ) as select,
            mock.patch.object(self.backend, "_codegen_schedule_source", side_effect=errors) as emit,
            self.assertRaises(UnsupportedLinearSchedule) as raised,
        ):
            self.backend._schedule_source(features, [node])

        select.assert_called_once()
        first, retry = emit.call_args_list
        self.assertIs(first.args[1], plan)
        self.assertIs(retry.args[1], plan)
        self.assertNotIn("override_persistent_reduction", first.kwargs)
        self.assertIs(retry.kwargs["override_persistent_reduction"], False)
        self.assertIn("loop_reduction", str(raised.exception))
        self.assertIs(raised.exception.__cause__, errors[-1])

    def test_weak_star_mutation_names_and_availability(self):
        node = self.node("out")
        node.update_mutated_names({"input": "input_version"})
        weak = WeakDep("order", "out")
        star = StarDep("whole_buffer")
        node.add_fake_dep(weak)
        node.add_fake_dep(star)
        node.set_read_writes(
            dataclasses.replace(
                node.read_writes,
                writes=node.read_writes.writes | OrderedSet([StarDep("extra_write")]),
            )
        )
        self.scheduler.available_buffer_names.add("input_version")
        state = node.snapshot_loop_state()
        renames = node.mutation_renames
        _, bodies = self.bodies([node])
        with self.backend._use_loop_bodies([node], bodies):
            self.assertIn(weak, node.read_writes.reads)
            self.assertIn(star, node.read_writes.reads)
            self.assertIn(StarDep("extra_write"), node.read_writes.writes)
            self.assertIn("input_version", {dep.name for dep in node.read_writes.reads})
            self.assertNotIn(
                "input_version", {dep.name for dep in node.unmet_dependencies}
            )
            self.assertIs(node.mutation_renames, renames)
        self.assert_restored({node: state})

    def test_nested_group_boundaries_refresh_and_restore(self):
        first, second = self.node("first"), self.node("second")
        fused = FusedSchedulerNode(self.scheduler, [first, second])
        outer = GroupedSchedulerNode(self.scheduler, [fused], temp_grouping=True)
        outer.add_fake_dep(WeakDep("boundary_order", "first"))
        self.scheduler.nodes = [outer]
        self.scheduler.name_to_fused_node = {
            first.get_name(): fused,
            second.get_name(): outer,
        }
        saved = {n: (n.read_writes, n.unmet_dependencies) for n in (fused, outer)}
        old_group = fused.group
        states = {n: n.snapshot_loop_state() for n in (first, second)}
        _, bodies = self.bodies([first, second])
        # Only flat leaves are passed; the context must discover both owners.
        with self.backend._use_loop_bodies([first, second], bodies):
            for group in (fused, outer):
                self.assertIsNot(group.read_writes, saved[group][0])
                self.assertTrue(
                    any(
                        isinstance(dep, MemoryDep) and len(dep.size) == 2
                        for dep in group.read_writes.writes
                    )
                )
            self.assertIn(WeakDep("boundary_order", "first"), outer.unmet_dependencies)
        self.assert_restored(states)
        for group in (fused, outer):
            self.assertIs(group.read_writes, saved[group][0])
            self.assertIs(group.unmet_dependencies, saved[group][1])
        self.assertIs(fused.group, old_group)

    def test_reduction_and_tiling_caches_are_invalidated(self):
        node = self.node("reduction", reduction=True)
        _, bodies = self.bodies([node])
        old_pw, old_red = node.pointwise_read_writes(), node.reduction_read_writes()
        old_bounds = node._body.bounds()
        old_bounds.get_bounds()
        old_tilings = self.backend.candidate_tilings(node, *node.group[1])
        with mock.patch.object(
            SIMDScheduling.candidate_tilings.__func__,
            "cache_clear",
            wraps=SIMDScheduling.candidate_tilings.cache_clear,
        ) as clear:
            with self.backend._use_loop_bodies([node], bodies):
                self.assertIsNot(node.pointwise_read_writes(), old_pw)
                self.assertIsNot(node.reduction_read_writes(), old_red)
                self.assertIsNot(node._body.bounds(), old_bounds)
                working_tilings = self.backend.candidate_tilings(node, *node.group[1])
                self.assertIsNot(working_tilings, old_tilings)
                self.assertTrue(working_tilings)
                self.assertGreater(clear.call_count, 0)
                calls = clear.call_count
            self.assertGreater(clear.call_count, calls)
        self.assertIsNot(node.reduction_read_writes(), old_red)
        self.assertIs(node._body.bounds(), old_bounds)  # original body never changed
        restored_tilings = self.backend.candidate_tilings(node, *node.group[1])
        self.assertEqual(restored_tilings, old_tilings)
        self.assertIsNot(restored_tilings, working_tilings)

    def test_nested_scopes_restore_the_enclosing_working_body(self):
        node = self.node("out")
        state = node.snapshot_loop_state()
        _, first = self.bodies([node])
        with self.backend._use_loop_bodies([node], first):
            outer = node.snapshot_loop_state()
            _, second = self.bodies([node])
            with self.backend._use_loop_bodies([node], second):
                self.assertIs(node._body, second[node])
            self.assert_restored({node: outer})
        self.assert_restored({node: state})

    def test_partial_install_failure_restores_every_leaf(self):
        first, second = self.node("first"), self.node("second")
        _, bodies = self.bodies([first, second])
        states = {n: n.snapshot_loop_state() for n in (first, second)}
        with mock.patch.object(
            second, "refresh_dependencies", side_effect=RuntimeError("dependency fault")
        ):
            with self.assertRaisesRegex(RuntimeError, "dependency fault"):
                with self.backend._use_loop_bodies([first, second], bodies):
                    self.fail("must not enter emission")
        self.assert_restored(states)

    def test_group_refresh_failure_restores_leaves_and_boundary(self):
        first, second = self.node("first"), self.node("second")
        group = FusedSchedulerNode(self.scheduler, [first, second])
        self.scheduler.nodes = [group]
        _, bodies = self.bodies([first, second])
        states = {n: n.snapshot_loop_state() for n in (first, second)}
        before = group.read_writes, group.unmet_dependencies, group.group
        with mock.patch(
            "torch._inductor.scheduler.refresh_group_node_dependencies",
            side_effect=RuntimeError("group refresh fault"),
        ):
            with self.assertRaisesRegex(RuntimeError, "group refresh fault"):
                with self.backend._use_loop_bodies([group], bodies):
                    self.fail("must not enter emission")
        self.assert_restored(states)
        for current, original in zip(
            (group.read_writes, group.unmet_dependencies, group.group), before
        ):
            self.assertIs(current, original)

    def test_listener_failure_and_cancellation_restore_state(self):
        node = self.node("out")
        _, bodies = self.bodies([node])
        states = {node: node.snapshot_loop_state()}

        def fail(changed):
            raise RuntimeError("listener fault")

        self._set_loop_listener(node, fail)
        with self.assertRaisesRegex(RuntimeError, "listener fault"):
            with self.backend._use_loop_bodies([node], bodies):
                self.fail("must not enter emission")
        self.assert_restored(states)
        self._set_loop_listener(node, None)
        with self.assertRaises(KeyboardInterrupt):
            with self.backend._use_loop_bodies([node], bodies):
                raise KeyboardInterrupt
        self.assert_restored(states)

    def test_restore_error_still_restores_other_nodes(self):
        first, second = self.node("first"), self.node("second")
        nodes = [first, second]
        plan, _ = self.bodies(nodes)
        features = SIMDKernelFeatures(nodes, sympy.Integer(24))
        states = {n: n.snapshot_loop_state() for n in (first, second)}
        restore_second = second.restore_loop_state
        handoff = mock.Mock()

        def restore_then_fail(state):
            restore_second(state)
            raise RuntimeError("restore fault")

        def assemble(*args, **kwargs):
            self.graph.unaligned_buffers.add("candidate")
            return None, "source"

        with (
            mock.patch.object(second, "restore_loop_state", restore_then_fail),
            mock.patch.object(self.backend, "_coordinate_plan", return_value=(plan, (), False)),
            mock.patch.object(self.backend, "_codegen_schedule_source", side_effect=assemble),
            mock.patch.object(self.backend, "_publish_node_schedule") as publish,
            self.assertRaisesRegex(RuntimeError, "restore fault"),
        ):
            self.backend.codegen_node_schedule(features, nodes, on_unsupported=handoff)

        self.assert_restored(states)
        self.assertEqual(self.graph.unaligned_buffers, OrderedSet(["input"]))
        publish.assert_not_called()
        handoff.assert_not_called()


class TestLoopEmitter(unittest.TestCase):
    def test_pointer_advancements_follow_range_tree_keys(self):
        step = {"ptr": [sympy.Integer(4)]}
        legacy = SimpleNamespace(prefix="r0_", symt=mock.sentinel.r0)
        current = SimpleNamespace(prefix="r0_")
        for tree, advances in (
            (legacy, collections.defaultdict(dict, {legacy.symt: step})),
            (current, {current.prefix: step}),
        ):
            with self.subTest(tree=tree):
                kernel = SimpleNamespace(pointer_advancements=advances)
                self.assertEqual(LoopEmitter._pointer_advancements(kernel, tree), step)
                advances.clear()
                self.assertEqual(LoopEmitter._pointer_advancements(kernel, tree), {})
                self.assertFalse(advances)

    def test_nested_reduction_regions_complete_within_scalar_row(self):
        row, r0, r1 = sympy.symbols("row r0 r1", integer=True, nonnegative=True)
        roots = (
            RootPlan(
                "s:0", "spatial", sympy.Integer(10), "x", row,
                grid_dim=0, program_block=sympy.Integer(8),
                program_id=sympy.Symbol("pid", integer=True, nonnegative=True),
            ),
            RootPlan(
                "r:0", "reduction", sympy.Integer(3), "r0_", r0,
                tensor_dim=0, traversal="loop", vector_block=sympy.Integer(2),
            ),
            RootPlan(
                "r:1", "reduction", sympy.Integer(5), "r1_", r1,
                tensor_dim=1, traversal="loop", vector_block=sympy.Integer(4),
            ),
        )
        emitter = LoopEmitter(ExecutionPlan(roots, ("s:0", "r:0", "r:1"), 0))
        buffers = {
            name: IndentedBuffer() for name in (
                "body", "indexing_code", "loads", "compute", "stores",
                "post_loop_combine", "post_loop_store",
            )
        }
        entries = {}
        for root in roots:
            entries[root.index] = SimpleNamespace(
                name=str(root.index),
                root=SimpleNamespace(pid_cache={}, prefix=root.prefix, cache_clear=mock.Mock()),
            )
        kernel = SimpleNamespace(
            **buffers,
            triton_tensor_ndim=lambda: 2,
            index_dtype="tl.int64",
            indexing_size_str=lambda dim: ("[:, None]", "[None, :]")[dim],
            _has_constant_mask=lambda tree: False,
            _planned_entry_symbols=(row, r0, r1),
            range_tree_nodes=entries,
            codegen_reduction_indices=lambda buffer: buffer.writeline("rindex = 5 * r0 + r1"),
            inside_reduction=True,
            features=SimpleNamespace(is_reduction=lambda: True),
            cse=mock.Mock(),
            outside_loop_vars=OrderedSet(),
            pointer_advancements={},
        )
        kernel.iteration_ranges_scalar_code = TritonKernel.iteration_ranges_scalar_code.__get__(kernel)
        emitter.flush(kernel)
        emitter.begin_codegen()
        emitter.flush(kernel)
        for region in (0, 1):
            kernel.body.writeline(f"init_acc({region})")
            kernel.compute.writeline(f"update_acc({region})")
            kernel.post_loop_combine.writeline(f"finish_acc({region})")
            kernel.post_loop_store.writeline(f"store_result({region})")
            with emitter.post_reduction(kernel):
                kernel.compute.writeline(f"emit_post({region})")
        emitter.finish(kernel)
        lines = kernel.body.getvalue().splitlines()
        self.assertIn("row_offset = tl.program_id(0) * ROWBLOCK", lines)
        self.assertIn("    row = tl.full([1, 1], scalar_row, tl.int64)", lines)
        self.assertIn("    xindex = row", lines)
        self.assertIn("    xoffset = scalar_row", lines)
        self.assertTrue(any("r1_mask_1d = r1_index_1d < r1_numel" in line for line in lines))
        expected = [
            "for scalar_row in range(row_offset, min(row_offset + ROWBLOCK, row_numel)):",
        ]
        for region in (0, 1):
            expected.extend([
                f"    init_acc({region})",
                "    for loop_r0 in range(loops_r0):",
                "        for loop_r1 in range(loops_r1):",
                f"            update_acc({region})",
                f"    finish_acc({region})",
                f"    store_result({region})",
                f"    emit_post({region})",
            ])

        fragments = ("for ", "init_acc(", "update_acc(", "finish_acc(", "store_result(", "emit_post(")
        self.assertEqual([line for line in lines if line.lstrip().startswith(fragments)], expected)
        self.assertEqual(kernel.cse.invalidate.call_count, 2)
        emitter.finish(kernel)
        self.assertEqual(kernel.body.getvalue().splitlines(), lines)


if __name__ == "__main__":
    unittest.main()
