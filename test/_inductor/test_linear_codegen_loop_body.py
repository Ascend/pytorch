"""Actual new-body replay, mutable ownership and subsequent-pass isolation."""

import copy
import inspect
import itertools
import math
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.loop_body import LoopBody, LoopBodyBlock
from torch._inductor.optimize_indexing import (
    convert_index_expr_to_value_expr,
    indexing_dtype_strength_reduction,
)
from torch._inductor.virtualized import OpsWrapper, V, ops
from torch.fx import traceback as fx_traceback
from torch.utils._sympy.functions import ModularIndexing

from torch_npu._inductor.codegen.loop_body import (
    _BodyReplay,
    _CaptureIndexing,
    reindex_loop_body,
)
import test_linear_codegen_axis_semantics as semantics
from test_linear_codegen_axis_coverage import integer_value


class _ReplayOps(semantics._ScalarOps):
    def load(self, name, index):
        return super().load(name, integer_value(sympy.sympify(index), self.values))

    def store(self, name, index, value, mode=None):
        return super().store(
            name, integer_value(sympy.sympify(index), self.values), value, mode
        )

    def store_reduction(self, name, index, value):
        return super().store_reduction(
            name, integer_value(sympy.sympify(index), self.values), value
        )

    def masked(self, mask, body, other):
        self.trace.append(("masked", bool(mask), other))
        return OpsWrapper._unwrap(body()) if mask else other

    def indirect_indexing(self, value, size, check=True, wrap_neg=True):
        size = integer_value(sympy.sympify(size), self.values)
        original = int(value)
        value = original + size if wrap_neg and original < 0 else original
        if check and not 0 <= value < size:
            raise IndexError((value, size))
        self.trace.append(("indirect", original, size, check, wrap_neg, value))
        return sympy.Integer(value)

    def scan(self, *args):
        self.site = V.interpreter.current_node
        return super().scan(*args)

    def reduction(self, *args):
        self.site = V.interpreter.current_node
        return super().reduction(*args)


def execute_new(body, original_node, mapping, buffers, shapes=None, sort_values=None):
    """Invoke the returned body, including its real masked/indirect/scan shims.

    The map only labels the original logical row/R position for the scalar
    collective oracle. It does not provide index expressions to the new body.
    """
    shapes = shapes or {}
    handler = _ReplayOps(buffers, sort_values)
    for point in itertools.product(
        *(range(integer_value(v, shapes)) for v in sum(body.sizes, ()))
    ):
        values = {**shapes, **dict(zip(body.var_ranges, point))}
        handler.values = values
        plan_values = {**shapes, **dict(zip(mapping.new_iter_vars + mapping.new_reduce_vars, point))}
        old = tuple(integer_value(v, plan_values) for v in mapping.old_indices)
        ns = len(original_node._sizes[0])
        handler.row = old[:ns]
        handler.rindex = sum(
            v * math.prod(original_node._sizes[1][i + 1 :])
            for i, v in enumerate(old[ns:])
        )
        ni = len(body.iter_vars)
        with V.set_ops_handler(handler):
            body(point[:ni], point[ni:])
        assert body.indexing is None
    for (name, index), value in handler.deferred.items():
        handler.store(name, index, value)
    return handler.buffers, handler.trace


def snapshot(body):
    return (
        body.indexing,
        copy.deepcopy(body.indexing_exprs),
        dict(body.var_ranges),
        dict(body.indirect_var_ranges),
        list(body.indirect_vars),
        copy.deepcopy(body.memory_usage),
        dict(body.op_counts),
        dict(body.submodules),
        [
            (str(block.graph), [copy.deepcopy(n.meta) for n in block.graph.nodes])
            for block in [body.root_block, *body.subblocks.values()]
        ],
    )


class TestReindexedSemantics(unittest.TestCase):
    node = semantics.TestCoordinateSemantics.node
    plan = semantics.TestCoordinateSemantics.plan
    setUp = semantics.TestCoordinateSemantics.setUp

    def compare(self, node, buffers, **kwargs):
        original = semantics.execute(node, buffers, **kwargs)
        before = snapshot(node._body)
        plan = self.plan([node])
        mapping = plan.node_maps[0]
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        self.assertEqual(body.sizes, mapping.new_ranges)
        self.assertEqual(execute_new(body, node, mapping, buffers, **kwargs), original)
        self.assertEqual(snapshot(node._body), before)
        self.assertEqual(semantics.execute(node, buffers, **kwargs), original)
        return plan, original[0], original[1]

    # Reuse the semantic fixtures and independent numeric expectations, but
    # run the actual recaptured body for every candidate instead of passing a
    # coordinate map to the source-graph interpreter.
    test_nested_masked_indirect = (
        semantics.TestCoordinateSemantics.test_nested_masked_indirect_preserves_predicate_fill_and_value_source
    )
    test_masked_empty = semantics.TestCoordinateSemantics.test_masked_empty_indirect_branch_is_not_executed
    test_atomic_collisions = semantics.TestCoordinateSemantics.test_opaque_values_and_atomic_collisions_do_not_become_coordinates
    test_indirect_flags = semantics.TestCoordinateSemantics.test_unchecked_unwrapped_indirect_flags_are_preserved
    test_scan_order = (
        semantics.TestCoordinateSemantics.test_noncommutative_scan_keeps_logical_order
    )
    test_argreduce_ties = semantics.TestCoordinateSemantics.test_argreduce_ties_use_logical_indices_not_addresses
    test_welford = semantics.TestCoordinateSemantics.test_welford_variants_preserve_count_and_inputs
    test_rng = semantics.TestCoordinateSemantics.test_rng_primitive_seed_counter_and_event_count
    test_sort = semantics.TestCoordinateSemantics.test_sort_preserves_stability_and_logical_output_positions
    test_alias = semantics.TestCoordinateSemantics.test_inplace_alias_events_keep_their_original_order
    test_fixed_width_cast = semantics.TestCoordinateSemantics.test_fixed_width_value_cast_stays_in_the_value_graph
    test_indirect_shape_symbol = semantics.TestCoordinateSemantics.test_metadata_symbols_are_not_captured_by_new_axis_names
    test_runtime_radix = semantics.TestCoordinateSemantics.test_runtime_radix_is_retained_and_never_promoted_to_a_loop_axis

    def test_identity_split_and_merge(self):
        for shape in ((7,), (4, 6), (24,)):
            node = self.node("out", shape)
            self.compare(
                node,
                {"input": list(range(math.prod(shape))), "out": [0] * math.prod(shape)},
            )

    def test_chained_indirect_bounds(self):
        def fn(i, r):
            first = ops.indirect_indexing(ops.load("indices", i[0]), i[0] + 2)
            second = ops.indirect_indexing(ops.load("indices2", i[0]), first + 1)
            return ops.store("out", i[0], ops.load("weights", first * 5 + second))

        node = self.node("chain", (4,), fn=fn)
        self.compare(
            node,
            {
                "indices": [-1] * 4,
                "indices2": [-1] * 4,
                "weights": list(range(25)),
                "out": [0] * 4,
            },
        )


class TestLoopBodyIsolation(unittest.TestCase):
    node = semantics.TestCoordinateSemantics.node
    plan = semantics.TestCoordinateSemantics.plan
    setUp = semantics.TestCoordinateSemantics.setUp

    def fixture(self):
        def fn(i, r):
            value = ops.masked(
                ops.lt(ops.index_expr(i[0], torch.int32), ops.constant(9, torch.int32)),
                lambda: ops.masked(
                    ops.constant(True, torch.bool),
                    lambda: ops.load(
                        "weights",
                        ops.indirect_indexing(
                            ops.load("indices", ModularIndexing(i[0], 1, 3)), i[0] + 2
                        ),
                    ),
                    5,
                ),
                7,
            )
            return ops.store("out", i[0], value)

        node = self.node("isolation", (12,), fn=fn)
        mapping = self.plan([node]).node_maps[0]
        return node, mapping

    def test_graph_shim_stats_metadata_and_cache_ownership(self):
        node, mapping = self.fixture()
        source = node._body
        for block in [source.root_block, *source.subblocks.values()]:
            for op in block.graph.nodes:
                op.meta["custom"] = {"mutable": [1, 2]}
        source.get_nodes()  # Populate an actual per-body cached value.
        before = snapshot(source)
        with (
            fx_traceback.preserve_node_meta(),
            mock.patch.object(
                LoopBody,
                "_init_with_copy",
                side_effect=AssertionError("copy fast path"),
            ),
            mock.patch.object(
                LoopBodyBlock, "clone", side_effect=AssertionError("clone")
            ),
        ):
            body = reindex_loop_body(source, mapping, self.sizevars)
            self.assertTrue(fx_traceback.has_preserved_node_meta())
        self.assertFalse(hasattr(body, "_analyzer"))
        self.assertIs(body.submodules["get_index"].__self__, body)
        self.assertEqual(source.op_counts, body.op_counts)
        for fn in body.submodules.values():
            if hasattr(fn, "clone"):
                self.assertIs(inspect.getclosurevars(fn).nonlocals["self"], body)
        for name in (
            "indexing_exprs",
            "var_ranges",
            "indirect_vars",
            "indirect_var_ranges",
            "submodules",
            "subblocks",
            "memory_usage",
            "op_counts",
        ):
            self.assertIsNot(getattr(source, name), getattr(body, name), name)
        for kind in body.memory_usage:
            self.assertIsNot(source.memory_usage[kind], body.memory_usage[kind])
        old_blocks = [source.root_block, *source.subblocks.values()]
        new_blocks = [body.root_block, *body.subblocks.values()]
        self.assertEqual(len(old_blocks), len(new_blocks))
        for old, new in zip(old_blocks, new_blocks):
            self.assertIs(new.body, body)
            self.assertIsNot(old.graph, new.graph)
            new.graph.lint()
            for op in new.graph.nodes:
                self.assertNotIn("custom", op.meta)
                op.meta["custom"] = {"mutable": [99]}
        self.assertIsNot(source.get_nodes(), body.get_nodes())
        body.op_counts["load"] += 1
        body.indirect_vars.append(sympy.Symbol("unused"))
        for usages in body.memory_usage.values():
            usages.clear()
        self.assertEqual(snapshot(source), before)

    def test_nested_second_pass_does_not_touch_source_subgraph(self):
        def fn(i, r):
            value = ops.masked(
                ops.constant(True, torch.bool),
                lambda: ops.index_expr(ModularIndexing(i[0], 1, 3), torch.int32),
                0,
            )
            return ops.store("out", i[0], value)

        node = self.node("nested_pass", (12,), fn=fn)
        mapping = self.plan([node]).node_maps[0]
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        before = snapshot(node._body)
        convert_index_expr_to_value_expr(body)
        self.assertTrue(
            any(
                op.target == "value_expr"
                for block in body.subblocks.values()
                for op in block.graph.nodes
            )
        )
        self.assertEqual(snapshot(node._body), before)
        buffers = {"out": [0] * 12}
        self.assertEqual(
            execute_new(body, node, mapping, buffers), semantics.execute(node, buffers)
        )

    def test_source_active_indexing_and_shims_are_not_used(self):
        node, mapping = self.fixture()
        source = node._body
        source.indexing = {"active": sympy.Integer(17)}
        before = snapshot(source)
        with (
            mock.patch.object(
                LoopBody, "__call__", side_effect=AssertionError("source call")
            ),
            mock.patch.object(
                LoopBodyBlock,
                "__call__",
                side_effect=AssertionError("source block call"),
            ),
        ):
            body = reindex_loop_body(source, mapping, self.sizevars)
            buffers = {"indices": [-1] * 3, "weights": list(range(20)), "out": [0] * 12}
            self.assertEqual(
                execute_new(body, node, mapping, buffers),
                semantics.execute(node, buffers),
            )
        self.assertEqual(snapshot(source), before)

    def test_reindex_a_reindexed_body_remains_independent(self):
        node, mapping = self.fixture()
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        intermediate = copy.copy(node)
        intermediate._body, intermediate._sizes = body, body.sizes
        second_map = self.plan([intermediate]).node_maps[0]
        second = reindex_loop_body(body, second_map, self.sizevars)
        buffers = {"indices": [-1] * 3, "weights": list(range(20)), "out": [0] * 12}
        self.assertEqual(
            execute_new(second, intermediate, second_map, buffers),
            semantics.execute(intermediate, buffers),
        )
        self.assertIsNot(body.root_block.graph, second.root_block.graph)

    def test_actual_second_pass_changes_only_new_graph(self):
        def fn(i, r):
            value = ops.to_dtype(ops.index_expr(i[0], torch.int32), torch.int64)
            return ops.store("out", i[0], value)

        node = self.node("second", (12,), fn=fn)
        source = node._body
        mapping = self.plan([node]).node_maps[0]
        before = snapshot(source)
        body = reindex_loop_body(source, mapping, self.sizevars)
        self.assertIsNot(body.root_block.graph, source.root_block.graph)
        cast = next(op for op in body.get_nodes() if op.target == "to_dtype")
        self.assertEqual(cast.args[2], torch.int64)
        indexing_dtype_strength_reduction(body)
        self.assertEqual(cast.args[2], torch.int32)
        convert_index_expr_to_value_expr(body)
        self.assertTrue(any(op.target == "value_expr" for op in body.get_nodes()))
        self.assertEqual(snapshot(source), before)
        buffers = {"out": [0] * 12}
        self.assertEqual(
            execute_new(body, node, mapping, buffers), semantics.execute(node, buffers)
        )

    def test_native_body_can_rebind_after_second_pass_and_failed_emission(self):
        def body(indices, _):
            value = ops.to_dtype(ops.index_expr(indices[0], torch.int32), torch.int64)
            return ops.store("out", indices[0], value)

        node = self.node("out", (12,), fn=body)
        source = node._body
        plan = self.plan([node])
        self.assertTrue(plan.reuse_original_bodies)
        expected = semantics.execute(node, {"out": [0] * 12})
        indexing_dtype_strength_reduction(source)
        convert_index_expr_to_value_expr(source)
        self.assertTrue(any(op.target == "value_expr" for op in source.get_nodes()))
        handler = _ReplayOps({"out": [0] * 12})
        handler.values = {}
        with (
            V.set_ops_handler(handler),
            mock.patch.object(handler, "store", side_effect=RuntimeError("store fault")),
            self.assertRaisesRegex(RuntimeError, "store fault"),
        ):
            source([sympy.Integer(7)], [])
        self.assertIsNotNone(source.indexing)
        self.assertEqual(
            execute_new(source, node, plan.node_maps[0], {"out": [0] * 12}), expected
        )
        self.assertIsNone(source.indexing)

    def test_capture_uses_only_proven_simplification(self):
        node, mapping = self.fixture()
        before = copy.deepcopy(self.sizevars.shape_env.guards)
        with (
            mock.patch.object(
                self.sizevars,
                "simplify_with_ranges",
                side_effect=AssertionError("unapproved simplifier"),
            ),
            config.patch({"constant_and_index_propagation": True}),
        ):
            body = reindex_loop_body(node._body, mapping, self.sizevars)
        self.assertEqual(self.sizevars.shape_env.guards, before)
        buffers = {"indices": [-1] * 3, "weights": list(range(20)), "out": [0] * 12}
        self.assertEqual(
            execute_new(body, node, mapping, buffers), semantics.execute(node, buffers)
        )

    def test_capture_failure_restores_local_state_and_contexts(self):
        node, mapping = self.fixture()
        before = snapshot(node._body)
        replay = _BodyReplay(node._body, mapping)
        load = _CaptureIndexing.load

        def fail_after_indirect(capture, name, index):
            if name == "weights":
                self.assertTrue(replay.indirect)
                raise RuntimeError("capture fault")
            return load(capture, name, index)

        saved_handler = V.get_ops_handler()
        with (
            mock.patch(
                "torch_npu._inductor.codegen.loop_body._BodyReplay", return_value=replay
            ),
            mock.patch.object(_CaptureIndexing, "load", fail_after_indirect),
            fx_traceback.preserve_node_meta(),
        ):
            with self.assertRaisesRegex(RuntimeError, "capture fault"):
                reindex_loop_body(node._body, mapping, self.sizevars)
            self.assertTrue(fx_traceback.has_preserved_node_meta())
        self.assertIs(V.get_ops_handler(), saved_handler)
        self.assertIsNone(replay.coordinates)
        self.assertEqual(replay.indirect, {})
        self.assertEqual(snapshot(node._body), before)
        # A fresh attempt after the injected failure must succeed.
        reindex_loop_body(node._body, mapping, self.sizevars)

    def test_runtime_exception_clears_replay_and_allows_retry(self):
        node, mapping = self.fixture()
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        replay = _BodyReplay(body)
        before = snapshot(body)
        handler = _ReplayOps(
            {"indices": [99] * 3, "weights": [1] * 20, "out": [0] * 12}
        )
        handler.values = {}
        point = [0] * len(body.iter_vars)
        with V.set_ops_handler(handler):
            with self.assertRaises(IndexError):
                replay(point, [])
            self.assertIsNone(replay.coordinates)
            self.assertEqual(replay.indirect, {})
            handler.buffers["indices"] = [-1] * 3
            replay(point, [])
        self.assertEqual(snapshot(body), before)

    def test_indirect_rebinding_is_simultaneous(self):
        def fn(i, r):
            a = ops.indirect_indexing(ops.load("indices", i[0]), 5)
            b = ops.indirect_indexing(ops.load("indices2", i[0]), a + 1)
            return ops.load("weights", 5 * a + b)

        node = self.node("rename", (2,), fn=fn)
        mapping = self.plan([node]).node_maps[0]
        replay = _BodyReplay(node._body, mapping)
        a, b = node._body.indirect_vars
        seen = []

        class RenameOps(_ReplayOps):
            def indirect_indexing(self, value, size, *flags):
                seen.append(size)
                return b if len(seen) == 1 else sympy.Integer(2)

            def load(self, name, index):
                if name == "weights":
                    seen.append(index)
                    return 0
                return super().load(name, index)

        handler = RenameOps({"indices": [1, 1], "indices2": [2, 2]})
        handler.values = {}
        with V.set_ops_handler(handler):
            replay([0] * len(mapping.new_iter_vars), [])
        self.assertEqual(seen, [5, b + 1, 5 * b + 2])


if __name__ == "__main__":
    unittest.main()
