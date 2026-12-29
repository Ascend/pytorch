"""Per-access pointer/value plans from real recaptured bodies, with tensor oracles."""

import dataclasses
import itertools
from types import SimpleNamespace
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.virtualized import V, ops
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor.codegen.access_facts import CannotPlanAccess, is_low_precision_copy
from torch_npu._inductor.codegen.codegen_contracts import (
    AccessValue, IndirectAccess, MaskScope, ValueLayout,
)
from torch_npu._inductor.codegen.kernel_analysis import IndexAnalysis, ReductionAnalysis
from torch_npu._inductor.codegen.loop_body import reindex_loop_body
from torch_npu._inductor.codegen.split_tiling import SplitTiling
import test_linear_codegen_axis_analysis as fixtures
from test_linear_codegen_axis_coverage import integer_value
from test_linear_codegen_loop_body import _ReplayOps, snapshot


@dataclasses.dataclass(frozen=True)
class AccessTransform:
    # Transpose present dimensions, insert singleton dimensions, broadcast.
    source_axes: tuple[str, ...]
    target_axes: tuple[str, ...]
    broadcast: tuple[sympy.Expr, ...]

    @property
    def permutation(self):
        return tuple(
            self.source_axes.index(a) for a in self.target_axes if a in self.source_axes
        )

    @property
    def reshape(self):
        return tuple(
            size if axis in self.source_axes else sympy.S.One
            for axis, size in zip(self.target_axes, self.broadcast)
        )


def pointer_shape(plan):
    sizes = dict(zip(plan.value_layout.axes, plan.value_layout.shape))
    return tuple(sizes[axis] for axis in plan.pointer_axes)


def value_transform(plan):
    if plan.key.kind in ("store", "store_reduction"):
        return AccessTransform(plan.value_layout.axes, plan.pointer_axes, pointer_shape(plan))
    return AccessTransform(plan.pointer_axes, plan.value_layout.axes, plan.value_layout.shape)


def predicate_transform(plan):
    return AccessTransform(plan.value_layout.axes, plan.pointer_axes, pointer_shape(plan))


class TensorOps:
    permute = staticmethod(lambda value, order: value.permute(order))
    reshape = staticmethod(lambda value, shape: value.reshape(tuple(map(int, shape))))
    broadcast_to = staticmethod(
        lambda value, shape: torch.broadcast_to(value, tuple(map(int, shape)))
    )


def match_access(plans, key):
    """Match semantics, never the ordinal of a load surviving CSE."""
    matching = tuple(dict.fromkeys(plan for plan in plans if plan.key == key))
    if not matching:
        raise CannotPlanAccess(
            "access_match", "no plan matches the complete access key"
        )
    if len(matching) == 1:
        return matching[0]
    raise CannotPlanAccess(
        "access_match", "ambiguous access layouts need a verified common plain plan"
    )


def transform_value(value, transform, handler):
    """Apply the planned transform to a reference tensor."""
    permutation = transform.permutation
    if permutation != tuple(range(len(transform.source_axes))):
        value = handler.permute(value, permutation)
    value = handler.reshape(value, transform.reshape)
    return handler.broadcast_to(value, transform.broadcast)


def pointer_tensor(plan, roots, *, scalar=None, symbols=None, device="cpu"):
    scalar, symbols = scalar or {}, symbols or {}
    by_id = {r.axis_id: r for r in roots}
    shape = tuple(integer_value(s, symbols) for s in pointer_shape(plan))
    data = []
    for point in itertools.product(*(range(s) for s in shape)):
        values = {
            **symbols,
            **{by_id[a].index: v for a, v in scalar.items()},
            **{by_id[a].index: v for a, v in zip(plan.pointer_axes, point)},
        }
        data.append(integer_value(plan.key.address, values))
    return torch.tensor(data, dtype=torch.int64, device=device).reshape(shape)


def planned_load(plan, roots, buffer, *, device="cpu", scalar=None, symbols=None):
    pointer = pointer_tensor(plan, roots, scalar=scalar, symbols=symbols, device=device)
    loaded = buffer[pointer]
    return transform_value(loaded, value_transform(plan), TensorOps)


class TestAccessPlans(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node
    plan = fixtures.TestCoordinateLinearization.plan

    def test_copy_mask_source_before_and_after_reindex(self):
        def selection(i, _):
            left, right = ops.load("left", i[0]), ops.load("right", i[0])
            if mask_source == "data":
                mask = ops.lt(left, right)
            elif mask_source == "bool":
                mask = ops.load("mask", i[0])
            else:
                mask = ops.lt(
                    ops.index_expr(i[0], torch.int64), ops.constant(3, torch.int64)
                )
                if mask_source == "mixed":
                    mask = ops.bitwise_and(mask, ops.logical_not(ops.load("mask", i[0])))
            return ops.store("out", i[0], ops.where(mask, left, right), mode=mode)

        for dtype, mask_source, mode in itertools.product(
            (torch.float16, torch.bfloat16),
            ("index", "bool", "mixed", "data"),
            (None, "atomic_add"),
        ):
            with self.subTest(dtype=dtype, mask_source=mask_source, mode=mode):
                node = self.node("out", (7,), fn=selection)
                [mapping] = self.plan([node]).node_maps
                recaptured = reindex_loop_body(node._body, mapping, self.sizevars)
                for body in (node._body, recaptured):
                    dtypes = dict.fromkeys(("left", "right", "out"), dtype)
                    dtypes["mask"] = torch.bool
                    self.assertEqual(
                        is_low_precision_copy(body, dtypes.__getitem__),
                        mask_source != "data" and mode is None,
                    )
                    dtypes["right"] = torch.bfloat16 if dtype == torch.float16 else torch.float16
                    self.assertFalse(is_low_precision_copy(body, dtypes.__getitem__))

    def test_bool_mask_selection_requires_copy_values(self):
        def selection(i, _):
            mask = ops.load("mask", i[0])
            if kind == "masked":
                value = ops.masked(mask, lambda: ops.load("left", i[0]), 0.0)
            else:
                left, right = ops.load("left", i[0]), ops.load("right", i[0])
                if kind == "arithmetic":
                    left = ops.add(left, right)
                elif kind == "cast":
                    left = ops.to_dtype(left, torch.float32)
                elif kind == "mask_as_value":
                    left = mask
                elif kind == "nested":
                    right = ops.where(ops.logical_not(mask), right, left)
                value = ops.where(mask, left, right)
            return ops.store("out", i[0], value)

        for dtype, kind in itertools.product(
            (torch.float16, torch.bfloat16),
            ("nested", "masked", "arithmetic", "cast", "mask_as_value"),
        ):
            with self.subTest(dtype=dtype, kind=kind):
                node = self.node("out", (7,), fn=selection)
                [mapping] = self.plan([node]).node_maps
                recaptured = reindex_loop_body(node._body, mapping, self.sizevars)
                dtypes = dict.fromkeys(("left", "right", "out"), dtype)
                dtypes["mask"] = torch.bool
                for body in (node._body, recaptured):
                    self.assertEqual(
                        is_low_precision_copy(body, dtypes.__getitem__),
                        kind in ("nested", "masked"),
                    )
                    for mask_dtype in (torch.int8, torch.float32):
                        self.assertFalse(is_low_precision_copy(
                            body, {**dtypes, "mask": mask_dtype}.__getitem__,
                        ))

    def prepare(self, node, *, reuse_original=False):
        coordinate = self.plan([node])
        mapping = coordinate.node_maps[0]
        if reuse_original:
            self.assertTrue(coordinate.reuse_original_bodies)
            body = node._body
        else:
            body = reindex_loop_body(node._body, mapping, self.sizevars)
        roots = SplitTiling.build_roots(coordinate, self.sizevars)
        bindings = tuple(zip(body.var_ranges, (r.axis_id for r in roots)))
        layout = ValueLayout(
            mapping.region_id,
            "main" if body.reduce_vars else "pointwise",
            tuple(r.axis_id for r in roots),
            tuple(r.extent for r in roots),
            tuple(i for i, r in enumerate(roots) if r.role == "spatial"),
        )
        before = snapshot(body)
        facts = IndexAnalysis.collect_access_facts(
            body,
            node.get_name(),
            mapping.region_id,
            self.sizevars,
            self.graph.get_dtype,
        )
        analysis = IndexAnalysis(body.var_ranges, bindings, roots, layout, self.sizevars)
        plans = tuple(analysis.plan_bound_access(fact) for fact in facts)
        self.assertEqual(snapshot(body), before)
        return body, roots, layout, facts, plans

    def test_indirect_native_and_reindexed_bodies_keep_access_semantics(self):
        def body(indices, _):
            indirect = ops.indirect_indexing(ops.load("indices", indices[0]), 3)
            value = ops.load("weights", 3 * indices[0] + indirect)
            return ops.store("out", indices[0], value)

        for reuse_original in (True, False):
            with self.subTest(reuse_original=reuse_original):
                node = self.node("out", (3,), fn=body)
                working, _, _, _, plans = self.prepare(node, reuse_original=reuse_original)
                [access] = [plan for plan in plans if plan.key.buffer == "weights"]
                self.assertTrue(access.key.indirect)
                handler = _ReplayOps({
                    "indices": [2, 0, 1],
                    "weights": [10, 20, 30, 40, 50, 60, 70, 80, 90],
                    "out": [0] * 3,
                })
                handler.values = {}
                with V.set_ops_handler(handler):
                    for position in range(3):
                        working([sympy.Integer(position)], [])
                self.assertEqual(handler.buffers["out"], [30, 40, 80])
                self.assertIsNone(working.indexing)

    def matrix(self):
        def fn(i, r):
            a = ops.load("p", 4 * i[0] + i[1])
            b = ops.load("q", 3 * i[1] + i[0])
            bias = ops.load("bias", i[0])
            return ops.store("out", 4 * i[0] + i[1], ops.add(ops.add(a, b), bias))

        return self.prepare(self.node("matrix", (3, 4), fn=fn))

    def test_two_input_transpose_and_bias_share_value_layout(self):
        body, roots, layout, facts, plans = self.matrix()
        loads = {a.key.buffer: a for a in plans if a.key.kind == "load"}
        plans = loads
        self.assertEqual(plans["p"].pointer_axes, ("s:0", "s:1"))
        self.assertEqual(plans["q"].pointer_axes, ("s:0", "s:1"))
        self.assertEqual(plans["bias"].pointer_axes, ("s:0",))
        self.assertEqual(value_transform(plans["q"]).permutation, (0, 1))
        self.assertEqual(value_transform(plans["bias"]).reshape, (3, 1))
        p = torch.arange(12, dtype=torch.float32)
        q = torch.arange(12, dtype=torch.float32) * 10
        bias = torch.arange(3, dtype=torch.float32) * 100
        actual = sum(
            planned_load(plans[n], roots, b)
            for n, b in (("p", p), ("q", q), ("bias", bias))
        )
        expected = p.reshape(3, 4) + q.reshape(4, 3).t() + bias[:, None]
        torch.testing.assert_close(actual, expected)

    def test_transposed_store_uses_shared_value_layout(self):
        def fn(i, r):
            return ops.store("out", 3 * i[1] + i[0], ops.load("input", 4 * i[0] + i[1]))

        _, roots, _, _, plans = self.prepare(self.node("store", (3, 4), fn=fn))
        a = next(a for a in plans if a.key.kind == "store")
        p = a
        source = torch.arange(12).reshape(3, 4)
        value = transform_value(source, value_transform(p), TensorOps)
        pointer = pointer_tensor(p, roots)
        result = torch.zeros(12, dtype=torch.int64)
        result[pointer.flatten()] = value.flatten()
        torch.testing.assert_close(result, source.t().contiguous().flatten())

    def test_constant_load_broadcast_and_scalar_outer_axis(self):
        def fn(i, r):
            return ops.store("out", 4 * i[0] + i[1], ops.load("bias", 0))

        body, roots, layout, facts, plans = self.prepare(
            self.node("constant", (3, 4), fn=fn)
        )
        a = next(a for a in plans if a.key.kind == "load")
        p = a
        self.assertEqual(p.pointer_axes, ())
        torch.testing.assert_close(
            planned_load(p, roots, torch.tensor([7.0])), torch.full((3, 4), 7.0)
        )
        # The same access contract also supports a scalar outer Root.
        fact = next(f for f in facts if f.key.kind == "load")
        bindings = tuple(zip(body.var_ranges, (r.axis_id for r in roots)))
        scalar_layout = dataclasses.replace(
            layout, axes=("s:1",), shape=(4,), result_projection=(0,)
        )
        analysis = IndexAnalysis(
            body.var_ranges, bindings, roots, scalar_layout, self.sizevars
        )
        p = analysis.plan_bound_access(fact)
        self.assertEqual(value_transform(p).broadcast, (4,))

    def test_mask_scopes_preserve_fill_without_assigning_it_to_every_load(self):
        def fn(i, r):
            pred = ops.lt(
                ops.index_expr(i[0], torch.int32), ops.constant(2, torch.int32)
            )
            a = ops.masked(
                pred,
                lambda: ops.add(
                    ops.load("input", i[0]), ops.constant(1, torch.float32)
                ),
                -7.0,
            )
            b = ops.masked(pred, lambda: ops.load("input", i[0]), 13.0)
            return ops.store("out", i[0], ops.add(a, b))

        _, roots, _, facts, plans = self.prepare(self.node("masked", (4,), fn=fn))
        loads = [f for f in facts if f.key.kind == "load"]
        self.assertEqual(len(loads), 2)
        self.assertEqual(loads[0].key.address, loads[1].key.address)
        self.assertNotEqual(loads[0].key, loads[1].key)
        self.assertNotEqual(loads[0].key.masks[0].other, loads[1].key.masks[0].other)
        self.assertEqual(
            loads[0].key.masks[0].predicate, loads[1].key.masks[0].predicate
        )
        self.assertTrue(all(a.key.masks for a in plans if a.key.kind == "load"))

    def test_signed_zero_and_non_scalar_fill_remain_distinct(self):
        def fn(i, r):
            pred = ops.lt(
                ops.index_expr(i[0], torch.int32), ops.constant(2, torch.int32)
            )
            a = ops.masked(pred, lambda: ops.load("input", i[0]), 0.0)
            b = ops.masked(pred, lambda: ops.load("input", i[0]), -0.0)
            c = ops.masked(
                pred, lambda: ops.load("input", 0), ops.index_expr(i[0], torch.float32)
            )
            return ops.store("out", i[0], ops.add(ops.add(a, b), c))

        _, roots, _, facts, plans = self.prepare(self.node("fills", (4,), fn=fn))
        loads = [f for f in facts if f.key.kind == "load"]
        self.assertNotEqual(loads[0].key.masks[0].other, loads[1].key.masks[0].other)
        a = [a for a in plans if a.key.kind == "load"][-1]
        self.assertEqual(a.pointer_axes, ("s:0",))
        self.assertEqual(a.key.masks[0].other.kind, "producer")

    def test_nested_masked_indirect_keeps_actual_data_source_and_dynamic_bound(self):
        def fn(i, r):
            def child():
                index = ops.indirect_indexing(
                    ops.load("indices", ModularIndexing(i[0], 1, 3)),
                    i[0] + 2,
                    check=False,
                    wrap_neg=False,
                )
                return ops.masked(
                    ops.gt(
                        ops.index_expr(i[0], torch.int32), ops.constant(1, torch.int32)
                    ),
                    lambda: ops.load("input", index),
                    5.0,
                )

            value = ops.masked(ops.constant(True, torch.bool), child, 9.0)
            return ops.store("out", i[0], value)

        _, roots, _, facts, plans = self.prepare(self.node("indirect", (12,), fn=fn))
        f = next(f for f in facts if f.key.buffer == "input")
        self.assertEqual(len(f.key.masks), 2)
        (indirect,) = f.key.indirect
        self.assertFalse(indirect.check or indirect.wrap_neg)
        self.assertEqual(indirect.source.kind, "producer")
        self.assertTrue(indirect.source.coordinates)
        self.assertTrue(indirect.size.free_symbols)
        self.assertEqual(
            len(next(a for a in plans if a.key.buffer == "input").pointer_axes), 2
        )

    def test_atomic_repeated_addresses_do_not_collapse_value_lanes(self):
        def fn(i, r):
            return ops.store(
                "out", i[0], ops.load("input", 4 * i[0] + i[1]), mode="atomic_add"
            )

        _, roots, _, _, plans = self.prepare(self.node("atomic", (3, 4), fn=fn))
        a = next(a for a in plans if a.key.kind == "store")
        p = a
        self.assertEqual(set(p.pointer_axes), {"s:0", "s:1"})
        pointer = pointer_tensor(p, roots)
        value = transform_value(
            torch.arange(12).reshape(3, 4), value_transform(p), TensorOps
        )
        result = torch.zeros(3, dtype=torch.int64).scatter_add_(
            0, pointer.flatten(), value.flatten()
        )
        torch.testing.assert_close(result, torch.arange(12).reshape(3, 4).sum(1))
        self.assertEqual(p.key.mode, "atomic_add")

    def test_indirect_wrapping_bound_adds_axes_even_for_scalar_data(self):
        def fn(i, r):
            first = ops.indirect_indexing(ops.load("indices", 0), i[0] + 2)
            second = ops.indirect_indexing(ops.load("indices", 1), first + 1)
            return ops.store("out", i[0], ops.load("input", second))

        _, roots, _, facts, plans = self.prepare(self.node("bound_axes", (6,), fn=fn))
        fact = next(f for f in facts if f.key.buffer == "input")
        self.assertEqual(len(fact.key.indirect), 2)
        self.assertFalse(fact.key.indirect[0].source.coordinates)
        analysis = next(a for a in plans if a.key.buffer == "input")
        self.assertEqual(analysis.pointer_axes, ("s:0",))

    def test_masked_transpose_shares_predicate_layout_and_retains_outer_fill(self):
        def fn(i, r):
            predicate = ops.gt(
                ops.index_expr(i[1], torch.int32), ops.constant(0, torch.int32)
            )
            value = ops.masked(
                predicate,
                lambda: ops.add(
                    ops.load("q", 3 * i[1] + i[0] - 3), ops.constant(1, torch.float32)
                ),
                -7.0,
            )
            return ops.store("out", 4 * i[0] + i[1], value)

        _, roots, _, _, plans = self.prepare(self.node("mask_transpose", (3, 4), fn=fn))
        analysis = next(a for a in plans if a.key.kind == "load")
        plan = analysis
        self.assertEqual(plan.pointer_axes, ("s:0", "s:1"))
        mask = torch.arange(4)[None, :].expand(3, 4) > 0
        pointer_mask = transform_value(
            mask, predicate_transform(plan), TensorOps
        )
        pointers = pointer_tensor(plan, roots)
        buffer = torch.arange(12, dtype=torch.float32)
        # Only true lanes are read; j=0 has negative addresses.
        raw = torch.zeros(tuple(map(int, pointer_shape(plan))))
        raw[pointer_mask] = buffer[pointers[pointer_mask]]
        value = transform_value(raw, value_transform(plan), TensorOps)
        result = torch.where(mask, value + 1, -7.0)
        expected = torch.tensor(
            [[-7.0] + [3 * j + i - 2 for j in range(1, 4)] for i in range(3)]
        )
        torch.testing.assert_close(result, expected)

    def test_three_dimensional_bias_and_real_scalar_outer_binding(self):
        def fn(i, r):
            return ops.store(
                "out",
                12 * i[0] + 4 * i[1] + i[2],
                ops.add(
                    ops.load("input", 12 * i[0] + 4 * i[1] + i[2]),
                    ops.load("bias", i[0] + 2 * i[2]),
                ),
            )

        body, roots, layout, facts, plans = self.prepare(
            self.node("three_dims", (2, 3, 4), fn=fn)
        )
        bias = next(a for a in plans if a.key.buffer == "bias")
        plan = bias
        self.assertEqual(plan.pointer_axes, ("s:0", "s:2"))
        expected = torch.arange(8).reshape(4, 2).t()[:, None, :].expand(2, 3, 4)
        torch.testing.assert_close(planned_load(plan, roots, torch.arange(8)), expected)
        scalar_layout = dataclasses.replace(
            layout, axes=("s:1", "s:2"), shape=(3, 4), result_projection=(0, 1)
        )
        bindings = tuple(zip(body.var_ranges, (r.axis_id for r in roots)))
        fact = next(f for f in facts if f.key.buffer == "input")
        analysis = IndexAnalysis(
            body.var_ranges, bindings, roots, scalar_layout, self.sizevars
        )
        plan = analysis.plan_bound_access(fact)
        torch.testing.assert_close(
            planned_load(plan, roots, torch.arange(24), scalar={"s:0": 1}),
            torch.arange(24).reshape(2, 3, 4)[1],
        )

    def test_equal_shape_different_axis_layouts_cannot_share_plain_plan(self):
        node = self.node("square", (2, 2))
        body, roots, layout, facts, plans = self.prepare(node)
        fact = next(f for f in facts if f.key.kind == "load")
        one = next(p for p in plans if p.key.kind == "load")
        bindings = tuple(zip(body.var_ranges, (r.axis_id for r in roots)))
        swapped_layout = dataclasses.replace(layout, axes=("s:1", "s:0"))
        analysis = IndexAnalysis(
            body.var_ranges, bindings, roots, swapped_layout, self.sizevars
        )
        two = analysis.plan_bound_access(fact)
        self.assertEqual(value_transform(one).broadcast, value_transform(two).broadcast)
        self.assertNotEqual(value_transform(one), value_transform(two))
        with self.assertRaises(CannotPlanAccess):
            match_access((one, two), one.key)

    def test_collector_and_analysis_leave_shape_facts_and_body_unchanged(self):
        body, roots, layout, _, _ = self.matrix()
        before = snapshot(body)
        env = self.sizevars.shape_env
        assumptions = tuple(env.guards), dict(env.replacements), dict(env.var_to_range)
        with (
            mock.patch.object(
                self.sizevars, "optimization_hint", side_effect=AssertionError("hint")
            ),
            mock.patch.object(
                self.sizevars,
                "simplify_with_ranges",
                side_effect=AssertionError("range simplify"),
            ),
        ):
            facts = IndexAnalysis.collect_access_facts(
                body, "readonly", layout.region_id, self.sizevars, self.graph.get_dtype
            )
            bindings = tuple(zip(body.var_ranges, (r.axis_id for r in roots)))
            analysis = IndexAnalysis(
                body.var_ranges, bindings, roots, layout, self.sizevars
            )
            for fact in facts:
                analysis.plan_bound_access(fact)
        self.assertEqual(snapshot(body), before)
        self.assertEqual(
            assumptions,
            (tuple(env.guards), dict(env.replacements), dict(env.var_to_range)),
        )

    def test_reduction_store_projects_only_spatial_value_axes(self):
        _, roots, layout, facts, plans = self.prepare(self.node("reduce", (3,), (4,)))
        a = next(a for a in plans if a.key.kind == "store_reduction")
        self.assertEqual(value_transform(a).source_axes, ("s:0",))
        self.assertEqual(a.pointer_axes, ("s:0",))
        p = a
        self.assertEqual(pointer_shape(p), (3,))

    def test_gather_reduction_store_keeps_provenance_without_reduction_pointer_lanes(self):
        for kind, reuse_original in itertools.product(("sum", "max"), (False, True)):
            with self.subTest(kind=kind, reuse_original=reuse_original):
                def fn(i, r):
                    index = ops.indirect_indexing(
                        ops.load("indices", 4 * i[0] + r[0]), 7, wrap_neg=False,
                    )
                    value = ops.load("input", 7 * i[0] + index)
                    result = ops.reduction(torch.float32, torch.float32, kind, value)
                    return ops.store_reduction("out", i[0], result)

                _, roots, _, facts, plans = self.prepare(
                    self.node("out", (3,), (4,), fn=fn), reuse_original=reuse_original,
                )
                load = next(plan for plan in plans if plan.key.buffer == "input")
                store = next(plan for plan in plans if plan.key.kind == "store_reduction")
                self.assertEqual(load.pointer_axes, ("s:0", "r:0"))
                self.assertEqual(store.pointer_axes, ("s:0",))
                self.assertEqual(store.value_layout.axes, ("s:0",))
                self.assertEqual(store.key.indirect, load.key.indirect)
                (indirect,) = store.key.indirect
                self.assertEqual(indirect.source.coordinates, tuple(root.index for root in roots))
                self.assertEqual((indirect.size, indirect.check, indirect.wrap_neg), (7, True, False))
                self.assertTrue(next(f for f in facts if f.key.kind == "store_reduction").key.indirect)

    def test_reduction_store_rejects_actual_reduced_address_and_mask_dependencies(self):
        body, roots, layout, facts, _ = self.prepare(self.node("reduce", (3,), (4,)))
        spatial, reduced = body.var_ranges
        analysis = IndexAnalysis(
            body.var_ranges, tuple(zip(body.var_ranges, (r.axis_id for r in roots))),
            roots, layout, self.sizevars,
        )
        fact = next(f for f in facts if f.key.kind == "store_reduction")
        first, second = sympy.symbols("indirect0 indirect1", integer=True)
        scalar = AccessValue("literal", "int:0")
        source = AccessValue("producer", (None, 0), coordinates=(reduced,))
        inner = IndirectAccess(first, source, sympy.Integer(7), True, False)
        outer = IndirectAccess(
            second, AccessValue("producer", (None, 1), indirect_symbols=(first,)),
            sympy.Integer(7), True, True,
        )
        bound = dataclasses.replace(outer, source=scalar, size=first + 1)
        coordinate_bound = dataclasses.replace(outer, source=scalar, size=reduced + 2)
        indirect_predicate = AccessValue("producer", (None, 2), indirect_symbols=(second,))
        for label, address, masks, indirect in (
            ("direct", reduced, (), ()),
            ("source", second, (), (inner, outer)),
            ("nested_bound", second, (), (inner, bound)),
            ("coordinate_bound", second, (), (coordinate_bound,)),
            ("predicate", spatial, (MaskScope(source, scalar),), ()),
            ("indirect_predicate", spatial, (MaskScope(indirect_predicate, scalar),), (inner, outer)),
            ("indirect_other", spatial, (MaskScope(scalar, indirect_predicate),), (inner, outer)),
        ):
            with self.subTest(dependency=label):
                key = dataclasses.replace(fact.key, address=address, masks=masks, indirect=indirect)
                with self.assertRaisesRegex(CannotPlanAccess, "reduction output address"):
                    analysis.plan_bound_access(dataclasses.replace(fact, key=key))

        # The same sources and bounds are harmless when only the stored value
        # depends on them. Preserve their metadata instead of projecting it.
        for indirect in ((inner, bound), (coordinate_bound,)):
            key = dataclasses.replace(fact.key, indirect=indirect)
            plan = analysis.plan_bound_access(dataclasses.replace(fact, key=key))
            self.assertEqual(plan.pointer_axes, ("s:0",))
            self.assertEqual(len(plan.key.indirect), len(indirect))

    def test_reduction_masks_follow_scheduled_consumers_per_axis(self):
        first = self.node("first", (3, 5), (4,))
        second = self.node("second", (3, 5), (4,))

        def epilogue(i, _):
            value = ops.neg(ops.log(ops.load("first", 5 * i[0] + i[1])))
            return ops.store("post", 5 * i[0] + i[1], value)

        post = self.node("post", (3, 5), fn=epilogue)
        post.ancestors.add("first")
        nodes = [first, second, post]
        plans = {
            name: SimpleNamespace(fact=SimpleNamespace(node_name=name))
            for name in ("first", "second")
        }
        masks = ("xmask", "ymask")
        guards = {"first": masks, "second": masks, "post": ("xmask",)}
        self.assertEqual(
            ReductionAnalysis.elidable_spatial_masks(plans, nodes, masks, guards),
            {"first": ("xmask",), "second": masks},
        )

        with mock.patch.object(post, "has_side_effects", return_value=True):
            self.assertEqual(
                ReductionAnalysis.elidable_spatial_masks(plans, nodes, masks, guards),
                {"first": (), "second": masks},
            )

    def test_welford_members_share_their_consumers_mask_constraints(self):
        mean = self.node("mean", (3,), (4,))
        m2 = self.node("m2", (3,), (4,))
        post = self.node("post", (3,))
        post.ancestors.add("m2")
        shared = SimpleNamespace(fact=SimpleNamespace(node_name="mean"))
        masks = ("xmask",)
        guards = {"mean": masks, "m2": masks, "post": ()}
        self.assertEqual(
            ReductionAnalysis.elidable_spatial_masks(
                {"mean": shared, "m2": shared}, [mean, m2, post], masks, guards,
            ),
            {"mean": (), "m2": ()},
        )

    def test_seed_load_retains_scalar_abi(self):
        def fn(i, r):
            seed = ops.load_seed("seeds", 0)
            value = ops.rand(seed, ops.index_expr(i[0], torch.int32))
            return ops.store("out", i[0], value)

        self.graph.get_dtype = lambda name: (
            torch.int64 if name == "seeds" else torch.float32
        )
        _, roots, _, _, plans = self.prepare(self.node("rng", (8,), fn=fn))
        analysis = next(a for a in plans if a.key.kind == "load_seed")
        plan = analysis
        self.assertEqual(plan.pointer_axes, ())
        self.assertEqual(value_transform(plan).broadcast, ())
        self.assertEqual(planned_load(plan, roots, torch.tensor([1234])).item(), 1234)

    def test_rand_counter_can_differ_from_the_store_index(self):
        def fn(i, r):
            q = i[0]
            offset = 13 + FloorDiv(q, 6) + 4 * ModularIndexing(q, 1, 6)
            value = ops.rand(ops.load_seed("seeds", 1), ops.value_expr(offset, torch.int32))
            return ops.store("out", q, value)

        body, roots, _, _, plans = self.prepare(self.node("rng", (24,), fn=fn))
        self.assertEqual(body.sizes, ((4, 6), ()))
        row, col = body.iter_vars
        [counter] = body.memory_usage[MemoryUsageType.INDEX_EXPR]
        self.assertEqual(body.indexing_exprs[counter.index_name], 13 + row + 4 * col)
        seed = next(plan for plan in plans if plan.key.kind == "load_seed")
        self.assertEqual(planned_load(seed, roots, torch.tensor([17, 23])).item(), 23)

    def test_rand_tensor_seed_and_runtime_offset_keep_scalar_loads(self):
        def fn(i, r):
            seed = ops.to_dtype(ops.load("seed", sympy.S.Zero), torch.int32)
            offset = ops.to_dtype(ops.load("offset", sympy.S.Zero), torch.int32)
            counter = ops.add(ops.index_expr(i[0], torch.int32), offset)
            return ops.store("out", i[0], ops.rand(seed, counter))

        _, _, layout, _, plans = self.prepare(self.node("rng", (8,), fn=fn))
        axes = {plan.key.buffer: plan.pointer_axes for plan in plans}
        self.assertEqual(axes, {"seed": (), "offset": (), "out": layout.axes})

    def test_residual_and_signed_strides_retain_exact_addresses(self):
        def fn(i, r):
            return ops.store(
                "out", 4 * i[0] + i[1], ops.load("input", FloorDiv(i[0] * i[1], 2) + 3)
            )

        _, roots, _, _, plans = self.prepare(self.node("nonlinear", (3, 4), fn=fn))
        a = next(a for a in plans if a.key.kind == "load")
        self.assertEqual(a.pointer_axes, ("s:0", "s:1"))
        p = a
        actual = planned_load(p, roots, torch.arange(20))
        expected = torch.tensor([[i * j // 2 + 3 for j in range(4)] for i in range(3)])
        torch.testing.assert_close(actual, expected)

        def reverse(i, r):
            return ops.store("out", i[0], ops.load("input", 7 - i[0]))

        _, roots, _, _, plans = self.prepare(self.node("reverse", (8,), fn=reverse))
        a = next(a for a in plans if a.key.kind == "load")
        self.assertEqual(sympy.diff(a.key.address, roots[0].index), -1)
        torch.testing.assert_close(
            planned_load(a, roots, torch.arange(8)),
            torch.arange(8).flip(0),
        )

    def test_access_lookup_is_semantic_and_independent_of_cse_call_count(self):
        def fn(i, r):
            return ops.store(
                "out", i[0], ops.add(ops.load("input", i[0]), ops.load("input", i[0]))
            )

        _, roots, _, facts, plans = self.prepare(self.node("duplicates", (4,), fn=fn))
        loads = [f for f in facts if f.key.kind == "load"]
        self.assertEqual(len(loads), 2)
        self.assertNotEqual(loads[0].site, loads[1].site)
        self.assertEqual(loads[0].key, loads[1].key)
        bound_loads = [a for a in plans if a.key.kind == "load"]
        matched = match_access(tuple(reversed(plans)), bound_loads[1].key)
        self.assertEqual(matched.key, bound_loads[0].key)
        self.assertEqual(
            match_access((matched, matched), matched.key), matched
        )
        with self.assertRaises(CannotPlanAccess):
            match_access(
                plans, dataclasses.replace(matched.key, region_id=99)
            )

    def test_dtype_mode_node_and_region_are_part_of_the_key(self):
        _, roots, _, _, plans = self.matrix()
        key = plans[0].key
        self.assertEqual(
            len(
                {
                    key,
                    dataclasses.replace(key, dtype="torch.int32"),
                    dataclasses.replace(key, mode="atomic_add"),
                    dataclasses.replace(key, node_name="other"),
                    dataclasses.replace(key, region_id=10),
                }
            ),
            5,
        )

    def test_bound_key_uses_root_coordinates_for_address_scope_and_bound(self):
        def fn(i, r):
            index = ops.indirect_indexing(ops.load("indices", 0), i[0] + 2)
            value = ops.masked(
                ops.lt(ops.index_expr(i[0], torch.int32), ops.constant(3, torch.int32)),
                lambda: ops.load("input", index),
                -7.0,
            )
            return ops.store("out", i[0], value)

        body, roots, _, _, plans = self.prepare(self.node("bound_key", (6,), fn=fn))
        old_vars, root_vars = set(body.var_ranges), {r.index for r in roots}
        for analysis in plans:
            self.assertFalse(analysis.key.address.free_symbols & old_vars)
            for scope in analysis.key.masks:
                self.assertLessEqual(set(scope.predicate.coordinates), root_vars)
            for indirect in analysis.key.indirect:
                self.assertFalse(indirect.size.free_symbols & old_vars)
                self.assertLessEqual(set(indirect.source.coordinates), root_vars)

    def test_boundary_table_memory_access_is_not_silently_omitted(self):
        def fn(i, r):
            value = ops.bucketize(
                ops.load("input", i[0]),
                ("boundaries", sympy.Integer(8), sympy.Integer(0), sympy.Integer(1)),
                None,
                torch.int64,
                False,
            )
            return ops.store("out", i[0], value)

        with self.assertRaisesRegex(CannotPlanAccess, "boundary-table"):
            self.prepare(self.node("bucket", (4,), fn=fn))

    def test_wrong_equal_extent_root_binding_is_rejected(self):
        node = self.node("out", (2, 2))
        body, roots, layout, _, _ = self.prepare(node)
        wrong = tuple(zip(body.var_ranges, reversed([r.axis_id for r in roots])))
        with self.assertRaisesRegex(CannotPlanAccess, "axis order"):
            IndexAnalysis(body.var_ranges, wrong, roots, layout, self.sizevars)

    def test_pointer_axis_order_follows_value_layout_for_all_strides(self):
        def fn(i, _):
            x, y = i
            a = ops.load("transposed", x + 3 * y)
            b = ops.load("nonlinear", x * y + y)
            return ops.store("out", 3 * x + y, ops.add(a, b))

        _, _, layout, _, plans = self.prepare(self.node("out", (3, 3), fn=fn))
        axes = {plan.key.buffer: plan.pointer_axes for plan in plans}
        self.assertEqual(axes["transposed"], layout.axes)
        self.assertEqual(axes["nonlinear"], layout.axes)
        self.assertEqual(axes["out"], layout.axes)

    def test_readonly_analysis_avoids_kernel_and_hint_queries(self):
        class Forbidden:
            def __getattribute__(self, name):
                raise AssertionError(name)

        with (
            V.set_kernel_handler(Forbidden()),
            mock.patch.object(
                self.sizevars, "stride_hints", side_effect=AssertionError("hint")
            ),
        ):
            self.matrix()


class TestAccessPlanNPU(unittest.TestCase):
    setUp = TestAccessPlans.setUp
    node = TestAccessPlans.node
    plan = TestAccessPlans.plan
    prepare = TestAccessPlans.prepare
    matrix = TestAccessPlans.matrix

    def test_actual_tensor_pointer_and_value_layouts_on_npu(self):
        _, roots, _, _, plans = self.matrix()
        loads = {a.key.buffer: a for a in plans if a.key.kind == "load"}
        p = torch.arange(12, device="npu", dtype=torch.float32)
        q = torch.arange(12, device="npu", dtype=torch.float32) * 10
        bias = torch.arange(3, device="npu", dtype=torch.float32) * 100
        result = sum(
            planned_load(
                loads[n],
                roots,
                buf,
                device="npu",
            )
            for n, buf in (("p", p), ("q", q), ("bias", bias))
        )
        torch.testing.assert_close(
            result, p.reshape(3, 4) + q.reshape(4, 3).t() + bias[:, None]
        )


if __name__ == "__main__":
    unittest.main()
