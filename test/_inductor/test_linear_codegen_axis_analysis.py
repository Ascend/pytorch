import contextlib
import dataclasses
import itertools
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
)
from torch._inductor.loop_body import LoopBody
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V, ops
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges

from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import CoordinatePlan
from test_nolinear_fallback_fusion import _Node


class TestExpressionLinearization(unittest.TestCase):
    def setUp(self):
        self.sizevars = SizeVarAllocator()
        self.analyzer = NPUAxisAnalyzer(self.sizevars)
        self.i, self.j = sympy.symbols("i j", integer=True, nonnegative=True)

    def test_store_alignment_uses_python_integer_divisor(self):
        # SplitTiling passes get_aligned_numel(dtype) as a Python int.
        self.assertTrue(self.analyzer._divisible(8 * self.i, 8))
        self.assertFalse(self.analyzer._divisible(8 * self.i + 1, 8))

    def test_aliases_follow_replaced_equality(self):
        env = self.sizevars.shape_env
        for extent in (3, 5):
            with mock.patch.object(env, "get_axioms", return_value=(sympy.Eq(self.i, extent),)):
                result = self.analyzer.analyze_expression(self.i + self.j, {self.j: 8})
                self.assertEqual(result.rewritten, extent + self.j)

    def test_floor_division_eliminates_proven_remainder(self):
        i, j = self.i, self.j
        result = self.analyzer.analyze_expression(FloorDiv(6 * i + j, 6), {i: 4, j: 6})
        self.assertEqual(result.rewritten, i)
        self.assertEqual(result.residual, ())
        for a, b in itertools.product(range(4), range(6)):
            self.assertEqual(int(result.rewritten.subs({i: a, j: b})), (6 * a + b) // 6)

    def test_floor_division_does_not_distribute_across_carry(self):
        i, j = self.i, self.j
        expr = FloorDiv(3 * i + 3 * j, 4)
        result = self.analyzer.analyze_expression(expr, {i: 2, j: 2})
        self.assertEqual(result.rewritten, expr)
        self.assertIn(expr, result.residual)
        self.assertEqual(int(result.rewritten.subs({i: 1, j: 1})), 1)
        self.assertEqual((3 // 4) + (3 // 4), 0)

    def test_remainder_bound_is_checked_again_when_domain_changes(self):
        i, j = self.i, self.j
        expr = FloorDiv(6 * i + j, 6)
        self.assertEqual(
            self.analyzer.analyze_expression(expr, {i: 4, j: 6}).rewritten, i
        )
        result = self.analyzer.analyze_expression(expr, {i: 4, j: 7})
        self.assertEqual(result.rewritten, expr)
        self.assertEqual(int(result.rewritten.subs({i: 0, j: 6})), 1)

    def test_integer_coefficient_remainders_can_be_proven_without_carry(self):
        i, j = self.i, self.j
        result = self.analyzer.analyze_expression(
            FloorDiv(5 * i + 4 * j, 2), {i: 2, j: 5}
        )
        self.assertEqual(result.rewritten, 2 * i + 2 * j)
        for a, b in itertools.product(range(2), range(5)):
            self.assertEqual(
                int(result.rewritten.subs({i: a, j: b})), (5 * a + 4 * b) // 2
            )

    def test_modular_indexing_honors_nonunit_divisor(self):
        a, b, c = sympy.symbols("a b c", integer=True, nonnegative=True)
        expr = ModularIndexing(6 * a + 2 * b + c, 2, 3)
        result = self.analyzer.analyze_expression(expr, {a: 4, b: 3, c: 2})
        self.assertEqual(result.rewritten, b)
        for x, y, z in itertools.product(range(4), range(3), range(2)):
            self.assertEqual(
                int(result.rewritten.subs({a: x, b: y, c: z})),
                ((6 * x + 2 * y + z) // 2) % 3,
            )

    def test_symbolic_radix_uses_positivity_and_domain(self):
        i, j = self.i, self.j
        a, b = sympy.symbols("A B", integer=True, positive=True)
        for expr, expected in (
            (FloorDiv(b * i + j, b), i),
            (ModularIndexing(b * i + j, 1, b), j),
        ):
            result = self.analyzer.analyze_expression(expr, {i: a, j: b})
            self.assertEqual(result.rewritten, expected)

    def test_unknown_or_negative_divisor_retains_expression(self):
        d = sympy.Symbol("d", integer=True)
        for divisor in (d, sympy.Integer(-4)):
            expr = FloorDiv(3 * self.i + self.j, divisor)
            self.assertEqual(
                self.analyzer.analyze_expression(
                    expr, {self.i: 2, self.j: 2}
                ).rewritten,
                expr,
            )

    def test_negative_coefficient_uses_floor_not_truncation(self):
        i, j = self.i, self.j
        expr = FloorDiv(-5 * i + 4 * j, 2)
        result = self.analyzer.analyze_expression(expr, {i: 2, j: 3})
        self.assertEqual(result.rewritten, -3 * i + 2 * j)
        for a, b in itertools.product(range(2), range(3)):
            self.assertEqual(
                int(result.rewritten.subs({i: a, j: b})), (-5 * a + 4 * b) // 2
            )

    def test_nonlinear_residual_is_not_treated_as_affine(self):
        expr = FloorDiv(self.i * self.j, 3)
        result = self.analyzer.analyze_expression(expr, {self.i: 4, self.j: 4})
        self.assertEqual(result.rewritten, expr)
        self.assertEqual(result.residual, (expr,))

    def test_nested_expression_rewrites_children(self):
        i, j = self.i, self.j
        expr = 7 * FloorDiv(6 * i + j, 6) + ModularIndexing(6 * i + j, 1, 6)
        self.assertEqual(
            self.analyzer.analyze_expression(expr, {i: 4, j: 6}).rewritten, 7 * i + j
        )

    def test_exhaustive_affine_floor_and_mod_oracle(self):
        i, j = self.i, self.j
        for ci, cj, divisor in itertools.product(
            (-5, -1, 1, 3, 5), (-2, 1, 4), (2, 3, 4)
        ):
            base = ci * i + cj * j + 1
            for expr, fn in (
                (FloorDiv(base, divisor), lambda x: x // divisor),
                (ModularIndexing(base, divisor, 3), lambda x: (x // divisor) % 3),
            ):
                result = self.analyzer.analyze_expression(expr, {i: 3, j: 4})
                for a, b in itertools.product(range(3), range(4)):
                    self.assertEqual(
                        int(result.rewritten.subs({i: a, j: b})),
                        fn(ci * a + cj * b + 1),
                        (expr, result, a, b),
                    )


class TestCoordinateLinearization(unittest.TestCase):
    def setUp(self):
        self.sizevars = SizeVarAllocator()
        self.analyzer = NPUAxisAnalyzer(self.sizevars)
        self.graph = SimpleNamespace(
            sizevars=self.sizevars, get_dtype=lambda _: torch.float32
        )
        self.exit_stack = contextlib.ExitStack()
        self.addCleanup(self.exit_stack.close)
        self.exit_stack.enter_context(V.set_graph_handler(self.graph))

    def node(self, name, space, reduction=(), access=None, fn=None, mode=None):
        space, reduction = (
            tuple(map(sympy.sympify, space)),
            tuple(map(sympy.sympify, reduction)),
        )
        node = _Node(
            SimpleNamespace(), name, (space, reduction), reduction=bool(reduction)
        )
        variables = sympy.symbols(
            f"{name}_i:{len(space) + len(reduction)}", integer=True, nonnegative=True
        )
        i, r = variables[: len(space)], variables[len(space) :]
        if fn is None:

            def fn(index, rindex):
                all_vars = (*index, *rindex)
                sizes = space + reduction
                linear = sum(
                    var * math.prod(sizes[k + 1 :]) for k, var in enumerate(all_vars)
                )
                value = ops.load("input", access(index, rindex) if access else linear)
                if reduction:
                    value = ops.reduction(torch.float32, torch.float32, "sum", value)
                    output = sum(
                        var * math.prod(space[k + 1 :]) for k, var in enumerate(index)
                    )
                    return ops.store_reduction(name, output, value)
                return ops.store(name, linear, value, mode=mode)

        with config.patch({"constant_and_index_propagation": False}):
            node._body = LoopBody(
                fn, (i, r), dict(zip(variables, space + reduction)), i, r
            )
        return node

    def plan(self, schedule):
        result = self.analyzer.build_best_plan(schedule)
        self.assertIsInstance(result, CoordinatePlan, result)
        hash(result)
        return result

    def check_all_indices(self, node, mapping, shape_values=None):
        shape_values = shape_values or {}
        new_sizes = mapping.new_ranges[0] + mapping.new_ranges[1]
        old_sizes = node._sizes[0] + node._sizes[1]
        new_vars = mapping.new_iter_vars + mapping.new_reduce_vars
        covered = set()
        for point in itertools.product(
            *(range(int(s.subs(shape_values))) for s in new_sizes)
        ):
            bindings = {**shape_values, **dict(zip(new_vars, point))}
            old_point = tuple(int(expr.subs(bindings)) for expr in mapping.old_indices)
            covered.add(old_point)
            old_bindings = {
                **shape_values,
                **dict(zip(node._body.var_ranges, old_point)),
            }
            for name, result in mapping.indexing:
                self.assertEqual(result.original, node._body.indexing_exprs[name])
                self.assertEqual(
                    result.rewritten.subs(bindings), result.original.subs(old_bindings)
                )
        expected = set(
            itertools.product(*(range(int(s.subs(shape_values))) for s in old_sizes))
        )
        self.assertEqual(covered, expected)
        self.assertEqual(
            math.prod(int(s.subs(shape_values)) for s in new_sizes), len(covered)
        )

    def test_pad_view_symbolic_projection(self):
        s = sympy.Symbol("s", integer=True, positive=True)
        node = self.node(
            "out", (s, s + 1),
            access=lambda i, r: ModularIndexing(i[0] + i[1], 1, s),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((s, s + 1), ()))
        self.assertFalse(any(d.stage == "layout_budget" for d in plan.diagnostics))
        for size in (2, 3, 8):
            self.check_all_indices(node, plan.node_maps[0], {s: size})

    def test_symbolic_cut_with_partial_last_block(self):
        s = sympy.Symbol("s", integer=True, positive=True)
        node = self.node(
            "out", (s**2 + s - 1,),
            access=lambda i, r: FloorDiv(i[0], s + 1),
        )
        plan = self.plan([node])
        self.assertEqual(plan.mode, "identity")
        self.assertFalse(any(d.stage == "layout_budget" for d in plan.diagnostics))
        self.check_all_indices(node, plan.node_maps[0], {s: 4})

    def test_quotient_and_remainder_produce_actual_linear_access(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: 10 * FloorDiv(i[0], 6) + ModularIndexing(i[0], 1, 6),
        )
        plan = self.plan([node])
        (m,) = plan.node_maps
        self.assertEqual(plan.mode, "linearized")
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        a, b = m.new_iter_vars
        self.assertEqual(m.old_indices, (6 * a + b,))
        self.assertEqual([x.rewritten for _, x in m.indexing], [10 * a + b, 6 * a + b])
        self.assertTrue(all(not x.residual for _, x in m.indexing))
        self.check_all_indices(node, m)

    def test_partial_projection_keeps_unobserved_axis_and_all_stores(self):
        node = self.node("out", (24,), access=lambda i, r: ModularIndexing(i[0], 1, 6))
        (m,) = self.plan([node]).node_maps
        a, b = m.new_iter_vars
        self.assertEqual(m.new_ranges, ((4, 6), ()))
        self.assertEqual([x.rewritten for _, x in m.indexing], [b, 6 * a + b])
        self.check_all_indices(node, m)

    def test_quotient_only_also_keeps_remainder_domain(self):
        node = self.node("out", (24,), access=lambda i, r: FloorDiv(i[0], 6))
        (m,) = self.plan([node]).node_maps
        self.assertEqual(m.new_ranges, ((4, 6), ()))
        self.assertEqual(m.indexing[0][1].rewritten, m.new_iter_vars[0])
        self.check_all_indices(node, m)

    def test_nonunit_modular_divisor_generates_three_axes(self):
        node = self.node("out", (24,), access=lambda i, r: ModularIndexing(i[0], 2, 3))
        (m,) = self.plan([node]).node_maps
        self.assertEqual(m.new_ranges, ((4, 3, 2), ()))
        self.assertEqual(m.indexing[0][1].rewritten, m.new_iter_vars[1])
        self.check_all_indices(node, m)

    def test_nondivisible_domain_keeps_identity_and_residual(self):
        node = self.node("out", (25,), access=lambda i, r: ModularIndexing(i[0], 1, 6))
        p = self.plan([node])
        (m,) = p.node_maps
        self.assertEqual(p.mode, "identity")
        self.assertEqual(m.new_ranges, ((25,), ()))
        self.assertTrue(m.indexing[0][1].residual)
        self.check_all_indices(node, m)

    def test_second_projection_can_remain_residual(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 6) + ModularIndexing(i[0], 1, 8)
            ),
        )
        (m,) = self.plan([node]).node_maps
        self.assertEqual(m.new_ranges, ((3, 8), ()))
        self.assertTrue(m.indexing[0][1].residual)
        self.check_all_indices(node, m)

    def test_symbolic_exact_split_without_guards(self):
        a, b = sympy.symbols("A B", integer=True, positive=True)
        node = self.node(
            "out", (a * b,), access=lambda i, r: ModularIndexing(i[0], 1, b)
        )
        before = list(self.sizevars.shape_env.guards)
        (m,) = self.plan([node]).node_maps
        self.assertEqual(m.new_ranges, ((a, b), ()))
        self.assertEqual(m.indexing[0][1].rewritten, m.new_iter_vars[1])
        for x, y in ((1, 1), (2, 3), (3, 5)):
            self.check_all_indices(node, m, {a: x, b: y})
        self.assertEqual(self.sizevars.shape_env.guards, before)

    def test_shape_hint_does_not_license_nonproven_split(self):
        n = sympy.Symbol("n", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[n] = sympy.Integer(32)
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, 16))
        with mock.patch.object(
            self.sizevars, "optimization_hint", side_effect=AssertionError("hint")
        ):
            p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((n,), ()))
        self.assertEqual(p.mode, "identity")
        self.check_all_indices(node, p.node_maps[0], {n: 33})

    def test_flattened_producer_main_and_post_share_new_coordinates(self):
        producer = self.node("producer", (150,))
        main = self.node(
            "main",
            (10,),
            (15,),
            access=lambda i, r: (
                20 * i[0] + 7 * FloorDiv(r[0], 5) + ModularIndexing(r[0], 1, 5)
            ),
        )
        post = self.node("post", (10,))
        p = self.plan([producer, main, DisableReduction, post, EnableReduction])
        self.assertEqual(p.kernel_ranges, ((10,), (3, 5)))
        a, m, z = p.node_maps
        (u,) = m.new_iter_vars
        v, w = m.new_reduce_vars
        self.assertEqual(a.new_iter_vars, (u, v, w))
        self.assertEqual(a.new_reduce_vars, ())
        self.assertEqual(a.old_indices, (15 * u + 5 * v + w,))
        self.assertEqual(m.old_indices, (u, 5 * v + w))
        self.assertEqual(z.old_indices, (u,))
        self.assertEqual([x.region_id for x in p.node_maps], [0, 0, 1])
        for node, mapping in zip((producer, main, post), p.node_maps):
            self.check_all_indices(node, mapping)

    def test_same_ranges_different_accesses_use_same_binding(self):
        a = self.node("a", (4, 6), access=lambda i, r: 6 * i[0] + i[1])
        b = self.node("b", (4, 6), access=lambda i, r: i[0] + 4 * i[1])
        ma, mb = self.plan([a, b]).node_maps
        self.assertEqual(ma.new_iter_vars, mb.new_iter_vars)
        self.assertNotEqual(ma.indexing[0][1].rewritten, mb.indexing[0][1].rewritten)
        self.check_all_indices(a, ma)
        self.check_all_indices(b, mb)

    def test_ordered_domain_reshape_is_explicit(self):
        a = self.node("a", (24,))
        b = self.node("b", (4, 6), access=lambda i, r: 10 * i[0] + i[1])
        plan = self.plan([a, b])
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        for node, mapping in zip((a, b), plan.node_maps):
            self.check_all_indices(node, mapping)

    def test_address_stride_does_not_invent_axis_factor(self):
        node = self.node("out", (24,), access=lambda i, r: 10 * i[0])
        p = self.plan([node])
        self.assertEqual(p.mode, "identity")
        self.assertEqual(p.kernel_ranges, ((24,), ()))

    def test_multiple_axes_split_independently(self):
        node = self.node(
            "out",
            (12, 10),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 3) + ModularIndexing(i[1], 1, 5)
            ),
        )
        p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((4, 3, 2, 5), ()))
        self.check_all_indices(node, p.node_maps[0])

    def test_scalar_and_singleton_domains_are_preserved(self):
        for space, reduction in (((), ()), ((1, 1), ())):
            node = self.node(
                "out", space, reduction, fn=lambda i, r: ops.constant(1, torch.float32)
            )
            p = self.plan([node])
            self.assertEqual(p.kernel_ranges, node._sizes)
            self.assertEqual(p.mode, "identity")
            self.check_all_indices(node, p.node_maps[0])

    def test_real_body_and_shape_state_remain_unchanged(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: ModularIndexing(i[0], 1, 6),
            mode="atomic_add",
        )
        body = node._body
        env = self.sizevars.shape_env
        before = (
            dict(body.indexing_exprs),
            str(body.root_block.graph),
            dict(body.op_counts),
            {k: list(v) for k, v in body.memory_usage.items()},
            [dict(n.meta) for n in body.root_block.graph.nodes],
            list(env.guards),
            dict(env.replacements),
            dict(env.var_to_range),
            dict(env.deferred_runtime_asserts),
        )
        with mock.patch.object(
            self.sizevars, "evaluate_expr", side_effect=AssertionError("guard")
        ):
            self.check_all_indices(node, self.plan([node]).node_maps[0])
        self.assertIs(node._body, body)
        self.assertIsNone(body.indexing)
        after = (
            dict(body.indexing_exprs),
            str(body.root_block.graph),
            dict(body.op_counts),
            {k: list(v) for k, v in body.memory_usage.items()},
            [dict(n.meta) for n in body.root_block.graph.nodes],
            list(env.guards),
            dict(env.replacements),
            dict(env.var_to_range),
            dict(env.deferred_runtime_asserts),
        )
        self.assertEqual(before, after)

    def test_indirect_binding_retains_runtime_value_and_bound(self):
        def indirect(i, r):
            index = ops.indirect_indexing(ops.load("indices", i[0]), 24)
            return ops.load("input", index)

        node = self.node("indirect", (24,), fn=indirect)
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, CoordinatePlan)
        (binding,) = result.node_maps[0].indirect_bindings
        self.assertEqual(binding.size.rewritten, 24)
        self.assertIn(binding.symbol, node._body.indirect_vars)
        self.assertIsNone(node._body.indexing)

    def test_argreduce_preserves_reduction_operation_and_order(self):
        node = self.node(
            "argmax",
            (2,),
            (4,),
            fn=lambda i, r: ops.reduction(
                torch.int64, torch.float32, "argmax", ops.load("input", 4 * i[0] + r[0])
            ),
        )
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, CoordinatePlan)
        self.assertEqual(
            result.node_maps[0].old_indices[1:],
            result.node_maps[0].new_reduce_vars,
        )
        self.assertTrue(
            any(
                kind == "reduction:argmax" for _, kind in result.node_maps[0].operations
            )
        )

    def test_plan_is_immutable_and_repeatable_without_input_snapshot(self):
        node = self.node("out", (24,), access=lambda i, r: ModularIndexing(i[0], 1, 6))
        plan = self.plan([node])
        self.assertEqual(plan, self.plan([node]))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.mode = "other"
        saved = plan.node_maps[0].indexing
        node._body.indexing_exprs["extra"] = sympy.Integer(9)
        self.assertEqual(plan.node_maps[0].indexing, saved)
        self.assertNotEqual(plan, self.plan([node]))

    def test_symbolic_range_facts_are_used(self):
        n = sympy.Symbol("n", integer=True)
        self.sizevars.shape_env.var_to_range[n] = ValueRanges(2, 64)
        node = self.node(
            "out", (4 * n,), access=lambda i, r: ModularIndexing(i[0], 1, n)
        )
        p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((4, n), ()))
        self.assertEqual(self.sizevars.shape_env.guards, [])

    def test_value_arithmetic_does_not_need_an_analyzer_whitelist(self):
        def fn(i, r):
            value = ops.erfinv(ops.load("input", ModularIndexing(i[0], 1, 6)))
            return ops.store("out", i[0], value)

        node = self.node("out", (24,), fn=fn)
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_consecutive_reductions_keep_region_boundaries(self):
        a = self.node("a", (2,), (12,), access=lambda i, r: ModularIndexing(r[0], 1, 3))
        b = self.node("b", (2,), (12,))
        plan = self.plan([a, DisableReduction, EnableReduction, b])
        self.assertEqual([m.region_id for m in plan.node_maps], [0, 2])
        self.assertEqual(
            plan.node_maps[0].new_reduce_vars, plan.node_maps[1].new_reduce_vars
        )
        for node, mapping in zip((a, b), plan.node_maps):
            self.check_all_indices(node, mapping)

    def test_bound_body_violates_precondition_without_mutating_binding(self):
        node = self.node("out", (24,))
        binding = dict(node._body.indexing_exprs)
        node._body.indexing = binding
        with self.assertRaises(AssertionError):
            self.analyzer.build_best_plan([node])
        self.assertIs(node._body.indexing, binding)

    def test_masked_scan_and_random_have_semantic_operation_sites(self):
        def masked(i, r):
            return ops.masked(
                ops.lt(ops.index_expr(i[0], torch.int32), ops.constant(2, torch.int32)),
                lambda: ops.load("input", i[0]),
                0,
            )

        def scan(i, r):
            return ops.scan(
                (torch.float32,),
                lambda a, b: (ops.add(a[0], b[0]),),
                (ops.load("input", r[0]),),
            )

        def random(i, r):
            return ops.rand(
                ops.constant(1, torch.int64), ops.index_expr(i[0], torch.int32)
            )

        for name, fn in (("masked", masked), ("scan", scan), ("rand", random)):
            with self.subTest(name=name):
                node = (
                    self.node(name, (), (4,), fn=fn)
                    if name == "scan"
                    else self.node(name, (4,), fn=fn)
                )
                result = self.analyzer.build_best_plan([node])
                self.assertIsInstance(result, CoordinatePlan)
                self.assertTrue(
                    any(kind == name for _, kind in result.node_maps[0].operations)
                )


if __name__ == "__main__":
    unittest.main()
