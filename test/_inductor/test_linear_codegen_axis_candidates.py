"""Independent domain/address oracles for the finite coordinate candidate family."""

import unittest
from unittest import mock

import sympy
import torch
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import ops
from torch.utils._sympy.functions import FloorDiv, Mod, ModularIndexing, PythonMod
from torch.utils._sympy.value_ranges import ValueRanges

from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import (
    AnalysisDiagnostic,
)
import test_linear_codegen_axis_analysis as axis_tests


class TestAxisCandidates(unittest.TestCase):
    # Reuse real LoopBody fixtures and full-domain oracles without duplicating
    # the parent suite's test methods through TestCase inheritance.
    setUp = axis_tests.TestCoordinateLinearization.setUp
    node = axis_tests.TestCoordinateLinearization.node
    plan = axis_tests.TestCoordinateLinearization.plan
    check_all_indices = axis_tests.TestCoordinateLinearization.check_all_indices

    def test_incomparable_radices_prefer_larger_inner_axis_on_tie(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 6) + ModularIndexing(i[0], 1, 8)
            ),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((3, 8), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_lower_projection_cost_precedes_larger_inner_axis(self):
        node = self.node(
            "out",
            (24,),
            access=lambda indices, _: (
                ModularIndexing(indices[0], 1, 6)
                + ModularIndexing(indices[0], 1, 8)
                + FloorDiv(indices[0], 6)
            ),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_divisibility_chain_combines_all_observed_boundaries(self):
        node = self.node(
            "out",
            (48,),
            access=lambda i, r: (
                FloorDiv(i[0], 12) + FloorDiv(i[0], 6) + ModularIndexing(i[0], 1, 3)
            ),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((4, 2, 2, 3), ()))
        self.assertFalse(plan.node_maps[0].indexing[0][1].residual)
        self.check_all_indices(node, plan.node_maps[0])

    def test_nondivisible_outer_modulus_can_still_eliminate_inner_division(self):
        node = self.node("out", (24,), access=lambda i, r: ModularIndexing(i[0], 4, 5))
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((6, 4), ()))
        a, _ = plan.node_maps[0].new_iter_vars
        self.assertEqual(
            plan.node_maps[0].indexing[0][1].rewritten, ModularIndexing(a, 1, 5)
        )
        self.check_all_indices(node, plan.node_maps[0])

    def test_value_only_projection_does_not_trigger_axis_search(self):
        def fn(indices, _):
            coordinate = indices[0]
            value = ops.value_expr(FloorDiv(coordinate, 6), torch.int64)
            return ops.store("out", coordinate, value)

        node = self.node("out", (24,), fn=fn)
        plan = self.plan([node])
        self.assertTrue(plan.reuse_original_bodies)
        self.assertEqual(plan.kernel_ranges, ((24,), ()))
        self.assertTrue(
            any(result.residual for _, result in plan.node_maps[0].indexing)
        )

    def test_value_only_projection_does_not_rank_address_candidates(self):
        def fn(indices, _):
            coordinate = indices[0]
            shared = ModularIndexing(coordinate, 1, 6)
            address = ops.load("input", shared)
            competing = ops.load("other", ModularIndexing(coordinate, 1, 8))
            value = ops.index_expr(shared, torch.int64)
            quotient = ops.index_expr(FloorDiv(coordinate, 6), torch.int64)
            result = ops.add(ops.add(address, competing), ops.add(value, quotient))
            return ops.store("out", coordinate, result)

        node = self.node("out", (24,), fn=fn)
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((3, 8), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_indirect_address_producer_in_masked_block_can_trigger_split(self):
        def fn(indices, _):
            coordinate = indices[0]
            predicate = ops.lt(
                ops.index_expr(coordinate, torch.int64), ops.constant(12, torch.int64)
            )
            value = ops.masked(
                predicate,
                lambda: ops.index_expr(FloorDiv(coordinate, 6), torch.int64),
                0,
            )
            address = ops.indirect_indexing(value, 4)
            return ops.store("out", coordinate, ops.load("input", address))

        node = self.node("out", (24,), fn=fn)
        plan = self.plan([node])
        self.assertFalse(plan.reuse_original_bodies)
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))

    def test_affine_coefficient_proposes_a_smaller_radix(self):
        # The negative base prevents the community capture's nonnegative-only
        # simplifier from removing j before our own coefficient analysis runs.
        node = self.node(
            "out", (12, 2), access=lambda i, r: FloorDiv(-3 * i[0] + i[1], 6)
        )
        plan = self.plan([node])
        self.assertFalse(plan.node_maps[0].indexing[0][1].residual)
        self.check_all_indices(node, plan.node_maps[0])

    def test_merge_then_split_exposes_projection_across_original_axes(self):
        node = self.node(
            "out", (2, 3), access=lambda i, r: ModularIndexing(3 * i[0] + i[1], 1, 2)
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((3, 2), ()))
        self.assertEqual(
            plan.node_maps[0].indexing[0][1].rewritten,
            plan.node_maps[0].new_iter_vars[1],
        )
        self.check_all_indices(node, plan.node_maps[0])

    def test_no_gain_keeps_original_axis_structure_first(self):
        node = self.node("out", (2, 3, 4))
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((2, 3, 4), ()))
        self.assertEqual(plan.mode, "identity")
        self.check_all_indices(node, plan.node_maps[0])

    def test_multiaxis_choices_are_combined_and_deduplicated(self):
        node = self.node(
            "out",
            (6, 10),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 3) + ModularIndexing(i[1], 1, 5)
            ),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((2, 3, 2, 5), ()))
        self.assertFalse(plan.node_maps[0].indexing[0][1].residual)
        self.check_all_indices(node, plan.node_maps[0])

    def test_selected_layout_preserves_reduction_fibers_and_post_regions(self):
        producer = self.node("producer", (48,))
        main = self.node(
            "main",
            (2,),
            (24,),
            access=lambda i, r: (
                ModularIndexing(r[0], 1, 6) + ModularIndexing(r[0], 1, 8)
            ),
        )
        post = self.node("post", (2,))
        schedule = [producer, main, DisableReduction, post, EnableReduction]
        p = self.plan(schedule)
        self.assertEqual(p.kernel_ranges, ((2,), (3, 8)))
        pm, rm, zm = p.node_maps
        self.assertEqual(pm.new_reduce_vars, ())
        self.assertEqual(zm.new_reduce_vars, ())
        self.assertEqual(zm.region_id, 1)
        self.assertFalse(
            rm.old_indices[0].free_symbols.intersection(rm.new_reduce_vars)
        )
        for node, mapping in zip((producer, main, post), p.node_maps):
            self.check_all_indices(node, mapping)

    def test_symbolic_cut_order_does_not_depend_on_symbol_names(self):
        a, b, c = sympy.symbols("Z A Y", integer=True, positive=True)
        node = self.node(
            "out",
            (a * b * c,),
            access=lambda i, r: FloorDiv(i[0], b * c) + ModularIndexing(i[0], 1, c),
        )
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((a, b, c), ()))
        for values in ({a: 2, b: 3, c: 2}, {a: 1, b: 1, c: 1}):
            self.check_all_indices(node, plan.node_maps[0], values)
        self.assertEqual(self.sizevars.shape_env.guards, [])

    def test_unexpected_analysis_error_is_not_an_identity_fallback(self):
        node = self.node("out", (24,))
        with mock.patch.object(
            self.analyzer, "_finish_plan", side_effect=RuntimeError("broken invariant")
        ):
            with self.assertRaisesRegex(RuntimeError, "broken invariant"):
                self.analyzer.build_best_plan([node])

    def test_enumeration_collects_originals_once_and_leaves_them_unchanged(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 6) + ModularIndexing(i[0], 1, 8)
            ),
        )
        body = node._body
        env = self.sizevars.shape_env
        before = (
            dict(body.indexing_exprs),
            str(body.root_block.graph),
            dict(body.var_ranges),
            list(env.guards),
            dict(env.replacements),
            dict(env.var_to_range),
        )
        with mock.patch.object(
            self.analyzer,
            "_collect_node_domains",
            wraps=self.analyzer._collect_node_domains,
        ) as collect:
            self.plan([node])
        collect.assert_called_once()
        self.assertEqual(
            before,
            (
                dict(body.indexing_exprs),
                str(body.root_block.graph),
                dict(body.var_ranges),
                list(env.guards),
                dict(env.replacements),
                dict(env.var_to_range),
            ),
        )
        self.assertIsNone(body.indexing)


class TestCoordinatePlanSelection(unittest.TestCase):
    setUp = axis_tests.TestCoordinateLinearization.setUp
    node = axis_tests.TestCoordinateLinearization.node
    check_all_indices = axis_tests.TestCoordinateLinearization.check_all_indices
    plan = axis_tests.TestCoordinateLinearization.plan

    def test_rank_limit_selects_best_feasible_layout_before_finalization(self):
        node = self.node("out", (6, 10), access=lambda coords, _: (
            ModularIndexing(coords[0], 1, 3) + ModularIndexing(coords[1], 1, 5)
        ))
        for limit, shape, remaining in (
            (6, (2, 3, 2, 5), 0),
            (3, (2, 3, 10), 1),
            (2, (6, 10), 2),
        ):
            with self.subTest(limit=limit):
                plan = self.analyzer.build_best_plan([node], root_limits=(limit, 2))
                self.assertEqual(plan.kernel_ranges, (shape, ()))
                (mapping,) = plan.node_maps
                self.assertEqual(sum(len(expr.residual) for _, expr in mapping.indexing), remaining)
                self.check_all_indices(node, mapping)

        rejection = self.analyzer.build_best_plan([node], root_limits=(1, 2))
        self.assertIsInstance(rejection, AnalysisDiagnostic)
        self.assertEqual((rejection.status, rejection.stage), ("UNSUPPORTED", "root_rank"))

    def test_layout_budget_resets_and_only_accepts_complete_searches(self):
        node = self.node("out", (4,), access=lambda i, r: FloorDiv(i[0], 2))
        # One projection, one split proof, two shapes and two combinations.
        analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=6)
        expected = self.plan([node])
        self.assertEqual(expected.kernel_ranges, ((2, 2), ()))
        for _ in range(2):
            self.assertEqual(analyzer.build_best_plan([node]), expected)

        for budget, stage in ((0, "projection"), (3, "factorization"), (5, "combination")):
            with self.subTest(budget=budget):
                analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=budget)
                plan = analyzer.build_best_plan([node])
                self.assertEqual(plan.kernel_ranges, ((4,), ()))
                self.assertTrue(plan.has_loop_projections)
                (diagnostic,) = plan.diagnostics
                self.assertEqual(diagnostic.stage, "layout_budget")
                self.assertIn(stage, diagnostic.reason)
                self.check_all_indices(node, plan.node_maps[0])
        self.assertEqual(self.sizevars.shape_env.guards, [])

    def test_layout_budget_counts_shared_projections_once(self):
        def make_node(name):
            def body(indices, _):
                q = indices[0]
                base = 9 * FloorDiv(q, 6) + ModularIndexing(q, 1, 6)
                value = ops.load("input", base)
                for offset in range(1, 4):
                    value = ops.add(value, ops.load("input", base + offset))
                return ops.store(name, q, value)

            return self.node(name, (24,), fn=body)

        # Four distinct addresses on each of 16 nodes share two projections.
        nodes = [make_node(f"out{i}") for i in range(16)]
        plan = self.analyzer.build_best_plan(nodes, root_limits=(6, 2))
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        self.assertFalse(plan.has_loop_projections)
        self.assertFalse(plan.diagnostics)
        # Two projections, one split, two shapes and two combinations.
        analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=7)
        self.assertEqual(analyzer.build_best_plan(nodes, root_limits=(6, 2)), plan)
        self.check_all_indices(nodes[-1], plan.node_maps[-1])

    def test_shared_projection_keeps_scoring_weight(self):
        def mod_six(indices, _):
            return ModularIndexing(indices[0], 1, 6)

        nodes = [
            self.node("first", (24,), access=mod_six),
            self.node("second", (24,), access=mod_six),
            self.node("third", (24,), access=lambda i, _: ModularIndexing(i[0], 1, 8)),
        ]
        # Counting each projection only once for scoring would favor 8 on a tie.
        plan = self.plan(nodes)
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))

    def test_shared_projection_in_flattened_span_keeps_diagnostic_owners(self):
        nodes = [
            self.node(
                name,
                (4, 6),
                access=lambda i, _: ModularIndexing(6 * i[0] + i[1], 1, 8),
            )
            for name in ("first", "second")
        ]
        # One projection in each scope, four shapes, one split and three combinations.
        analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=10)
        plan = analyzer.build_best_plan(nodes, root_limits=(6, 2))
        self.assertEqual(plan.kernel_ranges, ((3, 8), ()))
        self.assertFalse(plan.has_loop_projections)
        self.assertEqual({d.node_name for d in plan.diagnostics}, {"first", "second"})

    def test_default_budget_allows_five_nested_cuts(self):
        node = self.node(
            "out",
            (64,),
            access=lambda i, _: sum(
                FloorDiv(i[0], 2**k) + ModularIndexing(i[0], 1, 2**k)
                for k in range(1, 6)
            ),
        )
        plan = self.analyzer.build_best_plan([node], root_limits=(6, 2))
        self.assertEqual(plan.kernel_ranges, ((2, 2, 2, 2, 2, 2), ()))
        self.assertFalse(plan.has_loop_projections)
        self.assertFalse(plan.diagnostics)
        self.check_all_indices(node, plan.node_maps[0])

    def test_layout_budget_stops_before_materializing_oversized_span(self):
        node = self.node(
            "out", (512,),
            access=lambda i, r: sum(FloorDiv(i[0], 2**k) for k in range(1, 9)),
        )
        with mock.patch.object(
            self.analyzer, "_reshape_indices", wraps=self.analyzer._reshape_indices
        ) as reshape:
            plan = self.analyzer.build_best_plan([node], root_limits=(6, 2))
        self.assertEqual(plan.kernel_ranges, ((512,), ()))
        self.assertEqual(plan.diagnostics[0].stage, "layout_budget")
        # Only the spatial and reduction bindings of the anchor are needed.
        self.assertEqual(reshape.call_count, 2)

    def test_layout_budget_cannot_bypass_root_limits(self):
        analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=0)
        node = self.node(
            "out", (2, 3), access=lambda i, r: ModularIndexing(3 * i[0] + i[1], 1, 2)
        )
        result = analyzer.build_best_plan([node], root_limits=(1, 0))
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertEqual((result.status, result.stage), ("UNKNOWN", "layout_budget"))
        plain = analyzer.build_best_plan([self.node("plain", (6,))])
        self.assertTrue(plain.reuse_original_bodies)
        self.assertEqual(plain.diagnostics, ())

    def test_layout_budget_includes_symbolic_prefixes_and_tie_breaks(self):
        width = sympy.Symbol("width", positive=True, integer=True)

        def body(indices, _):
            first = ops.load(
                "first",
                ModularIndexing(indices[0], 1, width) + ModularIndexing(indices[0], 1, 8),
            )
            second = ops.load("second", ModularIndexing(indices[1], 1, 3))
            return ops.store("out", 6 * indices[0] + indices[1], ops.add(first, second))

        node = self.node("out", (8 * width, 6), fn=body)
        # 13 generation steps, three prefixes, two extensions of each prefix
        # and one comparison of incomparable symbolic extents.
        for budget, stage in ((21, "combination"), (22, "symbolic comparison")):
            with self.subTest(budget=budget):
                analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=budget)
                plan = analyzer.build_best_plan([node], root_limits=(4, 0))
                self.assertEqual(plan.kernel_ranges, ((8 * width, 6), ()))
                self.assertIn(stage, plan.diagnostics[0].reason)
                self.check_all_indices(node, plan.node_maps[0], {width: 2})
        analyzer = NPUAxisAnalyzer(self.sizevars, layout_budget=23)
        plan = analyzer.build_best_plan([node], root_limits=(4, 0))
        self.assertEqual(plan, self.analyzer.build_best_plan([node], root_limits=(4, 0)))
        self.assertFalse(plan.diagnostics)
        self.assertEqual(self.sizevars.shape_env.guards, [])

    def test_full_root_budget_prunes_before_scoring(self):
        select = self.analyzer._select_layout
        for space, reduction, projected_axes, limits in (
            ((16,) * 6, (), 6, (6, 0)),
            ((16,) * 6, (), 5, (6, 0)),
            ((16,) * 3, (16,) * 3, 6, (3, 3)),
        ):
            with self.subTest(
                space=space, reduction=reduction, projected_axes=projected_axes
            ):
                node = self.node(
                    "out",
                    space,
                    reduction,
                    access=lambda indices, reduce_indices: sum(
                        FloorDiv(coordinate, divisor)
                        for coordinate in (*indices, *reduce_indices)[:projected_axes]
                        for divisor in (2, 4, 8)
                    ),
                )
                rewrite_candidate = mock.Mock(
                    side_effect=AssertionError("infeasible layout was scored")
                )

                def guarded_select(
                    identity, anchor, expressions, rewrite, diagnostics, root_limits
                ):
                    return select(
                        identity,
                        anchor,
                        expressions,
                        rewrite_candidate,
                        diagnostics,
                        root_limits,
                    )

                with mock.patch.object(self.analyzer, "_select_layout", guarded_select):
                    plan = self.analyzer.build_best_plan([node], root_limits=limits)
                self.assertEqual(plan.kernel_ranges, (space, reduction))
                rewrite_candidate.assert_not_called()

    def test_root_budget_accounts_for_independent_frontier_states(self):
        def body(indices, _):
            values = [
                ops.load(name, ModularIndexing(coordinate, 1, divisor))
                for name, coordinate, divisor in zip(
                    ("first", "second", "third"), indices, (3, 5, 7)
                )
            ]
            return ops.store(
                "out",
                140 * indices[0] + 14 * indices[1] + indices[2],
                ops.add(ops.add(values[0], values[1]), values[2]),
            )

        node = self.node("out", (6, 10, 14), fn=body)
        plan = self.analyzer.build_best_plan([node], root_limits=(4, 0))
        self.assertEqual(plan.kernel_ranges, ((2, 3, 10, 14), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_root_budget_lower_bound_allows_remaining_axis_merges(self):
        node = self.node(
            "out",
            (6, 2, 3),
            access=lambda indices, _: (
                ModularIndexing(indices[0], 1, 3)
                + ModularIndexing(3 * indices[1] + indices[2], 1, 2)
            ),
        )
        plan = self.analyzer.build_best_plan([node], root_limits=(2, 0))
        self.assertEqual(plan.kernel_ranges, ((6, 6), ()))
        self.check_all_indices(node, plan.node_maps[0])

    def test_final_proof_failure_returns_diagnostic_without_second_layout(self):
        node = self.node("out", (24,), access=lambda coords, _: ModularIndexing(coords[0], 1, 6))
        with mock.patch.object(self.analyzer, "_finish_plan", side_effect=lambda *_: self.analyzer._fail(
            "UNKNOWN", "P6", "unproven final order"
        )) as finish:
            result = self.analyzer.build_best_plan([node])
        finish.assert_called_once()
        self.assertEqual((result.status, result.stage), ("UNKNOWN", "P6"))

    def test_best_plan_keeps_generation_diagnostics(self):
        node = self.node("out", (24,), access=lambda i, r: ModularIndexing(i[0], 4, 5))
        selected = self.analyzer.build_best_plan([node])
        self.assertTrue(selected.diagnostics)
        self.assertEqual(self.analyzer.build_best_plan([node]), selected)

    def test_only_supported_projections_skip_original_body_candidate(self):
        for projection, arguments, reuse in (
            (Mod, (6,), True),
            (PythonMod, (6,), True),
            (sympy.Mod, (6,), True),
            (FloorDiv, (6,), False),
            (ModularIndexing, (1, 6), False),
        ):
            with self.subTest(projection=projection.__name__):
                node = self.node(
                    "out", (24,), access=lambda index, _: projection(index[0], *arguments)
                )
                self.assertTrue(
                    any(expr.has(projection) for expr in node._body.indexing_exprs.values())
                )
                plan = self.plan([node])
                self.assertEqual(plan.reuse_original_bodies, reuse)

    def test_projection_free_dynamic_extent_reuses_original_body(self):
        rows = sympy.Symbol("rows", integer=True, positive=True)
        width = sympy.Integer(67)
        node = self.node("out", (rows * width,))
        analyzer = self.analyzer
        with mock.patch.object(
            analyzer, "_select_layout", side_effect=AssertionError("unexpected layout search")
        ):
            original = analyzer.build_best_plan([node])
            self.assertEqual(original.kernel_ranges, ((rows * width,), ()))
            self.assertTrue(original.reuse_original_bodies)
            self.assertEqual(original.node_maps[0].old_indices, original.node_maps[0].new_iter_vars)

    def test_indirect_bounds_require_replay_only_when_they_need_binding(self):
        for bound_kind, reuse in (
            ("shape", True), ("coordinate", False), ("indirect", False)
        ):
            with self.subTest(bound_kind=bound_kind):
                def body(indices, _):
                    first = ops.indirect_indexing(ops.load("indices", indices[0]), 8)
                    bound = {
                        "shape": sympy.Integer(8),
                        "coordinate": indices[0] + 1,
                        "indirect": first + 1,
                    }[bound_kind]
                    second = ops.indirect_indexing(ops.load("other", indices[0]), bound)
                    return ops.store("out", indices[0], ops.load("input", second))

                node = self.node("out", (8,), fn=body)
                plan = self.plan([node])
                self.assertEqual(plan.kernel_ranges, ((8,), ()))
                self.assertEqual(plan.reuse_original_bodies, reuse)


class TestOriginalDomainContract(unittest.TestCase):
    setUp = axis_tests.TestCoordinateLinearization.setUp
    node = axis_tests.TestCoordinateLinearization.node
    plan = axis_tests.TestCoordinateLinearization.plan
    check_all_indices = axis_tests.TestCoordinateLinearization.check_all_indices

    def test_original_integer_extent_does_not_need_sympy_type_proof(self):
        n, m = sympy.symbols("N M", integer=True, positive=True)
        extent = n / 2
        self.assertIsNone(extent.is_integer)
        # The original extent is integral under existing shape facts, even
        # though SymPy's context-free assumptions do not know that relation.
        env = self.sizevars.shape_env
        env.replacements[n] = 2 * m
        node = self.node("out", (extent,))
        replacements = dict(env.replacements)
        plan = self.plan([node])
        self.assertEqual(plan.kernel_ranges, ((extent,), ()))
        self.check_all_indices(node, plan.node_maps[0], {n: 8, m: 4})
        self.assertEqual(env.replacements, replacements)

    def test_empty_groups_preserve_role_specific_shared_lowering(self):
        for space, reduction, role in (
            ((0,), (), "spatial"),
            ((0, 3), (), "spatial"),
            ((3,), (0,), "reduction"),
            ((3,), (2, 0), "reduction"),
        ):
            with self.subTest(space=space, reduction=reduction):
                node = self.node(
                    "out",
                    space,
                    reduction,
                    fn=lambda i, r: ops.constant(1, torch.float32),
                )
                result = self.analyzer.build_best_plan([node])
                self.assertIsInstance(result, AnalysisDiagnostic)
                self.assertEqual(result.status, "UNSUPPORTED")
                self.assertIn(f"empty {role} domain uses shared lowering", result.reason)
                self.assertEqual(result.expr, 0)

    def test_symbolic_empty_product_does_not_require_a_known_zero_axis(self):
        env = self.sizevars.shape_env
        a = env.create_unbacked_symint().node.expr
        b = env.create_unbacked_symint().node.expr
        env._constrain_range_for_size(a, min=0, max=8)
        env._constrain_range_for_size(b, min=0, max=8)
        env.guard_or_defer_runtime_assert(
            sympy.Eq(a * b, 0), "existing empty reduction domain"
        )
        self.assertFalse(self.analyzer._known(sympy.Eq(a, 0)))
        self.assertFalse(self.analyzer._known(sympy.Eq(b, 0)))
        node = self.node(
            "out",
            (2,),
            (a, b),
            fn=lambda i, r: ops.constant(1, torch.float32),
        )
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertEqual(result.status, "UNSUPPORTED")
        self.assertIn("empty reduction domain uses shared lowering", result.reason)
        self.assertEqual(result.expr, a * b)

    def test_absent_reduction_axes_are_not_a_zero_element_domain(self):
        plan = self.plan([self.node("out", (3,))])
        self.assertEqual(plan.kernel_ranges, ((3,), ()))


class TestNestedProjectionRules(unittest.TestCase):
    def setUp(self):
        self.analyzer = NPUAxisAnalyzer(SizeVarAllocator())
        self.q = sympy.Symbol("q", integer=True)

    def test_redundant_outer_modulus_exposes_inner_quotient(self):
        q = self.q
        expr = ModularIndexing(ModularIndexing(q, 1, 12), 4, 4)
        result = self.analyzer.analyze_expression(expr, {q: 96})
        self.assertEqual(result.rewritten, ModularIndexing(q, 4, 3))
        for i in range(96):
            self.assertEqual(int(result.rewritten.subs(q, i)), ((i % 12) // 4) % 4)

    def test_nested_exact_quotients_require_both_divisibility_facts(self):
        a = sympy.Symbol("a", integer=True, positive=True)
        inner = FloorDiv(a, 2)
        relation = sympy.Eq(6 * FloorDiv(inner + 1, 3), a + 2)
        inner_fact, outer_fact = PythonMod(a, 2), PythonMod(inner + 1, 3)
        for facts in ((), (inner_fact,), (outer_fact,), (inner_fact, outer_fact)):
            with self.subTest(facts=facts):
                analyzer = NPUAxisAnalyzer(SizeVarAllocator())
                env = analyzer.sizevars.shape_env
                env.divisible.update(facts)
                self.assertEqual(analyzer._known(relation), len(facts) == 2)
                self.assertEqual(env.divisible, set(facts))
                self.assertEqual(env.guards, [])

    def test_nested_floor_and_mod_rules_match_integer_oracle(self):
        q = self.q
        cases = (
            (
                FloorDiv(FloorDiv(q, 2, evaluate=False), 3, evaluate=False),
                lambda n: (n // 2) // 3,
            ),
            (
                FloorDiv(ModularIndexing(q, 2, 12, evaluate=False), 3, evaluate=False),
                lambda n: ((n // 2) % 12) // 3,
            ),
            (
                ModularIndexing(
                    ModularIndexing(q, 2, 12, evaluate=False), 2, 3, evaluate=False
                ),
                lambda n: (((n // 2) % 12) // 2) % 3,
            ),
        )
        for expr, oracle in cases:
            result = self.analyzer.analyze_expression(expr, {})
            self.assertLess(
                len(result.residual), len(expr.atoms(FloorDiv, ModularIndexing))
            )
            for n in range(-25, 65):
                self.assertEqual(int(result.rewritten.subs({q: n})), oracle(n))

    def test_nondivisible_inner_wrap_is_not_erased(self):
        q = self.q
        cases = (
            (
                FloorDiv(ModularIndexing(q, 1, 10, evaluate=False), 4, evaluate=False),
                lambda n: (n % 10) // 4,
            ),
            (
                ModularIndexing(
                    ModularIndexing(q, 1, 10, evaluate=False), 2, 3, evaluate=False
                ),
                lambda n: ((n % 10) // 2) % 3,
            ),
        )
        for expr, oracle in cases:
            result = self.analyzer.analyze_expression(expr, {})
            for n in range(-25, 65):
                self.assertEqual(int(result.rewritten.subs({q: n})), oracle(n))
            self.assertEqual(int(result.rewritten.subs({q: 12})), oracle(12))

    def test_community_dimension_join_uses_current_radix_facts(self):
        q = self.q
        d = sympy.Symbol("d", integer=True)
        expr = d * FloorDiv(q, d) + ModularIndexing(q, 1, d)
        self.analyzer.sizevars.shape_env.var_to_range[d] = ValueRanges(2, 8)
        self.assertEqual(self.analyzer.analyze_expression(expr, {}).rewritten, q)
        # The helper's shared expression cache must not license a rewrite in a
        # different context with no positive-divisor fact.
        unknown = NPUAxisAnalyzer(SizeVarAllocator())
        self.assertEqual(unknown.analyze_expression(expr, {}).rewritten, expr)
        self.assertEqual(unknown.sizevars.shape_env.guards, [])

    def test_nested_rule_requires_positive_divisor(self):
        q = self.q
        d = sympy.Symbol("d", integer=True)
        expr = FloorDiv(ModularIndexing(q, 1, 12, evaluate=False), d, evaluate=False)
        result = self.analyzer.analyze_expression(expr, {})
        self.assertEqual(result.rewritten, expr)


if __name__ == "__main__":
    unittest.main()
