"""Existing symbolic facts and shared empty-domain lowering, without new guards."""

import itertools
import unittest
from unittest import mock

import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._inductor import config, ir
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import ops
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.utils._sympy.functions import FloorDiv, Mod, ModularIndexing, PythonMod
from torch.utils._sympy.value_ranges import ValueRanges

from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import AnalysisDiagnostic
import test_linear_codegen_axis_analysis as axis_tests
from version_mark import runIfVersion


class TestSymbolicCoordinates(unittest.TestCase):
    setUp = axis_tests.TestCoordinateLinearization.setUp
    node = axis_tests.TestCoordinateLinearization.node
    plan = axis_tests.TestCoordinateLinearization.plan
    check_all_indices = axis_tests.TestCoordinateLinearization.check_all_indices

    def unbacked(self, minimum=1, maximum=128):
        env = self.sizevars.shape_env
        value = env.create_unbacked_symint().node.expr
        env._constrain_range_for_size(value, min=minimum, max=maximum)
        return value

    def state(self):
        env = self.sizevars.shape_env
        return (
            tuple(env.guards),
            dict(env.replacements),
            dict(env.var_to_range),
            {k: tuple(v) for k, v in env.deferred_runtime_asserts.items()},
            set(env.divisible),
            dict(env.axioms),
            env._resimplify_floor_div_axioms,
            dict(env.backed_var_to_val),
        )

    def test_inner_extent_comparison_uses_existing_ranges(self):
        for minimum, maximum, expected in ((16, 64, -1), (2, 7, 1), (2, 64, None)):
            with self.subTest(minimum=minimum, maximum=maximum):
                width = self.unbacked(minimum, maximum)
                before = self.state()
                result = self.analyzer._compare_layout_extents(
                    ((100, width), ()), ((1, sympy.Integer(8)), ())
                )
                self.assertEqual(result, expected)
                self.assertEqual(before, self.state())

    def test_equal_inner_extent_continues_to_the_next_axis(self):
        width = self.unbacked(8, 8)
        before = self.state()
        self.assertEqual(
            self.analyzer._compare_layout_extents(
                ((2, width), ()), ((3, sympy.Integer(8)), ())
            ),
            1,
        )
        self.assertEqual(before, self.state())

    def test_symbolic_inner_extent_selection_does_not_use_hints_or_guards(self):
        for minimum, maximum, prefer_symbol in (
            (16, 64, True), (2, 7, False), (2, 64, False)
        ):
            with self.subTest(minimum=minimum, maximum=maximum):
                width = self.unbacked(minimum, maximum)
                node = self.node(
                    "out", (8 * width,),
                    access=lambda indices, _: (
                        ModularIndexing(indices[0], 1, width)
                        + ModularIndexing(indices[0], 1, 8)
                    ),
                )
                before = self.state()
                with (
                    mock.patch.object(
                        self.sizevars, "optimization_hint",
                        side_effect=AssertionError("shape hint used for ordering"),
                    ),
                    mock.patch.object(
                        self.sizevars.shape_env, "evaluate_expr",
                        side_effect=AssertionError("new guard"),
                    ),
                ):
                    plan = self.plan([node])
                expected = (8, width) if prefer_symbol else (width, 8)
                self.assertEqual(plan.kernel_ranges, (expected, ()))
                self.assertEqual(before, self.state())
                self.check_all_indices(node, plan.node_maps[0], {width: minimum})

    def test_symbolic_ties_survive_an_independent_frontier_component(self):
        width = self.unbacked(16, 64)

        def body(indices, _):
            first = ops.load(
                "first",
                ModularIndexing(indices[0], 1, width)
                + ModularIndexing(indices[0], 1, 8),
            )
            second = ops.load("second", ModularIndexing(indices[1], 1, 3))
            return ops.store("out", 6 * indices[0] + indices[1], ops.add(first, second))

        node = self.node("out", (8 * width, 6), fn=body)
        before = self.state()
        plan = self.analyzer.build_best_plan([node], root_limits=(4, 0))
        self.assertEqual(plan.kernel_ranges, ((8, width, 2, 3), ()))
        self.assertEqual(before, self.state())
        self.check_all_indices(node, plan.node_maps[0], {width: 17})

    def test_partial_order_fallback_is_independent_of_candidate_order(self):
        smaller_name = self.unbacked(2, 32)
        larger_bound = self.unbacked(16, 32)
        node = self.node(
            "out", (8 * smaller_name * larger_bound,),
            access=lambda indices, _: (
                ModularIndexing(indices[0], 1, 8)
                + ModularIndexing(indices[0], 1, smaller_name)
                + ModularIndexing(indices[0], 1, larger_bound)
            ),
        )
        generate = self.analyzer._region_options
        before = self.state()
        for order in itertools.permutations(range(3)):
            def reordered(*args):
                choices = generate(*args)
                self.assertEqual(len(choices), 1)
                identity, *alternatives = choices[0]
                self.assertEqual(len(alternatives), 3)
                return [[identity, *(alternatives[position] for position in order)]]

            with (
                self.subTest(order=order),
                mock.patch.object(self.analyzer, "_region_options", reordered),
            ):
                plan = self.analyzer.build_best_plan([node], root_limits=(2, 0))
                self.assertEqual(plan.kernel_ranges, ((8 * larger_bound, smaller_name), ()))
                self.assertEqual(before, self.state())

    def test_real_unbacked_positive_product_can_split(self):
        a, b = self.unbacked(), self.unbacked()
        node = self.node(
            "out", (a * b,), access=lambda i, r: ModularIndexing(i[0], 1, b)
        )
        before = self.state()
        p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((a, b), ()))
        self.check_all_indices(node, p.node_maps[0], {a: 3, b: 5})
        self.assertEqual(before, self.state())
        self.assertNotIn(a, self.sizevars.shape_env.backed_var_to_val)

    def test_real_backed_hint_is_not_a_divisibility_fact(self):
        env = self.sizevars.shape_env
        n = env.create_symbol(32, LocalSource("n"), dynamic_dim=DimDynamic.DYNAMIC)
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, 16))
        before = self.state()
        p = self.plan([node])
        self.assertEqual(p.mode, "identity")
        self.assertEqual(p.kernel_ranges, ((n,), ()))
        self.assertTrue(any(d.status == "UNKNOWN" for d in p.diagnostics))
        self.check_all_indices(node, p.node_maps[0], {n: 33})
        self.assertEqual(before, self.state())

    def test_existing_runtime_divisibility_assert_is_consumed_read_only(self):
        n = self.unbacked(minimum=1)
        env = self.sizevars.shape_env
        env.guard_or_defer_runtime_assert(
            sympy.Eq(Mod(n, 16), 0), "existing divisibility"
        )
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, 16))
        before = self.state()
        with (
            mock.patch.object(
                env, "_find", side_effect=AssertionError("path compression")
            ),
            mock.patch.object(
                env,
                "_update_divisible",
                side_effect=AssertionError("divisible mutation"),
            ),
            mock.patch.object(
                env, "evaluate_expr", side_effect=AssertionError("new guard")
            ),
        ):
            p = self.plan([node])
        self.assertEqual(p.mode, "linearized")
        self.assertEqual(p.kernel_ranges[0][-1], 16)
        self.assertFalse(p.node_maps[0].indexing[0][1].residual)
        self.assertEqual(before, self.state())
        for size in (16, 32, 64):
            # Include the environment's own substitutions when it has introduced
            # a quotient symbol while recording the preexisting assertion.
            values = {n: size}
            for symbol, replacement in env.replacements.items():
                if symbol == n and len(replacement.free_symbols) == 1:
                    (other,) = replacement.free_symbols
                    solutions = sympy.solve(sympy.Eq(replacement, size), other)
                    if solutions:
                        values[other] = solutions[0]
            self.check_all_indices(node, p.node_maps[0], values)

    def test_symbolic_modulus_axiom_drives_split_read_only(self):
        env = self.sizevars.shape_env
        for modulus in (PythonMod, sympy.Mod):
            with self.subTest(modulus=modulus):
                n, d = self.unbacked(4, 128), self.unbacked(2, 8)
                node = self.node(
                    "out", (n,), access=lambda i, _: ModularIndexing(i[0], 1, d)
                )
                self.assertEqual(self.plan([node]).mode, "identity")
                env.guard_or_defer_runtime_assert(
                    sympy.Eq(modulus(n, d), 0), "existing symbolic divisibility"
                )
                before = self.state()
                plan = self.plan([node])
                self.assertEqual(plan.kernel_ranges, ((FloorDiv(n, d), d), ()))
                self.assertFalse(plan.has_loop_projections)
                self.assertFalse(plan.diagnostics)
                self.check_all_indices(node, plan.node_maps[0], {n: 12, d: 3})
                self.assertEqual(before, self.state())

    def test_symbolic_modulus_axiom_follows_divisor_aliases(self):
        env = self.sizevars.shape_env
        for source in ("equality", "replacement"):
            with self.subTest(source=source):
                n = self.unbacked(4, 128)
                d, alias = self.unbacked(2, 8), self.unbacked(2, 8)
                env.guard_or_defer_runtime_assert(
                    sympy.Eq(PythonMod(n, alias), 0), "existing symbolic divisibility"
                )
                node = self.node(
                    "out", (n,), access=lambda i, _: ModularIndexing(i[0], 1, alias)
                )
                if source == "equality":
                    env.guard_or_defer_runtime_assert(
                        sympy.Eq(d, alias), "equal divisors"
                    )
                else:
                    env.replacements[alias] = d

                before = self.state()
                plan = self.plan([node])
                self.assertEqual(plan.kernel_ranges, ((FloorDiv(n, d), d), ()))
                self.assertFalse(plan.has_loop_projections)
                self.assertFalse(plan.diagnostics)
                self.check_all_indices(node, plan.node_maps[0], {n: 12, d: 3, alias: 3})
                self.assertEqual(before, self.state())

    def test_symbolic_divisibility_tracks_changed_replacements(self):
        env = self.sizevars.shape_env
        n, extent = self.unbacked(), self.unbacked()
        d, divisor = self.unbacked(2, 8), self.unbacked(2, 8)
        env.guard_or_defer_runtime_assert(
            sympy.Eq(sympy.Mod(n, d), 0), "existing symbolic divisibility"
        )
        env.replacements[n] = extent
        env.replacements[divisor] = d
        self.assertTrue(self.analyzer._divisible(extent, divisor))

        env.replacements[n] = extent + 1
        self.assertFalse(self.analyzer._divisible(extent, divisor))
        self.assertTrue(self.analyzer._divisible(extent + 1, divisor))

    def test_symbolic_divisibility_normalizes_replacements(self):
        n, a, b = sympy.symbols("n a b", integer=True, positive=True)
        self.sizevars.shape_env.replacements[n] = 2 * a + 2 * b
        self.assertTrue(self.analyzer._divisible(n, a + b))
        self.assertFalse(self.analyzer._divisible(n + 1, a + b))

    def test_explicit_existing_equality_drives_domain_and_index_rewrite(self):
        n, a, b = self.unbacked(), self.unbacked(2, 8), self.unbacked(2, 8)
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, b))
        env = self.sizevars.shape_env
        env.guard_or_defer_runtime_assert(
            sympy.Eq(n, a * b), "existing product relation"
        )
        before = self.state()
        p = self.plan([node])
        self.assertEqual(p.kernel_ranges[0][-1], b)
        self.assertFalse(p.node_maps[0].indexing[0][1].residual)
        self.check_all_indices(node, p.node_maps[0], {n: 15, a: 3, b: 5})
        self.assertEqual(before, self.state())

    def test_replacement_chain_is_not_path_compressed(self):
        n, m = self.unbacked(), self.unbacked()
        a, b = sympy.symbols("A B", integer=True, positive=True)
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, b))
        env = self.sizevars.shape_env
        env.replacements[n] = m
        env.replacements[m] = a * b
        before = self.state()
        with mock.patch.object(
            env, "_find", side_effect=AssertionError("must not compress")
        ):
            p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((a, b), ()))
        self.assertEqual(env.replacements[n], m)
        self.assertEqual(before, self.state())

    def test_zero_possible_unbacked_domain_is_not_assumed_positive(self):
        n = self.unbacked(minimum=0)
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, 16))
        before = self.state()
        p = self.plan([node])
        self.assertEqual(p.mode, "identity")
        for size in (0, 1, 32, 33):
            self.check_all_indices(node, p.node_maps[0], {n: size})
        self.assertEqual(before, self.state())

    def test_size_like_zero_and_one_are_not_clamped_away(self):
        n = self.unbacked(minimum=0, maximum=1)
        node = self.node("out", (n,))
        p = self.plan([node])
        self.assertEqual(p.kernel_ranges, ((n,), ()))
        self.assertFalse(self.analyzer._positive_integer(n))
        self.assertEqual(self.sizevars.shape_env.var_to_range[n], ValueRanges(0, 1))

    def test_nondivisible_constant_alternative_is_disproven_not_unknown(self):
        node = self.node("out", (25,), access=lambda i, r: ModularIndexing(i[0], 1, 6))
        p = self.plan([node])
        self.assertEqual(p.mode, "identity")
        self.assertTrue(any(d.status == "DISPROVEN" for d in p.diagnostics))
        self.check_all_indices(node, p.node_maps[0])

    def test_unknown_radix_is_reported_on_the_identity_result(self):
        d = sympy.Symbol("divisor", integer=True)
        node = self.node("out", (24,), access=lambda i, r: FloorDiv(i[0], d))
        p = self.plan([node])
        self.assertEqual(p.mode, "identity")
        self.assertTrue(
            any(
                item.status == "UNKNOWN" and "radix" in item.reason
                for item in p.diagnostics
            )
        )

    def test_known_zero_divisor_has_a_node_diagnostic(self):
        d = sympy.Symbol("divisor", integer=True)
        node = self.node("out", (24,), access=lambda i, r: FloorDiv(i[0], d))
        self.sizevars.shape_env.replacements[d] = sympy.S.Zero
        before = self.state()
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertEqual(
            (result.status, result.stage, result.node_name),
            ("DISPROVEN", "P3", "out"),
        )
        self.assertEqual(before, self.state())

    def test_same_analyzer_observes_new_facts_without_cached_proof(self):
        n = self.unbacked()
        node = self.node("out", (n,), access=lambda i, r: ModularIndexing(i[0], 1, 16))
        first = self.plan([node])
        self.assertEqual(first.mode, "identity")
        self.sizevars.shape_env.guard_or_defer_runtime_assert(
            sympy.Eq(Mod(n, 16), 0), "new prior fact"
        )
        before = self.state()
        second = self.plan([node])
        self.assertEqual(second.mode, "linearized")
        self.assertEqual(first.mode, "identity")
        self.assertEqual(before, self.state())

    @runIfVersion(max="2.13")
    def test_cached_proofs_follow_changed_facts_of_same_size(self):
        env = self.sizevars.shape_env
        known = self.analyzer._known
        n, m = sympy.symbols("n m", integer=True, positive=True)

        env.var_to_range[n] = ValueRanges(6, 10)
        self.assertTrue(known(n > 5))
        env.var_to_range[n] = ValueRanges(2, 4)
        self.assertFalse(known(n > 5))

        env.replacements[m] = sympy.Integer(3)
        self.assertFalse(known(m > 5))
        env.replacements[m] = sympy.Integer(8)
        self.assertTrue(known(m > 5))

        exact = sympy.Eq(2 * FloorDiv(n, 2), n)
        env.divisible.add(Mod(n, 2))
        self.assertTrue(known(exact))
        env.divisible.remove(Mod(n, 2))
        env.divisible.add(Mod(n, 3))
        self.assertFalse(known(exact))

        x = sympy.Symbol("x", integer=True)
        with mock.patch.object(env, "get_axioms", return_value=(x > 5,)):
            self.assertTrue(known(x > 5))
        with mock.patch.object(env, "get_axioms", return_value=(x < 3,)):
            self.assertFalse(known(x > 5))

    def test_same_expression_different_domain_has_different_proof(self):
        a, b = sympy.symbols("a b", integer=True, nonnegative=True)
        expr = FloorDiv(6 * a + b, 6)
        self.assertEqual(
            self.analyzer.analyze_expression(expr, {a: 4, b: 6}).rewritten, a
        )
        other = NPUAxisAnalyzer(SizeVarAllocator())
        self.assertEqual(other.analyze_expression(expr, {a: 4, b: 7}).rewritten, expr)

    def test_raw_empty_domains_explicitly_retain_shared_lowering(self):
        for space, reduction in (
            ((0,), ()),
            ((0, 3), ()),
            ((3,), (0,)),
            ((3,), (2, 0)),
        ):
            with self.subTest(space=space, reduction=reduction):
                node = self.node(
                    "out",
                    space,
                    reduction,
                    fn=lambda i, r: ops.constant(1, torch.float32),
                )
                before = (
                    node._sizes,
                    dict(node._body.indexing_exprs),
                    str(node._body.root_block.graph),
                    self.state(),
                )
                result = self.analyzer.build_best_plan([node])
                self.assertIsInstance(result, AnalysisDiagnostic)
                self.assertEqual(result.status, "UNSUPPORTED")
                self.assertIn("shared lowering", result.reason)
                self.assertEqual(
                    before,
                    (
                        node._sizes,
                        dict(node._body.indexing_exprs),
                        str(node._body.root_block.graph),
                        self.state(),
                    ),
                )

    def test_symbolically_known_empty_is_not_rewritten_as_nonempty(self):
        n = self.unbacked(minimum=0)
        node = self.node("out", (n,), fn=lambda i, r: ops.constant(1, torch.float32))
        self.sizevars.shape_env.replacements[n] = sympy.S.Zero
        before = self.state()
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertIn("empty spatial", result.reason)
        self.assertEqual(node._sizes, ((n,), ()))
        self.assertEqual(before, self.state())

    def test_shared_empty_reduction_lowering_preserves_initial_results(self):
        for reduction_type, expected in (
            ("sum", 0.0),
            ("prod", 1.0),
            ("xor_sum", 0.0),
            ("any", False),
        ):
            with self.subTest(reduction_type=reduction_type):
                dtype = torch.bool if reduction_type == "any" else torch.float32
                result = ir.Reduction.create(
                    device=torch.device("cpu"),
                    dst_dtype=dtype,
                    src_dtype=dtype,
                    inner_fn=mock.Mock(
                        side_effect=AssertionError("empty reduction read input")
                    ),
                    ranges=[sympy.Integer(3)],
                    reduction_ranges=[sympy.S.Zero],
                    reduction_type=reduction_type,
                )
                pointwise = result.data.data
                self.assertIsInstance(pointwise, ir.Pointwise)
                node = self.node(
                    "out",
                    (3,),
                    fn=lambda i, r: ops.store("out", i[0], pointwise.inner_fn(i)),
                )
                p = self.plan([node])
                self.assertEqual(p.kernel_ranges, ((3,), ()))
                constants = [
                    op
                    for op in node._body.root_block.graph.nodes
                    if op.target == "constant"
                ]
                self.assertEqual(constants[0].args[1], expected)
                self.assertTrue(
                    any(
                        op.target == "store" for op in node._body.root_block.graph.nodes
                    )
                )
                self.check_all_indices(node, p.node_maps[0])


class TestEmptyReductionNPU(unittest.TestCase):
    def test_empty_reduction_values_and_empty_spatial_outputs(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)

        def fn(x):
            return x.sum(1) + 2, x.prod(1) * 3, x.mean(1)

        with config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}):
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            for shape in ((3, 0), (0, 5), (0, 0)):
                with self.subTest(shape=shape):
                    x = torch.empty(shape, device="npu")
                    actual = compiled(x)
                    expected = fn(x)
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, equal_nan=True)
                    if shape[0]:
                        self.assertEqual(actual[0].cpu().tolist(), [2.0] * shape[0])
                        self.assertEqual(actual[1].cpu().tolist(), [3.0] * shape[0])
                        self.assertTrue(torch.isnan(actual[2]).all().item())


if __name__ == "__main__":
    unittest.main()
