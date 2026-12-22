"""Check axis rewrites over finite domains using independent integer arithmetic."""

import itertools
import math
from fractions import Fraction
import unittest

import sympy
from torch._inductor.sizevars import SizeVarAllocator
from torch.utils._sympy.functions import FloorDiv, Max, Min, ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges
from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer


def integer_value(expr, values):
    if isinstance(expr, sympy.Symbol):
        return values[expr]
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Rational):
        return Fraction(int(expr.p), int(expr.q))
    args = [integer_value(arg, values) for arg in expr.args]
    if isinstance(expr, FloorDiv):
        return args[0] // args[1]
    if isinstance(expr, ModularIndexing):
        return (args[0] // args[1]) % args[2]
    if isinstance(expr, sympy.Add):
        return sum(args)
    if isinstance(expr, sympy.Mul):
        return math.prod(args)
    if isinstance(expr, sympy.Pow):
        return Fraction(args[0]) ** int(args[1])
    if isinstance(expr, (Max, sympy.Max)):
        return max(args)
    if isinstance(expr, (Min, sympy.Min)):
        return min(args)
    raise TypeError(type(expr))


def projection_quality(expr, variables):
    projections = expr.atoms(FloorDiv, ModularIndexing)
    return (
        sum(
            max(0, len(p.free_symbols.intersection(variables)) - 1) for p in projections
        ),
        sum(bool(p.free_symbols.intersection(variables)) for p in projections),
    )


class TestAxisRewriteCoverage(unittest.TestCase):
    def setUp(self):
        self.sizevars = SizeVarAllocator()
        self.analyzer = NPUAxisAnalyzer(self.sizevars)
        self.x, self.y = sympy.symbols("x y", integer=True, nonnegative=True)

    def test_affine_projections_preserve_values_and_simplify(self):
        x, y = self.x, self.y
        for a, b, d, (nx, ny) in itertools.product(
            (1, 2, 3, 4, 6),
            (1, 2, 3, 4, 6),
            (2, 3, 4, 6),
            ((2, 2), (3, 2), (5, 2), (5, 3)),
        ):
            base = a * x + b * y
            ranges = {x: sympy.Integer(nx), y: sympy.Integer(ny)}
            for divisor, modulus in ((d, None), (1, d), (2, d)):
                expr = (
                    FloorDiv(base, divisor)
                    if modulus is None
                    else ModularIndexing(base, divisor, modulus)
                )
                rewritten = self.analyzer.analyze_expression(expr, ranges).rewritten
                case = (base, divisor, modulus, nx, ny, rewritten)
                for i, j in itertools.product(range(nx), range(ny)):
                    expected = (a * i + b * j) // divisor
                    if modulus is not None:
                        expected %= modulus
                    self.assertEqual(
                        integer_value(rewritten, {x: i, y: j}), expected, (case, i, j)
                    )

                quality = projection_quality(rewritten, {x, y})
                self.assertLessEqual(quality, projection_quality(expr, {x, y}), case)
                # No carry at the divisor and no wrap at the period imply an affine result.
                period = divisor * (modulus or 1)
                if all(
                    (a % k) * (nx - 1) + (b % k) * (ny - 1) < k
                    for k in (divisor, period)
                ):
                    self.assertEqual(quality, (0, 0), case)
                elif a % period == 0 or b % period == 0:
                    # A period-aligned term leaves at most one single-axis projection.
                    self.assertLessEqual(quality, (0, 1), case)

    def test_exact_residue_bounds_cover_signed_coefficients_and_offsets(self):
        for a, b, n, m in itertools.product(
            range(-8, 9), range(-3, 4), range(1, 9), range(1, 13)
        ):
            expected = max((a * i + b) % m for i in range(n))
            self.assertEqual(
                self.analyzer._max_residue(a, b, n, m), expected, (a, b, n, m)
            )

    def test_euclidean_floor_sum_matches_direct_integer_sum(self):
        for n, m, a, b in itertools.product(
            range(8), range(1, 9), range(12), range(12)
        ):
            self.assertEqual(
                self.analyzer._floor_sum(n, m, a, b),
                sum((a * i + b) // m for i in range(n)),
                (n, m, a, b),
            )

    def test_large_partial_period_does_not_enumerate_indices(self):
        modulus = 10**12 + 39
        # The maximum possible residue is already attained at i=1.
        self.assertEqual(
            self.analyzer._max_residue(modulus - 1, 0, 10**11, modulus), modulus - 1
        )

    def test_wrapped_bound_is_consumed_by_actual_projection_rewrite(self):
        x = self.x
        residue = ModularIndexing(4 * x, 1, 6)
        self.assertEqual(self.analyzer._bounds(residue, {x: sympy.Integer(17)}), (0, 4))
        expr = FloorDiv(residue, 5)
        result = self.analyzer.analyze_expression(expr, {x: sympy.Integer(17)})
        self.assertEqual(result.rewritten, 0)
        for i in range(17):
            self.assertEqual(
                integer_value(result.rewritten, {x: i}), ((4 * i) % 6) // 5
            )

    def test_modular_coefficient_is_exposed_without_changing_values(self):
        x = self.x
        for coefficient, modulus in itertools.product(
            (-6, -4, -3, -2, 2, 3, 4, 6), (6, 12, 24)
        ):
            factor = abs(coefficient)
            if modulus % factor:
                continue
            expr = ModularIndexing(coefficient * x, 1, modulus)
            result = self.analyzer.analyze_expression(
                expr, {x: sympy.Integer(2 * modulus)}
            )
            expected_form = factor * ModularIndexing(
                (1 if coefficient > 0 else -1) * x, 1, modulus // factor
            )
            self.assertEqual(result.rewritten, expected_form)
            for i in range(2 * modulus):
                self.assertEqual(
                    integer_value(result.rewritten, {x: i}), (coefficient * i) % modulus
                )

    def test_range_extrema_preserve_all_values_in_declared_range(self):
        n = sympy.Symbol("N", integer=True)
        for (low, high), constant, operation in itertools.product(
            ((-4, -1), (-2, 4), (0, 3), (0, 9), (5, 9)), (-5, 0, 4, 8), (Max, Min)
        ):
            self.sizevars.shape_env.var_to_range[n] = ValueRanges(low, high)
            expr = operation(n, constant)
            result = self.analyzer.analyze_expression(expr, {})
            if operation is Max:
                expected = (
                    n
                    if low >= constant
                    else sympy.Integer(constant)
                    if high <= constant
                    else expr
                )
            else:
                expected = (
                    n
                    if high <= constant
                    else sympy.Integer(constant)
                    if low >= constant
                    else expr
                )
            self.assertEqual(result.rewritten, expected)
            for value in range(low, high + 1):
                self.assertEqual(
                    integer_value(result.rewritten, {n: value}),
                    (max if operation is Max else min)(value, constant),
                )

    def test_original_symbolic_linear_dynamic_families(self):
        # Input families from test_linear_dynamic.py; numerical and algebraic
        # obligations replace its old can_split=True-only assertions.
        x, y = self.x, self.y
        a, b = sympy.symbols("A B", integer=True, positive=True)
        cases = (
            (FloorDiv(b * x + y, a * b), {x: a, y: b}, sympy.S.Zero),
            (ModularIndexing(b * x + y, 1, a * b), {x: a, y: b}, b * x + y),
            (ModularIndexing(x + a * y, b, a), {x: a * b, y: b}, None),
        )
        for expr, domain, expected in cases:
            result = self.analyzer.analyze_expression(expr, domain)
            if expected is not None:
                self.assertEqual(result.rewritten, expected)
            for av, bv in itertools.product(range(1, 5), repeat=2):
                shapes = {a: av, b: bv}
                for xv, yv in itertools.product(
                    range(integer_value(domain[x], shapes)),
                    range(integer_value(domain[y], shapes)),
                ):
                    values = {**shapes, x: xv, y: yv}
                    self.assertEqual(
                        integer_value(result.rewritten, values),
                        integer_value(expr, values),
                    )

    def test_legacy_unsound_approvals_are_not_a_compatibility_contract(self):
        x, y = self.x, self.y
        n = sympy.Symbol("N", integer=True, positive=True)
        expr = FloorDiv(x + y, n)
        result = self.analyzer.analyze_expression(expr, {x: n, y: n})
        for size in (2, 3, 5):
            values = {x: size - 1, y: size - 1, n: size}
            self.assertEqual(integer_value(result.rewritten, values), 1)
            self.assertEqual((size - 1) // size + (size - 1) // size, 0)
        expr = FloorDiv(x - 5, 4)
        result = self.analyzer.analyze_expression(expr, {x: sympy.Integer(3)})
        for i in range(3):
            self.assertEqual(integer_value(result.rewritten, {x: i}), (i - 5) // 4)


if __name__ == "__main__":
    unittest.main()
