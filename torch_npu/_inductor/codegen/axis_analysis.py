"""Analyze linearization from original LoopBody expressions and explicit domains.

The traversal and projection discovery come from codegen.ir's analyze_expression
and detect_flattened_dims. Range facts replace kernel range-tree state. Every
expression rewrite uses a positive divisor and a proven remainder bound; the
old unconditional distribution of div/mod over sums is not used.
"""

import dataclasses
import functools
import itertools
import math
import operator
from dataclasses import dataclass

import sympy
import torch
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
)
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch._inductor.sizevars import join_dimensions, SizeVarAllocator
from torch._inductor.utils import cache_on_self
from torch.fx.experimental.symbolic_shapes import canonicalize_bool_expr
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    FloorDiv,
    Max,
    Min,
    Mod,
    ModularIndexing,
    PythonMod,
)
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

from .codegen_contracts import (
    AnalysisDiagnostic,
    CoordinatePlan,
    ExpressionRewrite,
    IndirectBinding,
    NodeCoordinateMap,
    OperationSite,
    Ranges,
)


UNSUPPORTED_LINEAR_OPS = frozenset(
    {
        # sort_with_index needs the entire ordered row in one persistent tile.
        # Linear codegen has no sort plan to enforce this when selecting R tiles.
        "sort",
        # The binary search reads boundaries and an optional sorter inside
        # a helper. AccessAnalysis cannot bind those table accesses yet.
        "bucketize",
    }
)


@dataclass(frozen=True)
class _IndirectFact:
    site: OperationSite
    target: str
    symbol: sympy.Symbol
    size: sympy.Expr
    check: bool
    wrap_neg: bool
    source_index_names: frozenset[str]


@dataclass(frozen=True)
class _NodeDomain:
    name: str
    region: int
    enabled: bool
    reduction: bool
    ranges: Ranges
    variables: tuple[sympy.Symbol, ...]
    indexing: tuple[tuple[str, sympy.Expr], ...]
    indirects: tuple[_IndirectFact, ...] = ()
    operations: tuple[tuple[OperationSite, str], ...] = ()
    access_index_names: frozenset[str] = frozenset()


class _CannotAnalyze(Exception):
    def __init__(self, diagnostic):
        super().__init__(diagnostic.reason)
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class _AxisLayout:
    role: int
    old_vars: tuple[sympy.Symbol, ...]
    ranges: tuple[sympy.Expr, ...]
    variables: tuple[sympy.Symbol, ...]
    indices: tuple[sympy.Expr, ...]


class _LayoutBudgetExceeded(Exception):
    pass


@dataclass
class _LayoutBudget:
    """Shared by all spans and both Root roles for one layout search."""

    remaining: int

    def spend(self, stage: str, count: int = 1) -> None:
        if count > self.remaining:
            raise _LayoutBudgetExceeded(stage)
        self.remaining -= count


class NPUAxisAnalyzer:
    def __init__(self, sizevars: SizeVarAllocator, *, layout_budget: int = 100):
        # Only projection-driven search is optional. Always validate the
        # original domains and finalize the selected coordinate map.
        self.layout_budget = layout_budget
        self.sizevars = sizevars
        self._proof_facts = None
        self._proofs = {}
        # Only cache pure algebra here. Domain bounds and proofs depend on
        # mutable ShapeEnv facts, even when the expression is unchanged.
        self._cancel = functools.lru_cache()(sympy.cancel)
        self._linear_terms = functools.lru_cache()(self._extract_linear_terms)
        self._axiom_facts = functools.lru_cache(maxsize=1)(self._collect_axiom_facts)

    @staticmethod
    def _has_non_natural_power(expr):
        # bound_sympy maps sympy.Pow to ValueRangeAnalysis.pow_by_natural,
        # which cannot represent negative exponents and raises
        # ValueRangeError("Invalid ranges [0:-1]") when the exponent range
        # includes negatives. Exact-quotient ratios (e.g. s0 / s1) introduce
        # such powers. They are only proof queries, so treat them as unknown.
        return any(
            isinstance(node, sympy.Pow)
            and (
                node.exp.is_integer is not True
                or node.exp.is_nonnegative is not True
            )
            for node in sympy.preorder_traversal(expr)
        )

    def _refresh_proof_facts(self):
        env = self.sizevars.shape_env
        # Layout candidates repeatedly ask the same symbolic questions.
        # Snapshot the facts used by the proof, not hints or just their counts.
        axioms = env.get_axioms()
        facts = (axioms, env.replacements, env.divisible, env.var_to_range)
        if self._proof_facts != facts:
            self._proof_facts = (
                axioms,
                dict(env.replacements),
                set(env.divisible),
                dict(env.var_to_range),
            )
            self._proofs.clear()
            self._implications.clear_cache(self)
            self._divisibility_axioms.clear_cache(self)

    def _known(self, relation):
        # ShapeEnv._maybe_evaluate_static can path-compress replacements and
        # rebuild divisible/axioms. Use its pure implication/range components
        # with explicit facts instead; neither hints nor size-oblivious bounds.
        relation = sympy.sympify(relation)
        if relation in (sympy.true, sympy.false):
            return bool(relation)
        self._refresh_proof_facts()
        if relation not in self._proofs:
            result = self._prove(relation)
            if len(self._proofs) >= 128:
                self._proofs.clear()
            self._proofs[relation] = result
        return self._proofs[relation]

    @cache_on_self
    def _implications(self):
        env = self.sizevars.shape_env
        return tuple(
            dict(env.get_implications(axiom))
            for axiom in map(self._normal_form, env.get_axioms())
            if axiom not in (sympy.true, sympy.false)
        )

    def _prove(self, relation):
        env = self.sizevars.shape_env
        for query in dict.fromkeys((relation, self._normal_form(relation))):
            # Exact quotients may be compared algebraically once existing
            # divisibility is established. ShapeEnv.simplify does this with
            # CleanDiv while updating its caches; these substitutions are local.
            divisions = {}
            # Prove each division in its original form, where its guard is
            # recorded. Compose already-proven inner quotients into the result.
            for division in sympy.postorder_traversal(query):
                if not isinstance(division, FloorDiv) or division in divisions:
                    continue
                numerator, denominator = division.args
                if self._positive_integer(denominator) and self._divisible(
                    numerator, denominator
                ):
                    divisions[division] = self._cancel(
                        numerator.xreplace(divisions) / denominator.xreplace(divisions)
                    )
            query = query.xreplace(divisions)
            query = canonicalize_bool_expr(query)
            if query is sympy.true:
                return True
            if query is sympy.false:
                continue
            # Apply each axiom in the original order, including substitutions
            # exposed by earlier implications.
            for implications in self._implications():
                query = query.xreplace(implications)
            ranges = {}
            for symbol in query.free_symbols:
                default = (
                    ValueRanges.unknown_int()
                    if symbol.is_integer
                    else ValueRanges.unknown()
                )
                if symbol.is_integer and symbol.is_nonnegative:
                    default = ValueRanges(1 if symbol.is_positive else 0, int_oo)
                ranges[symbol] = env.var_to_range.get(symbol, default)
            # Supplying every free symbol prevents ambient tracing facts from
            # supplying a different graph's bounds inside bound_sympy.
            if self._has_non_natural_power(query):
                continue
            try:
                result = bound_sympy(query, ranges)
            except Exception:
                # The interval analysis is an optional proof aid; an
                # unrepresentable range must not abort codegen.
                continue
            if result.is_singleton() and result.lower is sympy.true:
                return True
        return False

    @staticmethod
    def _collect_axiom_facts(axioms):
        aliases = {}
        divisible = set()
        for axiom in axioms:
            if not isinstance(axiom, sympy.Equality):
                continue
            left, right = axiom.args
            # ShapeEnv can keep these guards only in its axioms. Read their
            # operands directly to avoid re-evaluating symbolic moduli.
            if left == 0:
                left, right = right, left
            if right == 0 and isinstance(left, (PythonMod, sympy.Mod)):
                divisible.add(left.args)
                continue
            if not isinstance(left, sympy.Symbol):
                left, right = right, left
            if isinstance(left, sympy.Symbol) and left not in right.free_symbols:
                if isinstance(right, sympy.Symbol) and sympy.default_sort_key(
                    left
                ) < sympy.default_sort_key(right):
                    left, right = right, left
                aliases.setdefault(left, right)
        return aliases, divisible

    def _normal_form(self, expr):
        """Read existing substitutions/equalities without ShapeEnv._find writes."""
        expr = sympy.sympify(expr)
        if not expr.free_symbols:
            return expr
        env = self.sizevars.shape_env
        aliases, _ = self._axiom_facts(env.get_axioms())
        if not aliases and not env.replacements:
            return expr

        def resolve(symbol, active):
            if symbol in active:
                return symbol
            replacement = env.replacements.get(symbol, aliases.get(symbol, symbol))
            if replacement == symbol:
                return symbol
            return replacement.xreplace(
                {s: resolve(s, active | {symbol}) for s in replacement.free_symbols}
            )

        try:
            replacements = {s: resolve(s, set()) for s in expr.free_symbols}
        finally:
            resolve = None
        return expr.xreplace(
            {s: value for s, value in replacements.items() if s != value}
        )

    def _normalized_division(self, numerator, denominator):
        return self._normal_form(numerator), self._normal_form(denominator)

    @cache_on_self
    def _divisibility_axioms(self):
        # Unlike the raw pairs, these also depend on ShapeEnv replacements.
        _, pairs = self._axiom_facts(self.sizevars.shape_env.get_axioms())
        return {self._normalized_division(n, d) for n, d in pairs}

    def _divisible(self, numerator, denominator):
        constant_divisor = isinstance(denominator, (int, sympy.Integer))
        if constant_divisor and isinstance(numerator, (int, sympy.Integer)):
            return int(numerator) % int(denominator) == 0
        classes = (sympy.Mod, PythonMod)
        if not constant_divisor:
            # SymPy can cycle between equivalent sums for a symbolic modulus.
            # PythonMod delegates to sympy.Mod too. Only use these spellings
            # for structural lookups, leaving range proofs to Inductor Mod.
            env = self.sizevars.shape_env
            self._refresh_proof_facts()
            n, d = self._normalized_division(numerator, denominator)
            if (n, d) in self._divisibility_axioms():
                return True
            if env.divisible and any(
                cls(numerator, denominator, evaluate=False) in env.divisible
                for cls in classes
            ):
                return True
            if self._cancel(n / d).is_integer is True:
                return True
            classes = ()
        if self._known(numerator >= 0):
            classes += (Mod,)
        for cls in classes:
            expr = cls(numerator, denominator)
            if expr in self.sizevars.shape_env.divisible or self._known(
                sympy.Eq(expr, 0)
            ):
                return True
        return False

    def _exact_quotient(self, numerator, denominator, *, positive=False):
        numerator, denominator = sympy.sympify(numerator), sympy.sympify(denominator)
        if not self._positive_integer(denominator):
            return None
        n, d = self._normalized_division(numerator, denominator)
        quotient = self._cancel(n / d)
        if quotient.is_integer is not True:
            if numerator.is_integer is not True or not self._divisible(
                numerator, denominator
            ):
                return None
            quotient = FloorDiv(numerator, denominator)
        if positive and not self._known(numerator > 0):
            return None
        if positive and not self._positive_integer(quotient):
            quotient = FloorDiv(numerator, denominator)
        return quotient

    def _positive_integer(self, expr):
        expr = sympy.sympify(expr)
        if expr.is_integer is not True:
            return False
        if self._known(expr > 0):
            return True
        # A positive integer multiple of a positive divisor has a positive
        # quotient, even when interval analysis alone still includes zero.
        if isinstance(expr, FloorDiv):
            numerator, denominator = expr.args
            return (
                self._positive_integer(denominator)
                and self._known(numerator > 0)
                and self._divisible(numerator, denominator)
            )
        return False

    @staticmethod
    def _extract_linear_terms(expr, variables):
        """Return constant + integer coefficient * axis terms, or None."""
        constant = expr.xreplace(dict.fromkeys(variables, sympy.S.Zero))
        terms = [(constant, sympy.S.One)]
        for var in variables:
            if var not in expr.free_symbols:
                continue
            coefficient = sympy.diff(expr, var)
            if coefficient.free_symbols.intersection(variables):
                return None
            if coefficient != 0:
                terms.append((coefficient, var))
        if any(coefficient.is_integer is not True for coefficient, _ in terms):
            return None
        if sympy.expand(expr - sum(c * v for c, v in terms)) != 0:
            return None
        return tuple(terms)

    def _bounds(self, expr, var_ranges):
        """Integer bounds, including wrapped residues of affine coordinates."""
        terms = self._linear_terms(expr, tuple(var_ranges))
        if terms is None:
            if isinstance(expr, sympy.Add):
                bounds = [self._bounds(term, var_ranges) for term in expr.args]
                if all(bound is not None for bound in bounds):
                    return tuple(
                        sympy.expand(sum(bound[i] for bound in bounds)) for i in (0, 1)
                    )
            if isinstance(expr, FloorDiv) and self._positive_integer(expr.args[1]):
                bounds = self._bounds(expr.args[0], var_ranges)
                if bounds is not None:
                    return tuple(FloorDiv(value, expr.args[1]) for value in bounds)
            if isinstance(expr, ModularIndexing) and all(
                self._positive_integer(v) for v in expr.args[1:]
            ):
                base, divisor, modulus = expr.args
                affine = self._linear_terms(base, tuple(var_ranges))
                if affine is not None:
                    constant = sum(c for c, var in affine if var == 1)
                    axes = [(c, var) for c, var in affine if var != 1]
                    if len(axes) == 1:
                        coefficient, var = axes[0]
                        values = tuple(
                            self._normal_form(v)
                            for v in (
                                coefficient,
                                constant,
                                var_ranges[var],
                                divisor,
                                modulus,
                            )
                        )
                        if (
                            all(isinstance(v, sympy.Integer) for v in values)
                            and values[2] > 0
                        ):
                            coefficient, constant, extent, divisor, modulus = map(
                                int, values
                            )
                            upper = (
                                self._max_residue(
                                    coefficient, constant, extent, divisor * modulus
                                )
                                // divisor
                            )
                            return sympy.S.Zero, sympy.Integer(upper)
                quotient_bounds = self._bounds(FloorDiv(base, divisor), var_ranges)
                if (
                    quotient_bounds is not None
                    and self._known(quotient_bounds[0] >= 0)
                    and self._known(quotient_bounds[1] < modulus)
                ):
                    return quotient_bounds
                return sympy.S.Zero, modulus - 1
            return None
        lower = upper = sympy.S.Zero
        for coefficient, var in terms:
            if var == 1:
                lower += coefficient
                upper += coefficient
                continue
            extent = sympy.sympify(var_ranges[var])
            if not self._positive_integer(extent):
                return None
            end = coefficient * (extent - 1)
            if self._known(coefficient >= 0):
                upper += end
            elif self._known(coefficient <= 0):
                lower += end
            else:
                return None
        return sympy.expand(lower), sympy.expand(upper)

    @staticmethod
    def _floor_sum(count, modulus, coefficient, offset):
        """Sum floor((coefficient*i+offset)/modulus), using Euclidean descent."""
        total = 0
        while True:
            total += count * (count - 1) // 2 * (coefficient // modulus)
            coefficient %= modulus
            total += count * (offset // modulus)
            offset %= modulus
            top = coefficient * count + offset
            if top < modulus:
                return total
            count, offset = divmod(top, modulus)
            modulus, coefficient = coefficient, modulus

    @classmethod
    def _max_residue(cls, coefficient, offset, extent, modulus):
        """Exact max of (coefficient*i+offset)%modulus for 0 <= i < extent.

        A full gcd period reaches the largest residue in its congruence class.
        For a shorter prefix, floor-sum differences count residues >= a threshold;
        binary search finds the maximum without enumerating large index domains.
        """
        coefficient %= modulus
        offset %= modulus
        gcd = math.gcd(coefficient, modulus)
        upper = modulus - gcd + offset % gcd
        if extent >= modulus // gcd:
            return upper
        if coefficient * (extent - 1) + offset < modulus:
            return coefficient * (extent - 1) + offset
        baseline = cls._floor_sum(extent, modulus, coefficient, offset)
        lower = offset  # i=0 is always in the domain.
        while lower < upper:
            threshold = (lower + upper + 1) // 2
            count = (
                cls._floor_sum(
                    extent, modulus, coefficient, offset + modulus - threshold
                )
                - baseline
            )
            if count:
                lower = threshold
            else:
                upper = threshold - 1
        return lower

    def _in_remainder_range(self, expr, divisor, var_ranges):
        bounds = self._bounds(expr, var_ranges)
        return (
            bounds is not None
            and self._known(bounds[0] >= 0)
            and self._known(bounds[1] < divisor)
        )

    def _divide_affine(self, base, divisor, var_ranges):
        """Construct base = divisor*quotient + remainder with integer coefficients.

        This replaces the old per-term remainder estimate. Splitting a sum is
        licensed only when the *sum* of remainders is in [0, divisor).
        """
        terms = self._linear_terms(base, tuple(var_ranges))
        if terms is None:
            return None
        quotient = remainder = sympy.S.Zero
        for coefficient, var in terms:
            exact = self._exact_quotient(coefficient, divisor)
            if exact is not None:
                quotient += exact * var
            else:
                remainder += coefficient * var
        if self._in_remainder_range(remainder, divisor, var_ranges):
            return sympy.expand(quotient), sympy.expand(remainder)
        quotient = remainder = sympy.S.Zero
        for coefficient, var in terms:
            quotient += FloorDiv(coefficient, divisor) * var
            remainder += ModularIndexing(coefficient, 1, divisor) * var
        return sympy.expand(quotient), sympy.expand(remainder)

    def _rewrite_projection(self, expr, var_ranges):
        base, divisor = expr.args[:2]
        if not self._positive_integer(divisor):
            return expr
        if isinstance(expr, ModularIndexing) and not self._positive_integer(
            expr.args[2]
        ):
            return expr
        if self._in_remainder_range(base, divisor, var_ranges):
            return sympy.S.Zero
        # Normalize nested projections only under their integer radix rules.
        # In particular (q % m) // d cannot discard the inner wrap unless d|m.
        nested = None
        if isinstance(base, FloorDiv) and self._positive_integer(base.args[1]):
            args = (base.args[0], base.args[1] * divisor, *expr.args[2:])
            nested = expr.func(*args)
        elif isinstance(base, ModularIndexing) and all(
            self._positive_integer(v) for v in base.args[1:]
        ):
            outer_modulus = expr.args[2] if isinstance(expr, ModularIndexing) else 1
            repeats = self._exact_quotient(
                base.args[2], divisor * outer_modulus, positive=True
            )
            if repeats is not None:
                modulus = expr.args[2] if isinstance(expr, ModularIndexing) else repeats
                nested = ModularIndexing(base.args[0], base.args[1] * divisor, modulus)
        if nested is not None:
            if isinstance(nested, (FloorDiv, ModularIndexing)):
                return self._rewrite_projection(nested, var_ranges)
            return nested
        division = self._divide_affine(base, divisor, var_ranges)
        quotient = FloorDiv(base, divisor)
        if division is not None and self._in_remainder_range(
            division[1], divisor, var_ranges
        ):
            quotient = division[0]
        if isinstance(expr, FloorDiv):
            return quotient
        modulus = expr.args[2]
        coefficient, tail = quotient.as_coeff_Mul()
        factor = abs(coefficient)
        if isinstance(factor, sympy.Integer) and factor > 1:
            smaller_modulus = self._exact_quotient(modulus, factor, positive=True)
            if smaller_modulus is not None:
                rest = tail if coefficient > 0 else -tail
                reduced = self._rewrite_expression(
                    ModularIndexing(rest, 1, smaller_modulus), var_ranges
                )
                return factor * reduced
        modular = self._divide_affine(quotient, modulus, var_ranges)
        if modular is not None and self._in_remainder_range(
            modular[1], modulus, var_ranges
        ):
            return modular[1]
        # Even when floor division remains, a redundant outer modulus can go.
        if self._in_remainder_range(base, divisor * modulus, var_ranges):
            if isinstance(quotient, (FloorDiv, ModularIndexing)):
                return self._rewrite_projection(quotient, var_ranges)
            return quotient
        if quotient != FloorDiv(base, divisor):
            return ModularIndexing(quotient, 1, modulus)
        return expr

    def _rewrite_extremum(self, expr, var_ranges):
        is_max = isinstance(expr, (Max, sympy.Max))

        def dominates(left, right):
            difference = left - right if is_max else right - left
            bounds = self._bounds(difference, var_ranges)
            return self._known(difference >= 0) or (
                bounds is not None and self._known(bounds[0] >= 0)
            )

        remaining = []
        for value in expr.args:
            if any(dominates(other, value) for other in remaining):
                continue
            remaining = [other for other in remaining if not dominates(value, other)]
            remaining.append(value)
        return expr.func(*remaining)

    def analyze_expression(self, expr, var_ranges, *, opaque_symbols=()):
        """Return the original and domain-aware rewritten index as an ExpressionRewrite."""
        original = sympy.sympify(expr)
        rewritten = self._rewrite_expression(
            original, var_ranges, opaque_symbols=opaque_symbols
        )
        return ExpressionRewrite(original, rewritten)

    def _rewrite_expression(self, expr, var_ranges, *, opaque_symbols=()):
        if opaque_symbols:
            # Indirect symbols come from tensor data. Do not use their capture
            # names, shape facts, or nonnegative Symbol assumptions as evidence.
            hidden = {symbol: sympy.Dummy(integer=True) for symbol in opaque_symbols}
            rewritten = self._rewrite_expression(expr.xreplace(hidden), var_ranges)
            return rewritten.xreplace(
                {dummy: symbol for symbol, dummy in hidden.items()}
            )

        return self._rewrite_value(expr, var_ranges, expr)

    def _rewrite_value(self, value, var_ranges, original):
        if not value.args:
            return self._normal_form(value)
        args = tuple(self._rewrite_value(arg, var_ranges, original) for arg in value.args)
        if isinstance(value, (FloorDiv, ModularIndexing)) and any(
            arg == 0 for arg in args[1:]
        ):
            self._fail(
                "DISPROVEN",
                "P3",
                "zero divisor or modulus in a reachable index",
                expr=original,
            )
        value = value if args == value.args else value.func(*args)
        # Community quotient/remainder reconstruction is a pure integer
        # identity. Its expression-only cache is safe after these radix
        # checks; it contains no domain-specific proof or mutable body.
        if isinstance(value, sympy.Add) and all(
            self._positive_integer(parameter)
            for projection in value.atoms(FloorDiv, ModularIndexing)
            for parameter in projection.args[1:]
        ):
            value = join_dimensions(value)
        if isinstance(value, (FloorDiv, ModularIndexing)):
            return self._rewrite_projection(value, var_ranges)
        if isinstance(value, (Max, Min, sympy.Max, sympy.Min)):
            return self._rewrite_extremum(value, var_ranges)
        return value

    def _fail(self, status, obligation, reason, domain=None, expr=None):
        raise _CannotAnalyze(
            AnalysisDiagnostic(
                status, obligation, reason, domain.name if domain else None, expr
            )
        )

    def _collect_node_domains(self, schedule):
        # Scheduling supplies a nonempty schedule with unique nodes and
        # balanced reduction regions. Reduction nodes stay in enabled regions.
        domains = []
        enabled, region = True, 0
        for node in schedule:
            if node is DisableReduction or node is EnableReduction:
                enabled = node is EnableReduction
                region += 1
                continue
            body = node._body
            assert isinstance(body, LoopBody) and body.indexing is None, (
                "expected an unbound original LoopBody"
            )
            ranges = tuple(
                tuple(sympy.sympify(v) for v in group) for group in node.get_ranges()
            )
            domain = _NodeDomain(
                node.get_name(),
                region,
                enabled,
                node.is_reduction(),
                ranges,
                tuple(body.iter_vars) + tuple(body.reduce_vars),
                tuple(
                    (key, sympy.sympify(expr))
                    for key, expr in body.indexing_exprs.items()
                ),
            )
            # SchedulerNode construction/loop updates and _use_loop_bodies keep
            # scheduler/body extents, iter/reduce variable order and axis counts
            # synchronized. Original extents are nonnegative integers under the
            # Inductor IR contract. Do not recheck those upstream invariants or
            # reject symbolic sizes because local type/range proofs are unknown.
            # New axes, divisors and remainder bounds are still proved separately.
            for role, group in zip(("spatial", "reduction"), ranges):
                # A zero product can be known without knowing which axis is
                # zero. An absent group has product 1, not an empty domain.
                numel = sympy.sympify(math.prod(group))
                if self._known(sympy.Eq(numel, 0)):
                    self._fail(
                        "UNSUPPORTED",
                        "P1",
                        f"empty {role} domain uses shared lowering; preserve its result events",
                        domain,
                        numel,
                    )
            domain = self._collect_semantics(body, domain)
            domains.append(domain)
        return domains

    def _collect_semantics(self, body, domain):
        """Read reachable FX blocks and recognized capture bindings, never replay.

        Ordinary value operations keep their graph, arguments and order. Only
        indirect shim bounds need additional coordinate substitutions.
        Primitive identification uses actual targets and community binder
        functions, not FX node-name substrings.
        """
        opaque = set(body.indirect_vars)
        # Standard capture and cloning preserve indexing entries, the masked
        # subblock tree and indirect symbol/bound/producer registration.
        blocks = {None: body.root_block, **body.subblocks}
        sites = {
            op: (name, i)
            for name, block in blocks.items()
            for i, op in enumerate(block.graph.nodes)
        }
        indirects = {}
        masked_blocks = {}
        operations = []
        access_index_names = {
            entry.index_name
            for usage in (
                MemoryUsageType.LOAD,
                MemoryUsageType.STORE,
                MemoryUsageType.STORE_REDUCTION,
                MemoryUsageType.CHECK_BOUNDS,
            )
            for entry in body.memory_usage[usage]
        }

        def is_get_index_call(op):
            fn = body.submodules.get(op.target) if op.op == "call_module" else None
            return (
                getattr(fn, "__self__", None) is body
                and getattr(fn, "__func__", None) is LoopBody.get_index
            )

        # Trace each binding independently. Two indices may share a producer
        # while only one is enclosed by an X- or R-dependent predicate.
        def source_index_names(*sources):
            pending = list(sources)
            visited = set()
            while pending:
                producer = pending.pop()
                if not isinstance(producer, torch.fx.Node) or producer in visited:
                    continue
                visited.add(producer)
                if is_get_index_call(producer):
                    yield producer.args[0]
                    continue
                pending.extend(producer.all_input_nodes)
                if producer in masked_blocks:
                    child_graph = blocks[masked_blocks[producer]].graph
                    pending.append(child_graph.output_node())

        def walk(name, predicates=()):
            for op in blocks[name].graph.nodes:
                site = sites[op]
                if op.op == "call_module":
                    if is_get_index_call(op):
                        continue
                    clone = getattr(body.submodules.get(op.target), "clone", None)
                    if not isinstance(clone, functools.partial):
                        self._fail(
                            "UNSUPPORTED",
                            "P4",
                            f"unknown submodule capture: {op.target}",
                            domain,
                        )
                    metadata = clone.keywords
                    if clone.func is LoopBody.bind_masked_shim:
                        child = metadata["name"]
                        masked_blocks[op] = child
                        operations.append((site, "masked"))
                        walk(child, (*predicates, op.args[0]))
                    elif clone.func is LoopBody.bind_set_indirect_shim:
                        symbol = metadata["var"]
                        size = sympy.sympify(metadata["size"])
                        sources = set(source_index_names(op.args[0]))
                        access_index_names.update(sources)
                        # Enclosing predicates constrain layout only. Coordinate
                        # scoring still counts just the producer's addresses.
                        sources.update(source_index_names(*predicates))
                        indirects[symbol] = _IndirectFact(
                            site,
                            op.target,
                            symbol,
                            size,
                            metadata["check"],
                            metadata["wrap_neg"],
                            frozenset(sources),
                        )
                        operations.append((site, "indirect"))
                    elif clone.func is LoopBody.bind_scan_shim:
                        if name is not None:
                            self._fail(
                                "UNSUPPORTED",
                                "P6",
                                "masked collective requires uniformity and completion proof",
                                domain,
                            )
                        operations.append((site, "scan"))
                    else:
                        self._fail(
                            "UNSUPPORTED",
                            "P4",
                            f"unknown submodule binder: {op.target}",
                            domain,
                        )
                elif op.op == "call_function":
                    if op.target is not operator.getitem:
                        self._fail(
                            "UNSUPPORTED",
                            "P6",
                            f"unsupported FX call_function: {op.target}",
                            domain,
                        )
                elif op.op == "call_method":
                    kind = op.target
                    if kind == "partial_accumulate":
                        self._fail(
                            "UNSUPPORTED",
                            "P6",
                            "partial_accumulate needs explicit original S/R roles",
                            domain,
                        )
                    if kind in ("reduction", "sort") and name is not None:
                        self._fail(
                            "UNSUPPORTED",
                            "P6",
                            "masked collective requires uniformity and completion proof",
                            domain,
                        )
                    if kind == "reduction":
                        kind = "reduction:" + op.args[3]
                    if kind in ("rand", "randn", "randint64", "rand_eager"):
                        # The logical counter (including rand_eager's tid) can
                        # have different projections from the store address.
                        access_index_names.update(source_index_names(op))
                        operations.append((site, kind))
                        continue
                    if kind == "store_reduction":
                        expr = body.indexing_exprs[op.args[2].args[0]]
                        if expr.free_symbols.intersection(opaque):
                            self._fail(
                                "UNSUPPORTED",
                                "P2",
                                "indirect reduction destination needs completion and alias proof",
                                domain,
                                expr,
                            )
                        reduction_vars = domain.variables[len(domain.ranges[0]) :]
                        if expr.free_symbols.intersection(reduction_vars):
                            self._fail(
                                "UNKNOWN",
                                "P2",
                                "reduction output may depend on reduction coordinates",
                                domain,
                                expr,
                            )
                    if (
                        kind == "store_reduction"
                        or kind.startswith("reduction:")
                        or kind in UNSUPPORTED_LINEAR_OPS
                    ):
                        operations.append((site, kind))
                elif op.op not in ("placeholder", "output"):
                    self._fail(
                        "UNSUPPORTED",
                        "P6",
                        f"unsupported FX operation: {op.op}",
                        domain,
                    )

        # The recursive closure would retain the FX body and all analyzer
        # caches until cyclic GC, even for an unmasked block.
        try:
            walk(None)
        finally:
            walk = None
        return dataclasses.replace(
            domain,
            indirects=tuple(indirects.values()),
            operations=tuple(dict.fromkeys(operations)),
            access_index_names=frozenset(access_index_names),
        )

    def _symbols(self, ranges, domains):
        used = set()
        for domain in domains:
            used.update(domain.variables)
            for expr in (
                *domain.ranges[0],
                *domain.ranges[1],
                *(v for _, v in domain.indexing),
                *(fact.size for fact in domain.indirects),
            ):
                used.update(expr.free_symbols)
        prefix = "_npu_coord_"
        while any(str(var).startswith(prefix) for var in used):
            prefix += "_"
        return tuple(
            tuple(
                sympy.Symbol(f"{prefix}{role}{i}", integer=True, nonnegative=True)
                for i in range(len(extents))
            )
            for role, extents in zip(("s", "r"), ranges)
        )

    def _reshape_indices(self, old, new, variables, domain):
        if len(old) == len(new) and all(
            self._known(sympy.Eq(a, b)) for a, b in zip(old, new)
        ):
            return variables
        if not self._known(sympy.Eq(math.prod(old), math.prod(new))):
            self._fail(
                "DISPROVEN"
                if self._known(sympy.Ne(math.prod(old), math.prod(new)))
                else "UNKNOWN",
                "P1",
                "ordered domains are not proven to have equal volume",
                domain,
            )
        if not all(self._positive_integer(v) for v in (*old, *new)):
            self._fail(
                "UNKNOWN",
                "P1",
                "ordered reshape requires proven-positive extents",
                domain,
            )
        # Ordered flatten/unflatten is a bijection for equal-volume positive
        # rectangular domains. Apply separately to S and R to preserve outputs.
        linear = sum(var * math.prod(new[i + 1 :]) for i, var in enumerate(variables))
        scope = dict(zip(variables, new))
        return tuple(
            self._rewrite_expression(
                (
                    FloorDiv(linear, math.prod(old[i + 1 :]))
                    if i == 0
                    else ModularIndexing(linear, math.prod(old[i + 1 :]), extent)
                ),
                scope,
            )
            for i, extent in enumerate(old)
        )

    def _anchor_binding(self, domain, kernel_ranges, symbols):
        space, reduction = kernel_ranges
        old_s, old_r = domain.ranges
        if domain.reduction:
            groups = ((0,), (1,))
        elif domain.enabled and self._known(
            sympy.Eq(math.prod(old_s), math.prod(space + reduction))
        ):
            groups = ((0, 1), ())
        elif (not reduction or not domain.enabled) and self._known(
            sympy.Eq(math.prod(old_s), math.prod(space))
        ):
            groups = ((0,), ())
        else:
            self._fail(
                "UNSUPPORTED",
                "P7",
                "pointwise domain does not fit its reduction region",
                domain,
            )
        indices = tuple(
            index
            for old, roles in zip((old_s, old_r), groups)
            for index in self._reshape_indices(
                old,
                sum((kernel_ranges[r] for r in roles), ()),
                sum((symbols[r] for r in roles), ()),
                domain,
            )
        )
        return groups, dict(zip(domain.variables, indices))

    def _finish_plan(
        self, domains, bindings, layout, normalized, diagnostics, simplify
    ):
        kernel_ranges = self._layout_ranges(layout)
        symbols = tuple(
            tuple(v for part in layout if part.role == role for v in part.variables)
            for role in (0, 1)
        )
        transform = {
            var: index
            for part in layout
            for var, index in zip(part.old_vars, part.indices)
        }
        unmodified_axes = all(var == index for var, index in transform.items())
        maps = []
        changed = False
        reuse = True
        for domain, (groups, binding) in zip(domains, bindings):
            new_ranges = tuple(
                sum((kernel_ranges[role] for role in roles), ()) for roles in groups
            )
            new_vars = tuple(
                sum((symbols[role] for role in roles), ()) for roles in groups
            )
            scope = dict(zip(sum(new_vars, ()), sum(new_ranges, ())))
            indices = (
                tuple(binding.values())
                if unmodified_axes
                else tuple(
                    simplify(domain.name, (), index.xreplace(transform), scope)
                    for index in binding.values()
                )
            )
            substitution = dict(zip(domain.variables, indices))
            opaque = tuple(fact.symbol for fact in domain.indirects)
            direct = domain.ranges == new_ranges and indices == sum(new_vars, ())

            def rewrite(original):
                base = normalized.get((domain.name, original))
                if base is None:
                    rewritten = original.xreplace(substitution)
                    if not direct:
                        rewritten = simplify(domain.name, opaque, rewritten, scope)
                else:
                    substituted = base.xreplace(transform)
                    rewritten = (
                        base
                        if substituted == base
                        else simplify(domain.name, opaque, substituted, scope)
                    )
                return ExpressionRewrite(original, rewritten)

            indexing = tuple(
                (name, rewrite(original)) for name, original in domain.indexing
            )
            indirects = tuple(
                IndirectBinding(
                    fact.site,
                    fact.target,
                    fact.symbol,
                    rewrite(fact.size),
                    fact.check,
                    fact.wrap_neg,
                    fact.source_index_names,
                )
                for fact in domain.indirects
            )
            changed |= domain.ranges != new_ranges or any(
                item.rewritten != item.original.xreplace(substitution)
                for item in itertools.chain(
                    (item for _, item in indexing), (item.size for item in indirects)
                )
            )
            reuse &= direct and not any(
                fact.size.free_symbols.intersection((*domain.variables, *opaque))
                for fact in domain.indirects
            )
            maps.append(
                NodeCoordinateMap(
                    domain.name,
                    domain.region,
                    *new_vars,
                    new_ranges,
                    indices,
                    indexing,
                    indirects,
                    domain.operations,
                    access_index_names=domain.access_index_names,
                )
            )
        return CoordinatePlan(
            "linearized" if changed else "identity",
            kernel_ranges,
            tuple(maps),
            tuple(dict.fromkeys(diagnostics)),
            reuse_original_bodies=reuse and not changed,
        )

    def _projection_cuts(self, extents, expressions, diagnostics, budget):
        """Find trailing-axis volumes from actual affine div/mod projections.

        d/gcd(coefficient,d) makes that axis' outer contribution divisible by d.
        It is only a candidate: the expression's remainder proof still decides
        whether a rewrite succeeds. ModularIndexing contributes both d and d*m.
        """
        # Each span has its own bindings. Within it, prove each projection
        # once per opaque scope and retain every owner for diagnostics.
        # Layout scoring still counts every original access.
        by_scope = {}
        for node_name, opaque, expression in expressions:
            for expr in expression.atoms(FloorDiv, ModularIndexing):
                projections = by_scope.setdefault(opaque, {})
                if expr not in projections:
                    budget.spend("projection")
                    projections[expr] = OrderedSet()
                projections[expr].add(node_name)

        proposals = {var: set() for var in extents}
        for opaque, projections in by_scope.items():
            for expr in sorted(projections, key=sympy.default_sort_key):
                owners = projections[expr]
                base, divisor = expr.args[:2]
                if any(
                    parameter.free_symbols.intersection(opaque)
                    for parameter in expr.args[1:]
                ):
                    diagnostics.extend(
                        AnalysisDiagnostic(
                            "UNSUPPORTED",
                            "P4",
                            "data-dependent radix retained as an opaque expression",
                            node_name,
                            expr,
                        )
                        for node_name in owners
                    )
                    continue
                terms = self._linear_terms(
                    base, tuple(var for var in extents if var in base.free_symbols)
                )
                if terms is None:
                    continue
                unproved_radices = [
                    parameter
                    for parameter in expr.args[1:]
                    if not self._positive_integer(parameter)
                ]
                if unproved_radices:
                    for parameter in unproved_radices:
                        status = (
                            "UNSUPPORTED"
                            if parameter.is_integer is False
                            or self._known(parameter <= 0)
                            else "UNKNOWN"
                        )
                        diagnostics.extend(
                            AnalysisDiagnostic(
                                status,
                                "P1",
                                "projection radix must be a positive integer",
                                node_name,
                                parameter > 0,
                            )
                            for node_name in owners
                        )
                    continue
                moduli = (divisor,)
                if isinstance(expr, ModularIndexing):
                    moduli += (divisor * expr.args[2],)
                for coefficient, var in terms:
                    if var not in proposals:
                        continue
                    for modulus in moduli:
                        cut = self._exact_quotient(
                            modulus, sympy.gcd(coefficient, modulus), positive=True
                        )
                        if (
                            cut is None
                            or cut == extents[var]
                            or self._known(sympy.Eq(cut, 1))
                        ):
                            continue
                        quotient = self._exact_quotient(
                            extents[var], cut, positive=True
                        )
                        if quotient is not None:
                            proposals[var].add(cut)
                        else:
                            relation = sympy.And(
                                sympy.Eq(Mod(extents[var], cut), 0),
                                extents[var] > 0,
                            )
                            status = (
                                "DISPROVEN"
                                if self._known(sympy.Not(relation))
                                else "UNKNOWN"
                            )
                            diagnostics.extend(
                                AnalysisDiagnostic(
                                    status,
                                    "P1",
                                    "split requires exact divisibility and a positive domain",
                                    node_name,
                                    relation,
                                )
                                for node_name in owners
                            )
        return proposals

    def _axis_factorizations(self, extent, cuts, max_rank, budget):
        """Enumerate divisibility chains in a finite set of observed boundaries.

        Boundaries 1,6,12,24 yield [24], [4,6], [2,12], and [2,2,6].
        Charge each chain before deduplication and each distinct split proof,
        including failed edges between incomparable symbolic boundaries.
        """
        boundaries = tuple(sorted(cuts, key=sympy.default_sort_key))

        @functools.cache
        def split(current, cut):
            budget.spend("split proof")
            if self._known(sympy.Eq(cut, current)):
                return None
            return self._exact_quotient(current, cut, positive=True)

        def chains(current, visited):
            budget.spend("factorization")
            yield (current,)
            if len(visited) >= max_rank:
                return
            for cut in boundaries:
                if cut in visited:
                    continue
                quotient = split(current, cut)
                if quotient is not None:
                    for tail in chains(cut, visited | {cut}):
                        yield (quotient, *tail)

        # Check the entire span using bounded tuples before allocating any
        # lane symbols or index rewrites for a search that cannot finish.
        try:
            return dict.fromkeys(chains(extent, {extent}))
        finally:
            # Break the recursive closure's reference to the split cache.
            chains = None

    @staticmethod
    def _layout_ranges(layout):
        return tuple(
            tuple(size for part in layout if part.role == role for size in part.ranges)
            for role in (0, 1)
        )

    @staticmethod
    def _layout_key(cost, ranges, anchor):
        return (
            cost,
            ranges != anchor,
            sum(map(len, ranges)),
            tuple(
                sympy.default_sort_key(-size)
                for group in ranges
                for size in reversed(group)
            ),
        )

    def _compare_layout_extents(self, left, right):
        left_extents = tuple(size for group in left for size in reversed(group))
        right_extents = tuple(size for group in right for size in reversed(group))
        for left_size, right_size in zip(left_extents, right_extents, strict=True):
            if self._known(sympy.Eq(left_size, right_size)):
                continue
            if self._known(left_size > right_size):
                return -1
            if self._known(left_size < right_size):
                return 1
            return None
        return 0

    def _region_options(
        self, identity, expressions, rewrite, diagnostics, limits, budget
    ):
        extents = {part.variables[0]: part.ranges[0] for part in identity}
        direct_cuts = self._projection_cuts(extents, expressions, diagnostics, budget)
        variables = tuple(extents)
        spans = set()
        for _, _, expression in expressions:
            for projection in expression.atoms(FloorDiv, ModularIndexing):
                for role in (0, 1):
                    positions = [
                        pos
                        for pos, part in enumerate(identity)
                        if part.role == role
                        and variables[pos] in projection.free_symbols
                    ]
                    if positions:
                        spans.add((positions[0], positions[-1] + 1))

        closures = []
        for start, stop in sorted(spans):
            if closures and start < closures[-1][1]:
                closures[-1] = (closures[-1][0], max(stop, closures[-1][1]))
            else:
                closures.append((start, stop))
        spans.update(closures)
        spans.update(
            (pos, pos + 1) for left, right in closures for pos in range(left, right)
        )
        # Each disjoint closure needs at least one Root, as does each
        # untouched axis. Reserve those Roots before expanding a span.
        available = list(limits)
        for part in identity:
            available[part.role] -= 1
        for start, stop in closures:
            available[identity[start].role] += stop - start - 1

        choices = [[part] for part in identity]
        for start, stop in sorted(spans):
            max_rank = available[identity[start].role] + 1
            if max_rank < 1 or (max_rank == 1 and stop == start + 1):
                continue
            old_vars = variables[start:stop]
            old_sizes = tuple(extents[var] for var in old_vars)
            if not all(self._positive_integer(size) for size in old_sizes):
                continue
            base = old_vars[0]
            total = sympy.prod(old_sizes)
            cuts = direct_cuts[base]
            if stop > start + 1:
                flat_indices = self._reshape_indices(old_sizes, (total,), (base,), None)
                mapping = dict(zip(old_vars, flat_indices))
                flat_scope = {
                    var: size for var, size in extents.items() if var not in mapping
                }
                flat_scope[base] = total
                relevant = (
                    (
                        owner,
                        opaque,
                        rewrite(owner, opaque, expr.xreplace(mapping), flat_scope),
                    )
                    for owner, opaque, expr in expressions
                    if expr.free_symbols.intersection(old_vars)
                )
                cuts = self._projection_cuts(
                    flat_scope, relevant, diagnostics, budget
                )[base]
            for shape in self._axis_factorizations(total, cuts, max_rank, budget):
                if shape == old_sizes:
                    continue
                lanes = tuple(
                    sympy.Symbol(f"{base}_part{pos}", integer=True, nonnegative=True)
                    for pos in range(len(shape))
                )
                try:
                    indices = self._reshape_indices(old_sizes, shape, lanes, None)
                except _CannotAnalyze as error:
                    diagnostics.append(error.diagnostic)
                    continue
                choices[start].append(
                    _AxisLayout(identity[start].role, old_vars, shape, lanes, indices)
                )
        return choices

    def _select_layout(
        self, identity, anchor, expressions, rewrite, diagnostics, root_limits
    ):
        limits = root_limits or (math.inf, math.inf)
        budget = _LayoutBudget(self.layout_budget)
        choices = self._region_options(
            identity, expressions, rewrite, diagnostics, limits, budget
        )
        extents = {part.variables[0]: part.ranges[0] for part in identity}
        variables = tuple(extents)
        boundaries = set(range(len(identity) + 1))
        for start, options in enumerate(choices):
            for part in options:
                boundaries.difference_update(
                    range(start + 1, start + len(part.old_vars))
                )
        changing = {
            var for options in choices for part in options[1:] for var in part.old_vars
        }
        decoded = {
            var
            for options in choices
            for part in options[1:]
            for var, index in zip(part.old_vars, part.indices)
            if index.has(FloorDiv, ModularIndexing)
        }
        items = []
        for owner, opaque, expr in expressions:
            if not expr.has(FloorDiv, ModularIndexing) and not decoded.intersection(
                expr.free_symbols
            ):
                continue
            positions = [
                pos
                for pos, var in enumerate(variables)
                if var in changing and var in expr.free_symbols
            ]
            if positions:
                boundaries.difference_update(range(positions[0] + 1, positions[-1] + 1))
                items.append((positions[0], owner, opaque, expr))

        minimum_ranks = [(0, 0)] * (len(identity) + 1)
        for start in reversed(range(len(identity))):
            minimum_ranks[start] = tuple(
                min(
                    (len(part.ranges) if part.role == role else 0)
                    + minimum_ranks[start + len(part.old_vars)][role]
                    for part in choices[start]
                )
                for role in (0, 1)
            )

        def combinations(choices, start, stop, ranks, states):
            states = tuple(
                state
                for state in states
                if all(
                    state[role] + ranks[role] + minimum_ranks[start][role]
                    <= limits[role]
                    for role in (0, 1)
                )
            )
            if not states:
                return
            if start == stop:
                yield (), states
                return
            for part in choices[start]:
                next_ranks = tuple(
                    ranks[role] + (len(part.ranges) if part.role == role else 0)
                    for role in (0, 1)
                )
                for tail, feasible_states in combinations(
                    choices, start + len(part.old_vars), stop, next_ranks, states
                ):
                    yield (part, *tail), feasible_states

        symbolic_order = any(size.free_symbols for group in anchor for size in group)
        frontier = {(0, 0, True): (0, {((), ()): ()})}
        boundaries = sorted(boundaries)
        for start, stop in zip(boundaries, boundaries[1:]):
            scored = [
                (owner, opaque, expr)
                for pos, owner, opaque, expr in items
                if start <= pos < stop
            ]
            # Reserve every extension of tied symbolic prefixes before
            # scoring this component. Only keep references to feasible parts.
            candidates = []
            for component, states in combinations(choices, start, stop, (0, 0), frontier):
                budget.spend(
                    "combination", sum(len(frontier[state][1]) for state in states)
                )
                candidates.append((component, states))
            for pos in range(start, stop):
                choices[pos].clear()

            next_frontier = {}
            for component, states in candidates:
                mapping = {
                    var: idx
                    for part in component
                    for var, idx in zip(part.old_vars, part.indices)
                }
                scope = {
                    **extents,
                    **{
                        var: size
                        for part in component
                        for var, size in zip(part.variables, part.ranges)
                    },
                }
                cost = 0
                for owner, opaque, expr in scored:
                    substituted = expr.xreplace(mapping)
                    value = (
                        expr
                        if expr == substituted
                        else rewrite(owner, opaque, substituted, scope)
                    )
                    cost += sum(
                        1 + int(isinstance(atom, ModularIndexing) and atom.args[1] != 1)
                        for atom in value.atoms(FloorDiv, ModularIndexing)
                        if atom.free_symbols.intersection(scope)
                    )
                for state in states:
                    prior_cost, prefixes = frontier[state]
                    score = prior_cost + cost
                    for prefix in prefixes.values():
                        layout = prefix + component
                        ranges = self._layout_ranges(layout)
                        ranks = tuple(map(len, ranges))
                        matches = all(
                            group == original[: len(group)]
                            for group, original in zip(ranges, anchor)
                        )
                        next_state = (*ranks, matches)
                        previous = next_frontier.get(next_state)
                        if previous is None or score < previous[0]:
                            next_frontier[next_state] = (score, {ranges: layout})
                        elif score == previous[0]:
                            layouts = previous[1]
                            if symbolic_order:
                                layouts.setdefault(ranges, layout)
                            elif self._layout_key(score, ranges, anchor) < self._layout_key(
                                score, next(iter(layouts)), anchor
                            ):
                                next_frontier[next_state] = (score, {ranges: layout})
            frontier = next_frontier
        if not frontier:
            self._fail(
                "UNSUPPORTED",
                "root_rank",
                "no projection-driven layout fits the Root limits",
            )
        # Compare symbolic extents only for layouts tied on cost, anchor
        # preference and rank. Check the deterministic tie-break winner first.
        best_score = min(
            (score, ranges != anchor, sum(map(len, ranges)))
            for score, layouts in frontier.values()
            for ranges in layouts
        )
        finalists = [
            (ranges, layout)
            for score, layouts in frontier.values()
            for ranges, layout in layouts.items()
            if (score, ranges != anchor, sum(map(len, ranges))) == best_score
        ]
        finalists.sort(key=lambda item: self._layout_key(best_score[0], item[0], anchor))
        for ranges, layout in finalists:
            if not symbolic_order:
                return layout
            for other, _ in finalists:
                if other == ranges:
                    continue
                budget.spend("symbolic comparison")
                if self._compare_layout_extents(other, ranges) == -1:
                    break
            else:
                return layout
        raise AssertionError("cyclic symbolic layout order")

    def build_best_plan(
        self, node_schedule, *, root_limits=None
    ) -> CoordinatePlan | AnalysisDiagnostic:
        try:
            domains = self._collect_node_domains(node_schedule)
            anchor = next(
                (domain for domain in domains if domain.reduction), domains[0]
            ).ranges
            symbols = self._symbols(anchor, domains)
            bindings = [
                self._anchor_binding(domain, anchor, symbols) for domain in domains
            ]
            scope = dict(zip(sum(symbols, ()), sum(anchor, ())))
            identity = tuple(
                _AxisLayout(role, (var,), (scope[var],), (var,), (var,))
                for role, group in enumerate(symbols)
                for var in group
            )

            @functools.lru_cache(maxsize=128)
            def cached(opaque, expr, active_ranges):
                return self._rewrite_expression(
                    expr, dict(active_ranges), opaque_symbols=opaque
                )

            def rewrite(owner, opaque, expr, ranges):
                # Identical projections share a result. Attach the owner on failure.
                active_ranges = tuple(
                    (var, size) for var, size in ranges.items() if var in expr.free_symbols
                )
                try:
                    return cached(opaque, expr, active_ranges)
                except _CannotAnalyze as error:
                    raise _CannotAnalyze(
                        dataclasses.replace(error.diagnostic, node_name=owner)
                    ) from error

            expressions = []
            normalized = {}
            for domain, (_, binding) in zip(domains, bindings):
                opaque = tuple(fact.symbol for fact in domain.indirects)
                for original in itertools.chain(
                    (
                        expr
                        for name, expr in domain.indexing
                        if name in domain.access_index_names
                    ),
                    (fact.size for fact in domain.indirects),
                ):
                    value = rewrite(
                        domain.name, opaque, original.xreplace(binding), scope
                    )
                    normalized[domain.name, original] = value
                    expressions.append((domain.name, opaque, value))
            diagnostics = []
            layout = identity
            exceeds_limits = root_limits and any(
                len(group) > limit for group, limit in zip(anchor, root_limits)
            )
            if any(
                atom.free_symbols.intersection(scope)
                for _, _, expr in expressions
                for atom in expr.atoms(FloorDiv, ModularIndexing)
            ):
                try:
                    layout = self._select_layout(
                        identity, anchor, expressions, rewrite, diagnostics, root_limits
                    )
                except _LayoutBudgetExceeded as error:
                    # Discard partial rankings. Finalize the validated anchor
                    # only if it meets the same Root limits as any other layout.
                    diagnostic = AnalysisDiagnostic(
                        "UNKNOWN",
                        "layout_budget",
                        f"layout budget {self.layout_budget} exhausted during {error}",
                    )
                    if exceeds_limits:
                        return diagnostic
                    diagnostics = [diagnostic]
            elif exceeds_limits:
                self._fail(
                    "UNSUPPORTED", "root_rank", "original axes exceed the Root limits"
                )
            return self._finish_plan(
                domains, bindings, layout, normalized, diagnostics, rewrite
            )
        except _CannotAnalyze as error:
            return error.diagnostic
