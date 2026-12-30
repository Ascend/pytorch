"""Independent domain/ownership oracle for construction-time Root candidates."""

import collections
import contextlib
import dataclasses
import itertools
import math
from types import SimpleNamespace
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.codegen.simd import DisableReduction, EnableReduction, SIMDKernelFeatures
from torch._inductor.loop_body import LoopBody, LoopBodyBlock, MemoryUsageType
from torch._inductor.virtualized import V, ops
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing

from torch_npu._inductor.codegen.access_facts import (
    AxisStride,
    analyze_access_strides,
    bind_indirect_axes,
    has_segmented_reduction_input,
)
from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor.codegen.codegen_contracts import (
    AnalysisDiagnostic,
    CoordinatePlan,
)
from torch_npu._inductor.codegen.split_tiling import (
    CannotPlanRoots,
    SplitTiling,
    _AxisSelection,
    _BoundAccesses,
    _has_contiguous_reduction,
    _low_axis_ids,
    _single_reduction_axes,
)
from torch_npu._inductor.codegen.loop_body import reindex_loop_body
import test_linear_codegen_axis_analysis as fixtures
from test_linear_codegen_axis_coverage import integer_value


def plan_for(space=(), reduction=()):
    return CoordinatePlan(
        "identity",
        (tuple(map(sympy.sympify, space)), tuple(map(sympy.sympify, reduction))),
        (),
    )


def config_for(candidate, program=5, vector=2):
    result = {}
    for execution in candidate.roots:
        for block, value in (
            (execution.program_block, program),
            (execution.vector_block, vector),
        ):
            if isinstance(block, sympy.Symbol):
                result[block] = value
    return result


def execute_domain(candidate, parameters, shapes=None):
    """Interpret only the proposed ownership/block/decode records.

    No production planning helper or body mapping is used to construct the
    expected domain. Each event labels its output coordinates, R coordinates
    and owning program, allowing both coverage and cross-program R checks.
    """
    values = {**(shapes or {}), **parameters}

    def value(expression):
        return integer_value(sympy.sympify(expression), values)

    executions = {r.axis_id: r for r in candidate.roots}
    counts = collections.Counter()
    owners = collections.defaultdict(set)
    grid = sorted(
        (r for r in candidate.roots if r.grid_dim is not None), key=lambda r: r.grid_dim
    )
    for pids in itertools.product(*(range(value(r.program_count)) for r in grid)):
        programs = {r.axis_id: pid for r, pid in zip(grid, pids)}
        positions = []
        for root in candidate.roots:
            execution = executions[root.axis_id]
            extent = value(root.extent)
            if execution.program_block is None:
                start, end = 0, extent
            else:
                pblock = value(execution.program_block)
                start = programs[root.axis_id] * pblock
                end = min(start + pblock, extent)
            if execution.traversal == "scalar":
                positions.append(list(range(start, end)))
            else:
                vblock = value(execution.vector_block)
                tiles = (
                    [start]
                    if execution.traversal == "whole"
                    else range(start, end, value(execution.loop_step))
                )
                positions.append(
                    [
                        base + lane
                        for base in tiles
                        for lane in range(vblock)
                        if base + lane < end
                    ]
                )
        for point in itertools.product(*positions):
            root_values = dict(
                zip(
                    (root.index for root in candidate.roots),
                    map(sympy.Integer, point),
                )
            )
            logical = tuple(
                value(binding.index.xreplace(root_values))
                for binding in candidate.roots
            )
            ns = sum(axis.role == "spatial" for axis in candidate.roots)
            counts[logical] += 1
            owners[logical[:ns]].add(pids)
    return counts, owners


class TestBlockContracts(unittest.TestCase):
    def test_large_integer_block_never_rounds_via_float(self):
        value = 2**100 + 1
        sizevars = SizeVarAllocator()
        coordinate = plan_for((value,))
        roots = SplitTiling.build_roots(coordinate, sizevars)
        selection = _AxisSelection(("s:0",), (), ("s:0",), ("s:0",))
        plan = SplitTiling.build_execution(roots, selection)
        self.assertEqual(plan.roots[0].vector_block, value)


class TestSelectionMigration(unittest.TestCase):
    def setUp(self):
        self.sizevars = SizeVarAllocator()
        self.exit_stack = contextlib.ExitStack()
        self.addCleanup(self.exit_stack.close)

    def selection(
        self,
        plan,
        *,
        accesses=None,
        cores=56,
        contiguous=False,
        persistent=False,
        no_loop=True,
        axis_element_bytes=None,
    ):
        extents = sum(plan.kernel_ranges, ())
        symbols = sympy.symbols(f"c0:{len(extents)}", integer=True, nonnegative=True)
        if accesses is None:
            accesses = (
                sum(
                    symbol * sympy.prod(extents[i + 1 :])
                    for i, symbol in enumerate(symbols)
                ),
            )
        elif callable(accesses):
            accesses = accesses(symbols)
        return SplitTiling.select_axes(
            plan,
            accesses,
            symbols,
            self.sizevars,
            vector_core_count=cores,
            contiguous_reduction=contiguous,
            persistent_reduction=persistent,
            enable_no_loop=no_loop,
            axis_element_bytes=axis_element_bytes,
        )

    def candidate(self, plan, *, selection=None, **blocks):
        selection = selection or self.selection(plan)
        group = SplitTiling.build_roots(plan, self.sizevars)
        return SplitTiling.build_execution(group, selection, **blocks)

    def assert_domain(self, candidate, plan, shapes=None, parameters=None):
        sizes = [integer_value(s, shapes or {}) for s in sum(plan.kernel_ranges, ())]
        expected = collections.Counter(itertools.product(*(range(s) for s in sizes)))
        actual, owners = execute_domain(
            candidate, parameters or config_for(candidate), shapes
        )
        self.assertEqual(actual, expected)
        self.assertTrue(all(len(programs) == 1 for programs in owners.values()))

    def test_multi_reduction_whole_axes_follow_vector_layout_and_split(self):
        plan = plan_for((8, 4), (32, 16))
        spatial = ("s:0", "s:1")
        reduction = ("r:0", "r:1")
        # Persistent R makes a whole s:1 cost 4 * 32 * 16 * 4 bytes, over 4 KiB.
        for cores, contiguous, persistent, split, vector, whole in (
            (4, False, False, ("s:0",), reduction, ()),
            (4, True, False, ("s:0",), spatial + reduction, ("s:1",)),
            (4, True, True, ("s:0",), spatial + reduction, reduction),
            (56, True, False, spatial, spatial + reduction, ()),
        ):
            with self.subTest(cores=cores, contiguous=contiguous, persistent=persistent):
                selection = self.selection(
                    plan, cores=cores, contiguous=contiguous, persistent=persistent,
                )
                self.assertEqual(selection.split_axes, split)
                self.assertEqual(selection.vector_axes, vector)
                self.assertEqual(selection.whole_axes, whole)

    def test_low_stride_conflicts_follow_old_fallback_rule(self):
        plan = plan_for((64, 32))
        selection = self.selection(
            plan, accesses=lambda x: (x[0] + 64 * x[1], 32 * x[0] + x[1])
        )
        x, y = sympy.symbols("x y")
        self.assertEqual(
            _low_axis_ids((x + 64 * y, 32 * x + y), (("s:0", x), ("s:1", y))),
            ("s:0", "s:1"),
        )
        self.assertEqual(selection.vector_axes, ("s:0", "s:1"))

    def test_projected_and_nonlinear_terms_are_not_unit_stride(self):
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        axes = (("s:0", x), ("s:1", y))
        for term in (
            FloorDiv(x, 2), FloorDiv(x, 4), ModularIndexing(x, 1, 4),
            ModularIndexing(x, 2, 8), sympy.Max(x, 1), sympy.Min(x, 1), x**2,
        ):
            with self.subTest(term=term):
                self.assertEqual(_low_axis_ids((term,), axes), ())
                self.assertEqual(_low_axis_ids((x + term, y), axes), ("s:1",))
                self.assertEqual(_low_axis_ids((x + term,), axes), ("s:0",))

    def test_low_axis_uses_expanded_terms_without_identity(self):
        x, y = sympy.symbols("x y", integer=True, nonnegative=True)
        axes = (("s:0", x), ("s:1", y))
        self.assertEqual(_low_axis_ids((Identity(x),), axes), ("s:0",))
        self.assertEqual(_low_axis_ids((Identity(FloorDiv(x, 2)),), axes), ())
        index = sympy.Mul(2, x + y, evaluate=False) - x
        self.assertEqual(_low_axis_ids((index,), axes), ("s:0",))

    def test_split_prefers_projected_axis_over_unit_stride_axis(self):
        selection = self.selection(
            plan_for((64, 64)), cores=32, accesses=lambda axes: (axes[0] + FloorDiv(axes[1], 2),)
        )
        self.assertEqual(selection.split_axes, ("s:1",))

    def test_reduction_adjacency_follows_read_stride_order(self):
        roots = SplitTiling.build_roots(plan_for((4,), (6, 6)), self.sizevars)
        s, r0, r1 = (root.index for root in roots)
        cases = (
            ("row_major", 36 * s + 6 * r0 + r1, True),
            ("transposed_r", 36 * s + r0 + 6 * r1, True),
            ("strided_r", 72 * s + 12 * r0 + 2 * r1 + 3, True),
            ("outer_r", s + 24 * r0 + 4 * r1, True),
            ("negative_stride", 36 * s + 6 * r0 + 5 - r1, True),
            ("separated_r", 6 * s + 24 * r0 + r1, False),
            ("broadcast_r", 36 * s + r0, False),
            ("spatial_only", s, False),
            ("nonlinear_r", 36 * s + r0 * r1, False),
            ("projected_r", 36 * s + 6 * ModularIndexing(r0, 1, 3) + r1, False),
            ("projected_s", 36 * ModularIndexing(s, 1, 3) + 6 * r0 + r1, True),
        )
        for name, index, expected in cases:
            with self.subTest(layout=name):
                self.assertEqual(
                    _has_contiguous_reduction((index,), roots, self.sizevars), expected,
                )
        self.assertFalse(_has_contiguous_reduction((), roots, self.sizevars))
        self.assertFalse(_has_contiguous_reduction((r0, r1), roots, self.sizevars))
        self.assertTrue(_has_contiguous_reduction((r0, 6 * r0 + r1), roots, self.sizevars))
        for reduction in ((), (6,)):
            roots = SplitTiling.build_roots(plan_for((4,), reduction), self.sizevars)
            self.assertFalse(_has_contiguous_reduction((s + r0,), roots, self.sizevars))
            self.assertFalse(_has_contiguous_reduction((s + r0,), roots, self.sizevars, from_store=True))

    def test_symbolic_reduction_stride_order_uses_existing_hints(self):
        roots = SplitTiling.build_roots(plan_for((4,), (6, 6)), self.sizevars)
        s, r0, r1 = (root.index for root in roots)
        stride = sympy.Symbol("stride", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[stride] = sympy.Integer(2)
        guards = tuple(self.sizevars.shape_env.guards)
        for index, expected in (
            (stride * (36 * s + 6 * r0 + r1), True),
            (stride * (6 * s + 24 * r0 + r1), False),
        ):
            with self.subTest(index=index):
                self.assertEqual(
                    _has_contiguous_reduction((index,), roots, self.sizevars), expected,
                )
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_store_adjacency_requires_known_strides_across_rows_and_reductions(self):
        rows, stride = sympy.symbols("rows stride", integer=True, positive=True)
        roots = SplitTiling.build_roots(plan_for((rows,), (6, 6)), self.sizevars)
        s, r0, r1 = (root.index for root in roots)
        guards = tuple(self.sizevars.shape_env.guards)
        for index, expected in (
            (36 * s + 6 * r0 + r1, True),
            (36 * s + 6 * r0, False),  # missing R
            (6 * r0 + r1, False),  # missing row
            (36 * ModularIndexing(s, 1, 3) + 6 * r0 + r1, False),
            (stride * s + 6 * r0 + r1, False),  # unknown row stride
        ):
            with self.subTest(index=index):
                self.assertEqual(
                    _has_contiguous_reduction((index,), roots, self.sizevars, from_store=True),
                    expected,
                )
        self.sizevars.shape_env.backed_var_to_val[stride] = sympy.Integer(36)
        self.assertTrue(_has_contiguous_reduction(
            (stride * s + 6 * r0 + r1,), roots, self.sizevars, from_store=True,
        ))
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_multisymbol_low_axis_uses_declared_axis_order(self):
        for names in ("a z", "z a", "_root_s0 _root_s1"):
            with self.subTest(names=names):
                x, y = sympy.symbols(names, integer=True, nonnegative=True)
                accesses = (x, y, x * y)
                self.assertEqual(
                    _low_axis_ids(accesses, (("s:0", x), ("s:1", y))), ("s:1",)
                )
                self.assertEqual(
                    _low_axis_ids(accesses, (("s:1", y), ("s:0", x))), ("s:0",)
                )

    def test_vector_choice_is_access_driven_and_can_be_non_suffix(self):
        plan = plan_for((8, 4), (4, 8))
        selection = self.selection(
            plan, accesses=lambda x: (x[0] + 128 * x[1] + 4096 * x[2] + 16384 * x[3],)
        )
        self.assertEqual(selection.vector_axes, ("s:0", "r:0", "r:1"))
        candidate = self.candidate(plan, selection=selection)
        self.assertIsNone(candidate.roots[1].tensor_dim)
        self.assertEqual(candidate.roots[1].traversal, "scalar")
        self.assertEqual(candidate.roots[1].loop_step, 1)
        self.assert_domain(candidate, plan)

    def test_program_split_uses_core_utilization_and_prefers_non_low_axes(self):
        plan = plan_for((256, 32))
        selection = self.selection(plan, cores=56)
        self.assertEqual(selection.split_axes, ("s:0",))
        self.assertEqual(selection.vector_axes, ("s:0", "s:1"))
        self.assertEqual(selection.whole_axes, ("s:1",))
        candidate = self.candidate(plan, selection=selection)
        self.assertEqual(
            tuple(r.axis_id for r in candidate.roots if r.grid_dim is not None),
            ("s:0",),
        )
        self.assertIsNone(candidate.roots[1].program_block)
        self.assert_domain(candidate, plan)

    def test_split_stops_only_above_eighty_percent_utilization(self):
        # Ten cores need at least nine points per wave. The eleventh
        # point starts a second wave, so the second axis participates again.
        for rows, splits in ((9, 2), (10, 1), (11, 2), (15, 2), (16, 2), (17, 2), (18, 1)):
            with self.subTest(rows=rows):
                selection = self.selection(plan_for((rows, 32)), cores=10)
                self.assertEqual(selection.split_axes, ("s:0", "s:1")[:splits])

    def test_split_grid_follows_logical_order_after_selecting_inner_axis_first(self):
        plan = plan_for((4, 8))
        selection = self.selection(plan, cores=16, accesses=lambda x: (x[0] + 4 * x[1],))
        execution = self.candidate(plan, selection=selection)
        self.assertEqual(tuple(root.grid_dim for root in execution.roots), (0, 1))
        self.assert_domain(execution, plan)

    def single_reduction_order(self, roots, reads, stores):
        analyzer = NPUAxisAnalyzer(self.sizevars)
        variables = tuple(root.index for root in roots)
        return _single_reduction_axes(
            _BoundAccesses(roots, []),
            [analyze_access_strides(index, variables, {}, analyzer) for index in reads],
            [analyze_access_strides(index, variables, {}, analyzer) for index in stores],
            analyzer,
        )

    def test_reduction_stride_pairs(self):
        x, r, indirect = sympy.symbols("x r indirect", integer=True, nonnegative=True)
        pitch = sympy.Symbol("pitch", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[pitch] = sympy.Integer(3)
        analyzer = NPUAxisAnalyzer(self.sizevars)
        guards = tuple(self.sizevars.shape_env.guards)
        strides = {
            AxisStride.BROADCAST: 0, AxisStride.CONTIGUOUS: 1,
            AxisStride.STRIDED: 8, AxisStride.SPECIAL: -1, AxisStride.UNKNOWN: pitch,
        }
        for r_kind, x_kind in itertools.product(strides, repeat=2):
            index = strides[r_kind] * r + strides[x_kind] * x
            for dependencies in ((), (x,), (r,), (x, r)):
                with self.subTest(r=r_kind, x=x_kind, dependencies=dependencies):
                    fact = analyze_access_strides(
                        512 * indirect + index, (x, r), {indirect: dependencies}, analyzer,
                    )
                    self.assertEqual(fact.kinds[r], AxisStride.UNKNOWN if r in dependencies else r_kind)
                    self.assertEqual(fact.kinds[x], AxisStride.UNKNOWN if x in dependencies else x_kind)
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_single_reduction_read_combinations(self):
        roots = SplitTiling.build_roots(plan_for((32,), (17,)), self.sizevars)
        x, r = (root.index for root in roots)
        for has_r, has_x, strided in itertools.product((False, True), repeat=3):
            with self.subTest(r=has_r, x=has_x, strided=strided):
                reads = [x, r]
                if has_r:
                    reads.append(17 * x + r)
                if has_x:
                    reads.append(32 * r + x)
                if strided:
                    reads.append(64 * r + 2 * x)
                expected = ("r:0", "s:0") if has_x and not has_r else None
                self.assertEqual(self.single_reduction_order(roots, reads, (x,)), expected)
                self.assertEqual(self.single_reduction_order(roots, reversed(reads), (x,)), expected)

    def test_single_reduction_position_follows_full_order_or_local_pair(self):
        roots = SplitTiling.build_roots(plan_for((8, 128), (8,)), self.sizevars)
        y, x, r = (root.index for root in roots)
        store = 128 * y + x
        for address, expected in (
            (1024 * r + 128 * y + x, ("r:0", "s:0", "s:1")),
            (1024 * y + 128 * r + x, ("s:0", "r:0", "s:1")),
            (128 * r + x, ("s:0", "r:0", "s:1")),
        ):
            with self.subTest(address=address):
                self.assertEqual(self.single_reduction_order(roots, (address,), (store,)), expected)

    def test_single_reduction_crosses_only_the_common_spatial_suffix(self):
        roots = SplitTiling.build_roots(plan_for((16, 4, 32), (8,)), self.sizevars)
        z, y, x, r = (root.index for root in roots)
        store = 128 * z + 32 * y + x
        rzyx = 2048 * r + store
        zryx = 1024 * z + 128 * r + 32 * y + x
        zyrx = 1024 * z + 256 * y + 32 * r + x
        for reads, expected in (
            ((rzyx, zryx, 32 * r + x), ("s:0", "r:0", "s:1", "s:2")),
            ((rzyx, zryx, zyrx), ("s:0", "s:1", "r:0", "s:2")),
            ((rzyx, zryx, 8 * x + r), None),
            ((rzyx, zryx, 2048 * r + 512 * y + 32 * z + x), None),
        ):
            for order in itertools.permutations(reads):
                with self.subTest(reads=order):
                    self.assertEqual(self.single_reduction_order(roots, order, (store,)), expected)

    def test_single_reduction_merges_only_proven_stride_relations(self):
        roots = SplitTiling.build_roots(plan_for((16, 4, 32), (8,)), self.sizevars)
        z, y, x, r = (root.index for root in roots)
        store = 128 * z + 32 * y + x
        pitch = sympy.Symbol("pitch", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[pitch] = sympy.Integer(128)
        guards = tuple(self.sizevars.shape_env.guards)
        # The hint suggests ZRYX. Only the last pitch proves R can cross Y.
        for stride, expected in (
            (pitch, None),
            (pitch + 1, ("s:0", "s:1", "r:0", "s:2")),
            (pitch + 32, ("s:0", "r:0", "s:1", "s:2")),
        ):
            reads = (2048 * r + store, 1024 * z + stride * r + 32 * y + x)
            with self.subTest(stride=stride):
                self.assertEqual(self.single_reduction_order(roots, reads, (store,)), expected)
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_single_reduction_broadcast_reads_follow_full_store(self):
        roots = SplitTiling.build_roots(plan_for((3, 4, 36), (100,)), self.sizevars)
        z, y, x, r = (root.index for root in roots)
        row = 4 * z + y
        reads = (row, 100 * row + r, 100 * z + r, x)
        full = 3600 * row + 36 * r + x
        compact = 36 * row + x
        expected = ("s:0", "s:1", "r:0", "s:2")
        for stores in ((full, full), (full, compact), (compact, full)):
            with self.subTest(stores=stores):
                self.assertEqual(self.single_reduction_order(roots, reads, stores), expected)

        for name, inputs, stores in (
            ("compact only", reads, (compact,)),
            ("R without X", reads, (2 * r, compact)),
            ("R-contiguous input", (*reads, 100 * x + r), (full,)),
            ("conflicting output", reads, (full, 100 * x + r)),
            ("incompatible outer order", reads, (full, 432 * r + compact)),
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.single_reduction_order(roots, inputs, stores))

    def test_contiguous_outer_reduction_requires_compatible_accesses(self):
        roots = SplitTiling.build_roots(plan_for((1024, 128), (8,)), self.sizevars)
        y, x, r = (root.index for root in roots)
        read = 4096 * y + 512 * r + x
        store = 128 * y + x
        # Partial reads, including a broadcast in X, do not vote on R placement.
        expected = ("s:0", "r:0", "s:1")
        self.assertEqual(self.single_reduction_order(roots, (read, read + 1, r), (store,)), expected)
        # YRX and RYX both put R outside X. The output still uses YX.
        other = 131072 * r + 128 * y + x
        for reads in ((read, other), (other, read), (other, read, other)):
            self.assertEqual(self.single_reduction_order(roots, reads, (store,)), expected)
        self.assertEqual(self.single_reduction_order(roots, (store,), (read,)), expected)
        dynamic_batch = SplitTiling.build_roots(
            plan_for((sympy.Symbol("s0", integer=True, positive=True), 128), (8,)),
            self.sizevars,
        )
        self.assertEqual(self.single_reduction_order(dynamic_batch, (read,), (store,)), expected)
        for name, reads, stores in (
            ("conflicting input", (read, 1024 * y + 8 * x + r), ()),
            ("conflicting store with mixed reads", (read, other), (y + 1024 * x,)),
            ("conflicting store", (read,), (y + 1024 * x,)),
            ("indistinguishable strides", (read,), (y + x,)),
            ("projected", (read,), (ModularIndexing(x, 2, 7),)),
            ("nonlinear", (read + r * y,), ()),
            ("negative stride", (4096 * y - 128 * r + x,), ()),
            ("negative weight stride", (read, -r), (store,)),
            ("strided partial input", (read, 2 * x), ()),
        ):
            with self.subTest(name=name):
                self.assertIsNone(self.single_reduction_order(roots, reads, stores))

    def test_outer_reduction_accepts_symbolic_and_unaligned_rows_without_guards(self):
        width, step = sympy.symbols("s0 s1", integer=True, positive=True)
        unhinted = sympy.Symbol("pitch", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val.update({width: 127, step: 1})
        guards = tuple(self.sizevars.shape_env.guards)
        for extent, pitch in ((127, 127), (128, 129), (width, width), (width, width + 2)):
            with self.subTest(extent=extent, pitch=pitch):
                roots = SplitTiling.build_roots(plan_for((1024, extent), (8,)), self.sizevars)
                y, x, r = (root.index for root in roots)
                read = (8 * y + r) * pitch + x + 1
                store = extent * y + x
                # An X-broadcast weight accepts either a unit or a larger
                # positive R pitch, regardless of its current hint.
                for reads in ((read,), (read, step * r), (read, width * r), (read, unhinted * r)):
                    self.assertEqual(
                        self.single_reduction_order(roots, reads, (store,)),
                        ("s:0", "r:0", "s:1"),
                    )
                # A hint of one does not establish a contiguous inner axis.
                strided = read - x + step * x
                self.assertIsNone(self.single_reduction_order(roots, (strided,), (store,)))
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_scalar_outer_can_loop_inside_program(self):
        plan = plan_for((4, 7), (2, 3))
        selection = self.selection(plan, cores=1)
        self.assertNotIn("s:1", selection.vector_axes)
        self.assertNotIn("s:1", selection.split_axes)
        candidate = self.candidate(plan, selection=selection)
        scalar = candidate.roots[1]
        self.assertIsNone(scalar.vector_block)
        self.assertIsNone(scalar.program_block)
        self.assertIn("s:1", candidate.loop_order)
        self.assert_domain(candidate, plan)

    def test_whole_policy_retains_four_kib_limit_and_dynamic_loop(self):
        for extent, whole in ((1023, True), (1024, True), (1025, False)):
            with self.subTest(extent=extent):
                plan = plan_for((256, extent))
                selection = self.selection(plan)
                self.assertEqual(selection.whole_axes, ("s:1",) if whole else ())
                self.assertEqual(selection.split_axes, ("s:0",))
        n = sympy.Symbol("N", integer=True, positive=True)
        plan = plan_for((256, n))
        selection = self.selection(plan)
        self.assertNotIn("s:1", selection.whole_axes)

    def test_whole_budget_uses_the_selected_split_axis(self):
        plan = plan_for((2048, 256))
        for split_bytes, expected_whole in ((2, ("s:0",)), (4, ())):
            with self.subTest(split_bytes=split_bytes):
                selection = self.selection(
                    plan,
                    accesses=lambda x: (x[0] + 2048 * x[1],),
                    axis_element_bytes={"s:0": 8, "s:1": split_bytes},
                )
                self.assertEqual(selection.split_axes, ("s:1",))
                self.assertEqual(selection.whole_axes, expected_whole)

    def test_root_binding_preserves_every_axis_without_decode(self):
        plan = plan_for((4, 6), (3, 5))
        group = SplitTiling.build_roots(plan, self.sizevars)
        self.assertEqual(tuple(r.extent for r in group), (4, 6, 3, 5))
        self.assertEqual(
            tuple(r.axis_id for r in group),
            ("s:0", "s:1", "r:0", "r:1"),
        )
        for root in group:
            self.assertFalse(root.index.has(FloorDiv, ModularIndexing))
        expected_tiling = {"y": 4, "x": 6, "r0_": 3, "r1_": 5}
        self.assertEqual({root.prefix: root.extent for root in group}, expected_tiling)

    def test_six_spatial_roots_can_vectorize_with_one_or_two_reductions(self):
        for reduction, persistent in itertools.product(((5,), (3, 5)), (False, True)):
            with self.subTest(reduction=reduction, persistent=persistent):
                plan = plan_for((2,) * 6, reduction)
                selection = self.selection(plan, contiguous=True, persistent=persistent)
                execution = self.candidate(plan, selection=selection)
                self.assertEqual(execution.value_layout.axes, selection.axis_order)
                self.assertEqual(len(execution.value_layout.axes), 6 + len(reduction))
                self.assertEqual(execution.value_layout.result_projection, tuple(range(6)))
                self.assert_domain(execution, plan)

    def test_six_spatial_roots_keep_community_reduction_prefixes(self):
        from torch._inductor.codegen.simd import SIMDScheduling
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        self.exit_stack.enter_context(V.set_graph_handler(SimpleNamespace(sizevars=self.sizevars)))
        community = SIMDScheduling.create_tiling((), (sympy.Integer(3), sympy.Integer(5)))
        self.assertEqual(SplitTiling.reduction_prefixes, tuple(community))
        coordinate = plan_for((2,) * 6, (3, 5))
        roots = SplitTiling.build_roots(coordinate, self.sizevars)
        self.assertEqual(
            tuple(root.prefix for root in roots),
            ("w", "v", "t", "z", "y", "x", "r0_", "r1_"),
        )
        # Community scheduling has only three spatial prefixes. The linear
        # kernel constructor must preserve all six Roots.
        backend = NPUTritonScheduling(SimpleNamespace())
        features = SIMDKernelFeatures([], sympy.Integer(64), sympy.Integer(15))
        with mock.patch.object(backend, "create_kernel_choices", return_value=[mock.sentinel.kernel]) as create:
            kernel = backend._create_schedule_kernel(features, coordinate, roots)
        self.assertIs(kernel, mock.sentinel.kernel)
        self.assertEqual(create.call_args.args[1], [{
            "w": 2, "v": 2, "t": 2, "z": 2, "y": 2, "x": 2, "r0_": 3, "r1_": 5,
        }])
        self.assertIs(create.call_args.args[2]["planned_roots"], roots)
        self.assertIs(create.call_args.args[2]["coordinate_plan"], coordinate)

    def test_pointwise_placeholder_is_added_only_at_kernel_construction(self):
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        self.exit_stack.enter_context(V.set_graph_handler(SimpleNamespace(sizevars=self.sizevars)))
        backend = NPUTritonScheduling(SimpleNamespace())
        self.assertEqual(backend.create_partial_tiling([sympy.Integer(8)], True), {"x": 8})
        for shape, expected in (((), {"r0_": 1}), ((8,), {"x": 8, "r0_": 1})):
            with self.subTest(shape=shape):
                coordinate = plan_for(shape)
                roots = SplitTiling.build_roots(coordinate, self.sizevars)
                features = SIMDKernelFeatures([], sympy.prod(shape), sympy.S.One)
                with mock.patch.object(backend, "create_kernel_choices", return_value=[mock.sentinel.kernel]) as create:
                    backend._create_schedule_kernel(features, coordinate, roots)
                self.assertEqual(create.call_args.args[1], [expected])
                self.assertEqual(len(roots), len(shape))

    def test_grouped_dual_reduction_buckets_the_only_dynamic_r_axis(self):
        from torch._inductor.codegen.simd import IterationRangesRoot

        n, m = sympy.symbols("n m", integer=True, positive=True)
        for r_extents, dynamic_pos in (((n, 5), 0), ((3, m), 1), ((n, m), None)):
            with self.subTest(r_extents=r_extents):
                kernel = SimpleNamespace(
                    load_store_indexing=(), inside_reduction=True, persistent_reduction=False,
                    range_tree_nodes={}, iter_vars_count=itertools.count(),
                )
                with (
                    V.set_kernel_handler(kernel),
                    V.set_graph_handler(SimpleNamespace(sizevars=self.sizevars)),
                ):
                    entries = tuple(
                        IterationRangesRoot(
                            f"{prefix}index", sympy.sympify(extent), prefix, i, kernel,
                            is_loop=i > 0, tensor_dim=i, grid_dim=0 if i == 0 else None, has_zdim=False,
                        ).full_range()
                        for i, (prefix, extent) in enumerate(zip(("x", "r0_", "r1_"), (8, *r_extents)))
                    )
                spatial, *reductions = entries
                kernel.ordered_entries = kernel.range_tree_nodes.values
                kernel.split_axis = [spatial]
                selector = SplitTiling(kernel)
                self.assertEqual(selector.non_reduction_axis_names(), (spatial.name,))
                meta = selector._build_grouped_meta()
                if dynamic_pos is None:
                    self.assertIsNone(meta)
                else:
                    self.assertEqual(meta.primary_group_axis, reductions[dynamic_pos].name)
                    (feature,) = meta.group_features
                    self.assertEqual(feature.source, "reduction_product")
                    self.assertEqual(feature.axis_names, tuple(r.name for r in reductions))

    def test_program_vector_blocks_remain_independent(self):
        plan = plan_for((10,), (3, 5))
        selection = self.selection(plan, contiguous=True)
        for pblock, vblock in ((8, 4), (5, 3), (2, 5), (19, 4)):
            candidate = self.candidate(
                plan,
                selection=selection,
                vector_blocks=(
                    ("s:0", sympy.Integer(vblock)),
                    ("r:0", sympy.Integer(2)),
                    ("r:1", sympy.Integer(4)),
                ),
                program_blocks=(("s:0", sympy.Integer(pblock)),),
            )
            self.assert_domain(candidate, plan)
            self.assertEqual(candidate.roots[0].loop_step, vblock)

    def test_no_program_split_for_static_or_dynamic_full_reduction(self):
        n = sympy.Symbol("N", integer=True, positive=True)
        for reduction in ((24,), (4, 8), (n,)):
            plan = plan_for((), reduction)
            selection = self.selection(plan)
            self.assertEqual(selection.split_axes, ())
            candidate = self.candidate(plan, selection=selection)
            self.assertFalse(any(r.grid_dim is not None for r in candidate.roots))
            self.assert_domain(candidate, plan, shapes={n: 7})

    def test_symbolic_hints_cannot_change_domain_or_justify_merge(self):
        n = sympy.Symbol("N", integer=True, positive=True)
        plan = plan_for((n, 6))
        guards = tuple(self.sizevars.shape_env.guards)
        with mock.patch.object(self.sizevars, "optimization_hint", return_value=128):
            selection = self.selection(plan, no_loop=False)
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)
        candidate = self.candidate(plan, selection=selection)
        self.assertEqual(candidate.roots[0].extent, n)
        for nvalue in (3, 13):
            self.assert_domain(candidate, plan, shapes={n: nvalue})

    def test_scalar_and_unit_domains(self):
        for plan in (plan_for(), plan_for((1, 3), (1,)), plan_for((), (1,))):
            candidate = self.candidate(plan)
            self.assert_domain(candidate, plan)

    def test_no_kernel_construction_or_virtualized_kernel_query(self):
        class Forbidden:
            def __getattribute__(self, name):
                raise AssertionError(name)

        with (
            V.set_kernel_handler(Forbidden()),
            mock.patch.object(
                SplitTiling,
                "__init__",
                side_effect=AssertionError("kernel constructor"),
            ),
        ):
            plan = plan_for((4, 6), (3,))
            self.assert_domain(self.candidate(plan), plan)

    def test_records_are_immutable_and_deterministic(self):
        plan = plan_for((2, 3), (5,))
        one, two = self.candidate(plan), self.candidate(plan)
        self.assertEqual(one, two)
        hash(one)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            one.roots = ()

    def test_invalid_domains_keep_explicit_diagnostics(self):
        for extent in (
            0,
            -1,
            sympy.Rational(3, 2),
            sympy.Symbol("unknown", integer=True),
        ):
            with self.assertRaises(CannotPlanRoots):
                SplitTiling.build_roots(plan_for((), (extent,)), self.sizevars)

    def test_nonnegative_extent_is_only_admitted_for_spatial_roots(self):
        n = sympy.Symbol("N", integer=True, nonnegative=True)
        self.assertEqual(SplitTiling.build_roots(plan_for((n,)), self.sizevars)[0].extent, n)
        with self.assertRaises(CannotPlanRoots):
            SplitTiling.build_roots(plan_for((4,), (n,)), self.sizevars)

    def test_value_layout_tracks_root_tensor_dims(self):
        plan = plan_for((3,), (7,))
        candidate = self.candidate(plan)
        swapped = tuple(
            dataclasses.replace(r, tensor_dim=1 - r.tensor_dim) for r in candidate.roots
        )
        changed = dataclasses.replace(candidate, roots=swapped)
        self.assertEqual(
            changed.value_layout.axes, tuple(reversed(candidate.value_layout.axes))
        )


class TestRootsFromRecapturedBody(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node
    plan = fixtures.TestCoordinateLinearization.plan

    def test_schedule_admission_defers_reduction_algorithms(self):
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        coordinate = self.plan([self.node("out", (4,))])
        for reduction, operations, expected in (
            ((), ("masked", "indirect", "rand", "randn", "randint64", "rand_eager"), True),
            ((), ("bucketize",), False),
            ((5,), ("scan", "reduction:prod", "reduction:xor_sum"), True),
            ((5,), ("sort",), False),
            ((3, 5), ("scan",), False),
            ((3, 5), ("reduction:any", "store_reduction", "reduction:unmapped"), True),
        ):
            for op in operations:
                with self.subTest(reduction=reduction, op=op):
                    mapping = dataclasses.replace(
                        coordinate.node_maps[0], operations=(((None, 0), op),)
                    )
                    plan = dataclasses.replace(
                        coordinate, kernel_ranges=((4,), reduction), node_maps=(mapping,)
                    )
                    self.assertEqual(
                        NPUTritonScheduling._supports_planned_schedule(plan), expected
                    )

    def test_residual_projection_keeps_backend_mode_selection(self):
        from torch_npu._inductor import config as npu_config
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        node = self.node(
            "out",
            (24,),
            access=lambda i, r: (
                ModularIndexing(i[0], 1, 6) + ModularIndexing(i[0], 1, 8)
            ),
        )
        coordinate = self.plan([node])
        self.assertEqual(coordinate.mode, "linearized")
        self.assertTrue(coordinate.has_loop_projections)
        self.assertEqual(
            NPUTritonScheduling._supports_planned_schedule(coordinate),
            npu_config.is_ascend950,
        )

    def test_split_loopbody_does_not_regain_elementwise_div_mod(self):
        node = self.node(
            "out",
            (24,),
            access=lambda i, r: 4 * ModularIndexing(i[0], 1, 6) + FloorDiv(i[0], 6),
        )
        plan = self.plan([node])
        mapping = plan.node_maps[0]
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        self.assertEqual(body.sizes, ((4, 6), ()))
        variables = tuple(body.iter_vars) + tuple(body.reduce_vars)
        accesses = tuple(body.indexing_exprs.values())
        selection = SplitTiling.select_axes(
            plan,
            accesses,
            variables,
            self.sizevars,
            vector_core_count=56,
            contiguous_reduction=True,
        )
        group = SplitTiling.build_roots(plan, self.sizevars)
        candidate = SplitTiling.build_execution(group, selection)
        decoded = {v: b.index for v, b in zip(variables, group)}
        for expr in accesses:
            rewritten = expr.xreplace(decoded)
            self.assertEqual(len(expr.atoms(FloorDiv, ModularIndexing)), 0)
            self.assertEqual(len(rewritten.atoms(FloorDiv, ModularIndexing)), 0)
        for a, b in itertools.product(range(4), range(6)):
            values = {group[0].index: a, group[1].index: b}
            for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE):
                for old, new in zip(
                    node._body.memory_usage[kind], body.memory_usage[kind]
                ):
                    expected = integer_value(
                        node._body.indexing_exprs[old.index_name],
                        {node._body.iter_vars[0]: 6 * a + b},
                    )
                    actual = integer_value(
                        body.indexing_exprs[new.index_name].xreplace(decoded), values
                    )
                    self.assertEqual(actual, expected)
        hash(candidate)


class TestLogicalAccessBinding(unittest.TestCase):
    node = fixtures.TestCoordinateLinearization.node
    plan = fixtures.TestCoordinateLinearization.plan

    def setUp(self):
        from torch_npu._inductor import config as npu_config

        fixtures.TestCoordinateLinearization.setUp(self)
        self.graph.scheduler = None
        self.exit_stack.enter_context(mock.patch.object(npu_config, "enable_symbolic_shape_group_autotune", False))

    def prepare(self, schedule):
        coordinate = self.plan(schedule)
        roots = SplitTiling.build_roots(coordinate, self.sizevars)
        spatial, reduction = coordinate.kernel_ranges
        features = SIMDKernelFeatures(schedule, sympy.prod(spatial), sympy.prod(reduction))
        mappings = {mapping.node_name: mapping for mapping in coordinate.node_maps}
        for node in features.scheduler_nodes():
            node.node = SimpleNamespace(name=node.get_name(), get_dtype=lambda: torch.float32)
            if not coordinate.reuse_original_bodies:
                mapping = mappings[node.get_name()]
                node._body = reindex_loop_body(node._body, mapping, self.sizevars)
                node._sizes = mapping.new_ranges
        return coordinate, roots, features

    def collect(self, coordinate, roots, features, persistent=False):
        calls = []
        indexing_from_args = LoopBody.indexing_from_args
        bodies = [node._body for node in features.scheduler_nodes()]
        originals = [(tuple(body.var_ranges.items()), dict(body.indexing_exprs)) for body in bodies]

        def bind(body, arguments, **kwargs):
            calls.append((body, arguments))
            return indexing_from_args(body, arguments, **kwargs)

        with (
            mock.patch.object(LoopBody, "indexing_from_args", bind),
            mock.patch.object(LoopBodyBlock, "__call__", side_effect=AssertionError("access collection replayed a body")),
        ):
            result = SplitTiling.execution_for_schedule(coordinate, roots, features, persistent)
        self.assertEqual([body for body, _ in calls], bodies)
        for body, (ranges, indexing) in zip(bodies, originals, strict=True):
            self.assertEqual(tuple(body.var_ranges.items()), ranges)
            self.assertEqual(body.indexing_exprs, indexing)
            self.assertIsNone(body.indexing)
        return result, [arguments for _, arguments in calls]

    def test_coordinate_plan_limits_spatial_and_reduction_roots_independently(self):
        for spatial, reduction in ((7, 1), (5, 3)):
            with self.subTest(spatial=spatial, reduction=reduction):
                node = self.node("out", (2,) * spatial, (3,) * reduction)
                result = self.analyzer.build_best_plan([node], root_limits=SplitTiling.root_limits)
                self.assertIsInstance(result, AnalysisDiagnostic)
                self.assertEqual(result.stage, "root_rank")

    def test_native_and_recaptured_bodies_share_root_coordinates(self):
        node = self.node("out", (24,))
        coordinate, roots, features = self.prepare([node])
        self.assertTrue(coordinate.reuse_original_bodies)
        (execution, indices), arguments = self.collect(coordinate, roots, features)
        self.assertEqual(indices, (roots[0].index,))
        self.assertEqual(arguments, [((roots[0].index,), ())])

        node._body = reindex_loop_body(node._body, coordinate.node_maps[0], self.sizevars)
        recaptured = dataclasses.replace(coordinate, reuse_original_bodies=False)
        (rebuilt_execution, rebuilt_indices), _ = self.collect(recaptured, roots, features)
        self.assertEqual(rebuilt_indices, indices)
        self.assertEqual(rebuilt_execution, execution)

        projected = self.node(
            "transposed", (24,),
            access=lambda i, r: 4 * ModularIndexing(i[0], 1, 6) + FloorDiv(i[0], 6),
        )
        coordinate, roots, features = self.prepare([projected])
        self.assertFalse(coordinate.reuse_original_bodies)
        self.assertEqual(coordinate.kernel_ranges, ((4, 6), ()))
        s0, s1 = (root.index for root in roots)
        (_, indices), arguments = self.collect(coordinate, roots, features)
        self.assertEqual(indices, (s0 + 4 * s1, 6 * s0 + s1))
        self.assertEqual(arguments, [((s0, s1), ())])

    def test_producer_main_post_keep_distinct_groups_and_filter_internal_reads(self):
        producer = self.node("producer", (6, 6))

        def reduce(i, r):
            value = ops.add(ops.load("producer", i[0]), ops.load("arg0", 6 * i[0] + r[0]))
            value = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("main", i[0], value)

        def post(i, r):
            return ops.store("post", i[0], ops.load("main", i[0]))

        main = self.node("main", (6,), (6,), fn=reduce)
        post_node = self.node("post", (6,), fn=post)
        coordinate, roots, features = self.prepare([
            producer, main, DisableReduction, post_node, EnableReduction,
        ])
        s, r = (root.index for root in roots)
        (_, indices), arguments = self.collect(coordinate, roots, features)
        self.assertEqual(arguments, [((s, r), ()), ((s,), (r,)), ((s,), ())])
        self.assertEqual(indices, (6 * s + r, s))

    def test_whole_budget_aggregates_mixed_dtypes_independent_of_schedule_order(self):
        self.exit_stack.enter_context(mock.patch(
            "torch_npu._inductor.codegen.split_tiling._num_vector_core", return_value=56,
        ))
        cases = (
            ((torch.bool, torch.float32), 4),
            ((torch.float16, torch.float32), 4),
            ((torch.int64, torch.float16), 2),
            ((torch.int64, torch.float64), 4),
            ((torch.bool, torch.bool), 1),
        )
        for (dtypes, element_bytes), persistent, exceeds_budget in itertools.product(
            cases, (False, True), (False, True),
        ):
            reduction = (4,) if persistent else ()
            extent = 4096 // element_bytes // math.prod(reduction) + int(exceeds_budget)
            node_dtypes = dict(zip(("first", "second"), dtypes))
            executions = []
            for names in (tuple(node_dtypes), tuple(reversed(node_dtypes))):
                with self.subTest(
                    dtypes=dtypes, persistent=persistent,
                    exceeds_budget=exceeds_budget, order=names,
                ):
                    nodes = [self.node(name, (256, extent), reduction) for name in names]
                    coordinate, roots, features = self.prepare(nodes)
                    for node in nodes:
                        dtype = node_dtypes[node.get_name()]
                        node.node.get_dtype = lambda dtype=dtype: dtype
                    (execution, _), _ = self.collect(coordinate, roots, features, persistent)
                    self.assertEqual(coordinate.kernel_ranges, ((256, extent), reduction))
                    self.assertEqual(
                        tuple(root.axis_id for root in execution.roots if root.grid_dim is not None),
                        ("s:0",),
                    )
                    self.assertEqual(
                        execution.roots[1].traversal, "loop" if exceeds_budget else "whole",
                    )
                    executions.append(execution)
            self.assertEqual(executions[0], executions[1])

    def test_local_renaming_and_root_name_overlap_preserve_execution(self):
        nodes = [
            self.node("first", (6, 6), access=lambda i, r: i[0] * i[1]),
            self.node("second", (6, 6), access=lambda i, r: i[0] + i[1]),
        ]
        coordinate, roots, features = self.prepare(nodes)
        expected, _ = self.collect(coordinate, roots, features)
        for variables in (
            sympy.symbols("z a", integer=True, nonnegative=True),
            tuple(root.index for root in roots),
        ):
            with self.subTest(variables=variables):
                for node in nodes:
                    body = node._body
                    node._body = LoopBody(
                        body, (variables, ()), dict(zip(variables, body.var_ranges.values())),
                        variables, (), allow_same_symbol_in_index=True,
                    )
                actual, _ = self.collect(coordinate, roots, features)
                self.assertEqual(actual, expected)

    def test_symbolic_extents_bind_without_changing_sizevars(self):
        size = sympy.Symbol("size", integer=True, positive=True)
        coordinate, roots, features = self.prepare([self.node("out", (size,))])
        before = self.sizevars.precomputed_replacements.copy()
        (_, indices), _ = self.collect(coordinate, roots, features)
        self.assertEqual(indices, (roots[0].index,))
        self.assertEqual(self.sizevars.precomputed_replacements, before)

    def test_masked_indirect_collection_keeps_opaque_symbols(self):
        def indirect(i, r):
            index = ops.indirect_indexing(ops.load("indices", i[0]), 24)
            value = ops.masked(
                ops.lt(ops.index_expr(i[0], torch.int32), ops.constant(12, torch.int32)),
                lambda: ops.load("input", index),
                0.0,
            )
            return ops.store("out", i[0], value)

        coordinate, roots, features = self.prepare([self.node("out", (24,), fn=indirect)])
        [node] = list(features.scheduler_nodes())
        [opaque] = node._body.indirect_vars
        (_, indices), _ = self.collect(coordinate, roots, features)
        self.assertEqual(indices, (roots[0].index, opaque))

    def test_pointwise_uses_full_read_order_with_broadcasts_and_multiple_stores(self):
        def body(i, r):
            t, z, y, x = i
            value = ops.load("main", 45056 * y + 1024 * t + 32 * z + x)
            value = ops.add(value, ops.load("bias", 1024 * y + 32 * z + x))
            value = ops.add(value, ops.load("stats", 44 * y + t))
            value = ops.add(value, ops.load("weight", 32 * t + z))
            output = 32768 * t + 1024 * z + 32 * y + x
            return ops.store("out", output, value), ops.store("other", output, ops.abs(value))

        node = self.node("out", (44, 32, 32, 32), fn=body)
        schedule = self.prepare([node])
        (execution, indices), _ = self.collect(*schedule)
        self.assertEqual(execution.value_layout.axes, ("s:2", "s:0", "s:1", "s:3"))
        t, z, y, x = (root.index for root in execution.roots)
        self.assertEqual(indices[0], 45056 * y + 1024 * t + 32 * z + x)
        self.assertEqual(indices[-1], 32768 * t + 1024 * z + 32 * y + x)

    def test_pointwise_store_protection_uses_logical_rows_and_output_dtype(self):
        logical = ("s:0", "s:1", "s:2", "s:3")
        read_order = ("s:0", "s:2", "s:1", "s:3")
        # TZYX -> TYZX breaks a YX store row into X segments.
        for rows, width, dtype, expected in (
            (80, 6, torch.float16, logical),
            (80, 8, torch.float16, logical),
            (64, 15, torch.float16, logical),     # 1920 B row, 30 B segment
            (58, 15, torch.float16, read_order),  # 1740 B row, 30 B segment
            (57, 8, torch.float16, logical),      # padding equals payload
            (57, 9, torch.float16, read_order),
            (80, 8, torch.float32, read_order),   # 32 B segment
            (80, 16, torch.float16, read_order),  # 32 B segment
            (2, 6, torch.float16, read_order),    # 24 B row
            (512, 6, torch.float16, logical),     # Y also needs a loop
        ):
            with self.subTest(rows=rows, width=width, dtype=dtype):
                def read(i, r, rows=rows, width=width):
                    t, z, y, x = i
                    return ((t * rows + y) * 32 + z) * width + x

                node = self.node("out", (112, 32, rows, width), access=read)
                schedule = self.prepare([node])
                node.node.get_dtype = lambda dtype=dtype: dtype
                self.graph.get_dtype = lambda name, dtype=dtype: dtype
                (execution, _), _ = self.collect(*schedule)
                self.assertEqual(execution.value_layout.axes, expected)
                if rows == 512:
                    self.assertEqual(execution.roots[2].traversal, "loop")

    def test_pointwise_short_store_protection_includes_computed_values(self):
        for scalar in (True, False):
            with self.subTest(scalar=scalar):
                def body(i, r, scalar=scalar):
                    t, z, y, x = i
                    source = ((t * 58 + y) * 32 + z) * 6 + x
                    target = ((t * 32 + z) * 58 + y) * 6 + x
                    value = ops.load("input", source)
                    other = ops.constant(1, torch.float16) if scalar else ops.load("other", source)
                    return ops.store("out", target, ops.add(value, other))

                node = self.node("out", (112, 32, 58, 6), fn=body)
                schedule = self.prepare([node])
                node.node.get_dtype = lambda: torch.float16
                self.graph.get_dtype = lambda name: torch.float16
                (execution, _), _ = self.collect(*schedule)
                self.assertEqual(execution.value_layout.axes, ("s:0", "s:1", "s:2", "s:3"))

    def test_pointwise_only_protects_stores_that_survive_fusion(self):
        from torch._inductor.dependencies import StarDep
        from torch._inductor.scheduler import NodeUser, OutputNode, Scheduler

        def source(i, r):
            t, z, y, x = i
            return ((t * 80 + y) * 80 + z) * 8 + x

        def finish(i, r):
            t, z, y, x = i
            value = ops.load("tmp", ((t * 80 + z) * 80 + y) * 8 + x)
            return ops.store("out", source(i, r), value)

        shape = (112, 80, 80, 8)
        tmp = self.node("tmp", shape, access=source)
        out = self.node("out", shape, fn=finish)
        schedule = self.prepare([tmp, out])
        self.graph.get_dtype = lambda name: torch.float16 if name == "tmp" else torch.float32
        tmp.node.get_dtype = lambda: torch.float16
        scheduler = self.graph.scheduler = object.__new__(Scheduler)
        scheduler.mutation_renames, scheduler.mutation_real_name = {}, {}
        scheduler.name_to_buf = {
            "tmp": SimpleNamespace(users=[NodeUser(out)]),
            "out": SimpleNamespace(users=[NodeUser(OutputNode(StarDep("out")))]),
        }
        (fused, _), _ = self.collect(*schedule)
        self.assertEqual(fused.value_layout.axes, ("s:0", "s:2", "s:1", "s:3"))
        scheduler.name_to_buf["tmp"].users.append(NodeUser(OutputNode(StarDep("tmp"))))
        (materialized, _), _ = self.collect(*schedule)
        self.assertEqual(materialized.value_layout.axes, ("s:0", "s:1", "s:2", "s:3"))

    def test_pointwise_requires_contiguous_gain_without_shortening_any_read(self):
        # Z doubles the contiguous suffix when its stride is exactly X's extent.
        step = sympy.Symbol("step", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[step] = sympy.Integer(8)
        guards = tuple(self.sizevars.shape_env.guards)
        for name, stride, other, reorder in (
            ("exactly double", 8, lambda z, y, x: x, True),
            ("padded Z", 9, lambda z, y, x: x, False),
            ("hint only", step, lambda z, y, x: x, False),
            ("conflicting full read", 8, lambda z, y, x: 24 * z + 8 * y + x, False),
            ("shorter broadcast", 8, lambda z, y, x: 3 * z + y, False),
            ("unchanged broadcast", 8, lambda z, y, x: 7 * z + 2 * y, True),
        ):
            with self.subTest(name=name):
                def body(i, r, stride=stride, other=other):
                    z, y, x = i
                    value = ops.load("main", 32 * y + stride * z + x)
                    value = ops.add(value, ops.load("other", other(z, y, x)))
                    return ops.store("out", 24 * z + 8 * y + x, value)

                node = self.node("out", (2, 3, 8), fn=body)
                (execution, _), _ = self.collect(*self.prepare([node]))
                expected = ("s:1", "s:0", "s:2") if reorder else ("s:0", "s:1", "s:2")
                self.assertEqual(execution.value_layout.axes, expected)
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_pointwise_indirect_reads_only_shift_the_outer_base(self):
        def table(idx, z, y, x):
            return 48 * idx + 8 * z + 16 * y + x

        def outer(t, z):
            return t

        for name, position, address, reorder in (
            ("outer", outer, table, True),
            ("local index", lambda t, z: 2 * t + z, table, False),
            ("indirect stride", outer, lambda idx, z, y, x: idx * z + 16 * y + x, False),
            ("partial table", outer, lambda idx, z, y, x: 48 * idx + 8 * z + x, False),
        ):
            with self.subTest(name=name):
                def read(i, r, position=position, address=address):
                    t, z, y, x = i
                    idx = ops.indirect_indexing(ops.load("indices", position(t, z)), 7)
                    return address(idx, z, y, x)

                node = self.node("out", (5, 2, 3, 8), access=read)
                (execution, _), _ = self.collect(*self.prepare([node]))
                expected = ("s:0", "s:2", "s:1", "s:3") if reorder else ("s:0", "s:1", "s:2", "s:3")
                self.assertEqual(execution.value_layout.axes, expected)

    def test_single_reduction_uses_strides_with_singleton_roots(self):
        def reduce(i, r):
            y, x = i
            row = 128 * y + x
            value = ops.load("input", 1024 * r[0] + row)
            total = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("out", row, total)

        for width, reduction in ((1, 8), (128, 1)):
            with self.subTest(x=width, r=reduction):
                node = self.node("out", (8, width), (reduction,), fn=reduce)
                execution, _ = SplitTiling.execution_for_schedule(
                    *self.prepare([node]), False, prefer_contiguous_rows=True,
                )
                self.assertEqual(execution.value_layout.axes, ("r:0", "s:0", "s:1"))

    def test_segmented_reads_require_a_complete_strided_partition(self):
        def layout(
            *, start=5, step=3, pitch=48, output_stride=1,
            use_x=False, select_other=False, kind="sum", index_on_x=False,
        ):
            def reduce(i, r):
                y, x = i
                index = ops.index_expr(x if use_x else r[0], torch.int64)
                first = ops.lt(index, ops.constant(5, torch.int64))
                second = ops.ge(index, ops.constant(start, torch.int64))
                base = 4096 * y
                left = ops.masked(first, lambda: ops.load("a", base + 48 * x + 3 * r[0]), 0.0)
                right = ops.masked(second, lambda: ops.load("b", base + pitch * x + step * r[0]), 0.0)
                value = ops.where(second if select_other else first, left, right)
                if kind == "argmax":
                    logical_index = ops.index_expr(x, torch.int64) if index_on_x else index
                    total = ops.reduction(torch.int64, torch.float32, kind, (value, logical_index))
                else:
                    total = ops.reduction(torch.float32, torch.float32, kind, value)
                return ops.store_reduction("out", 64 * y + output_stride * x, total)

            return self.prepare([self.node("out", (7, 32), (13,), fn=reduce)])

        # Two buffers use the same address. Its deduplicated form alone loses
        # both the number of load sites and the two complementary predicates.
        for kind in ("sum", "prod", "min", "max", "argmax"):
            schedule = layout(kind=kind)
            for persistent in (True, False):
                with self.subTest(kind=kind, persistent=persistent):
                    baseline, indices = SplitTiling.execution_for_schedule(*schedule, persistent)
                    execution, actual = SplitTiling.execution_for_schedule(
                        *schedule, persistent, prefer_contiguous_rows=True,
                    )
                    self.assertEqual(actual, indices)
                    roots = tuple(
                        dataclasses.replace(root, tensor_dim=dim)
                        for root, dim in zip(baseline.roots, (0, 2, 1), strict=True)
                    )
                    self.assertEqual(execution, dataclasses.replace(baseline, roots=roots))

        step = sympy.Symbol("s0", positive=True, integer=True)
        self.sizevars.shape_env.backed_var_to_val[step] = sympy.Integer(3)
        guards = tuple(self.sizevars.shape_env.guards)
        for reason, options in (
            ("overlap", {"start": 4}),
            ("gap", {"start": 6}),
            ("empty last interval", {"start": 13}),
            ("partition on X", {"use_x": True}),
            ("unrelated where", {"select_other": True}),
            ("unit R", {"step": 1}),
            ("unit X on one read", {"pitch": 1}),
            ("unproven R stride", {"step": step}),
            ("equal strides", {"pitch": 3}),
            ("conflicting read order", {"pitch": 2}),
            ("strided store", {"output_stride": 2}),
            ("gap in max inputs", {"kind": "max", "start": 6}),
            ("argmax index on X", {"kind": "argmax", "index_on_x": True}),
        ):
            with self.subTest(reason=reason):
                execution, _ = SplitTiling.execution_for_schedule(
                    *layout(**options), False, prefer_contiguous_rows=True,
                )
                self.assertEqual(execution.value_layout.axes, ("s:0", "s:1", "r:0"))
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_segmented_reads_match_nested_bounds_in_any_segment_order(self):
        def reduce(i, r):
            index = ops.index_expr(r[0], torch.int64)
            first = ops.lt(index, ops.constant(5, torch.int64))
            lower = ops.ge(index, ops.constant(5, torch.int64))
            upper = ops.lt(index, ops.constant(9, torch.int64))
            last = ops.ge(index, ops.constant(9, torch.int64))
            address = 64 * i[0] + 3 * r[0]

            def middle():
                child_index = ops.index_expr(r[0], torch.int64)
                bound = ops.lt(child_index, ops.constant(9, torch.int64))
                return ops.masked(bound, lambda: ops.load("b", address), 0.0)

            a = ops.masked(first, lambda: ops.load("a", address), 0.0)
            b = ops.masked(lower, middle, 0.0)
            c = ops.masked(last, lambda: ops.load("c", address), 0.0)
            value = ops.where(ops.and_(upper, lower), b, ops.where(first, a, c))
            total = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("out", i[0], total)

        node = self.node("out", (32,), (13,), fn=reduce)
        self.assertTrue(has_segmented_reduction_input(node._body, self.analyzer))

    def test_indirect_table_keeps_x_innermost_with_broadcast_weights(self):
        def reduce(i, r):
            row, x = i
            z, y = FloorDiv(row, 2), ModularIndexing(row, 1, 2)
            index = ops.indirect_indexing(ops.load("ids", z), 4)
            table = ops.load("table", 44800 * index + 256 * r[0] + 128 * y + x)
            bias = ops.load("bias", 128 * y + x)
            weight = ops.load("weight", 378 * r[0] + row)
            value = ops.mul(ops.add(table, bias), weight)
            total = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("out", 128 * row + x, total)

        schedule = self.prepare([self.node("out", (378, 128), (175,), fn=reduce)])
        self.assertEqual(schedule[0].kernel_ranges, ((189, 2, 128), (175,)))
        for persistent in (True, False):
            baseline, original_indices = SplitTiling.execution_for_schedule(*schedule, persistent)
            execution, indices = SplitTiling.execution_for_schedule(
                *schedule, persistent, prefer_contiguous_rows=True,
            )
            expected = tuple(
                dataclasses.replace(root, tensor_dim=dim)
                for root, dim in zip(baseline.roots, (0, 1, 3, 2), strict=True)
            )
            self.assertEqual(indices, original_indices)
            self.assertEqual(execution, dataclasses.replace(baseline, roots=expected))
            self.assertEqual(execution.value_layout.result_projection, (0, 1, 3))

    def test_indirect_table_allows_residual_projection_on_outer_axis(self):
        def address(i, r):
            z, x = i
            index = ops.indirect_indexing(ops.load("ids", ModularIndexing(z, 1, 3)), 4)
            return 544 * index + 32 * r[0] + x

        schedule = self.prepare([self.node("out", (7, 32), (17,), access=address)])
        self.assertTrue(schedule[0].has_loop_projections)
        for persistent in (True, False):
            execution, indices = SplitTiling.execution_for_schedule(
                *schedule, persistent, prefer_contiguous_rows=True,
            )
            self.assertEqual(execution.value_layout.axes, ("s:0", "r:0", "s:1"))
            self.assertEqual(indices[0], ModularIndexing(execution.roots[0].index, 1, 3))

    def test_indirect_table_requires_outer_index_and_bound(self):
        def offset_source(z, x, r):
            return ops.add(ops.load("ids", z), ops.index_expr(r, torch.int32))

        def masked_source(z, x, r):
            mask = ops.lt(ops.index_expr(x, torch.int32), ops.constant(16, torch.int32))
            return ops.masked(mask, lambda: ops.load("ids", z), 0)

        for name, source, bound in (
            ("X index", lambda z, x, r: ops.load("ids", x), lambda x, r: 4),
            ("projected X index", lambda z, x, r: ops.load("ids", ModularIndexing(x, 1, 3)), lambda x, r: 4),
            ("R in producer", offset_source, lambda x, r: 4),
            ("masked source", masked_source, lambda x, r: 4),
            ("X bound", lambda z, x, r: ops.load("ids", z), lambda x, r: x + 4),
            ("R bound", lambda z, x, r: ops.load("ids", z), lambda x, r: r + 4),
        ):
            with self.subTest(name=name):
                def address(i, r, source=source, bound=bound):
                    z, x = i
                    index = ops.indirect_indexing(source(z, x, r[0]), bound(x, r[0]))
                    return 544 * index + 32 * r[0] + x

                self.assert_default_table_layout(self.node("out", (7, 32), (17,), access=address))

    def test_indirect_table_inside_mask_inherits_predicate_dependencies(self):
        for axis, expected in ((0, ("s:0", "r:0", "s:1")), (1, ("s:0", "s:1", "r:0"))):
            with self.subTest(axis=axis):
                def reduce(i, r, axis=axis):
                    z, x = i

                    def read():
                        index = ops.indirect_indexing(ops.load("ids", z), 4)
                        return ops.load("table", 544 * index + 32 * r[0] + x)

                    mask = ops.lt(ops.index_expr(i[axis], torch.int32), ops.constant(3, torch.int32))
                    value = ops.masked(mask, read, 0.0)
                    total = ops.reduction(torch.float32, torch.float32, "sum", value)
                    return ops.store_reduction("out", 32 * z + x, total)

                node = self.node("out", (7, 32), (17,), fn=reduce)
                execution, _ = SplitTiling.execution_for_schedule(
                    *self.prepare([node]), False, prefer_contiguous_rows=True,
                )
                self.assertEqual(execution.value_layout.axes, expected)

    def test_indirect_table_requires_consistent_local_strides(self):
        pitch = sympy.Symbol("s0", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[pitch] = 32
        guards = tuple(self.sizevars.shape_env.guards)
        for name, address in (
            ("broadcast only", lambda j, x, r: 32 * j + x),
            ("strided X", lambda j, x, r: 1088 * j + 64 * r + 2 * x),
            ("unit R", lambda j, x, r: 544 * j + r + x),
            ("negative R", lambda j, x, r: 544 * j + 32 * (16 - r) + x),
            ("unproven R", lambda j, x, r: 544 * j + pitch * r + x),
            ("index scales X", lambda j, x, r: 32 * r + (j + 1) * x),
            ("index scales R", lambda j, x, r: (j + 32) * r + x),
            ("projected X", lambda j, x, r: 544 * j + 32 * r + ModularIndexing(x, 1, 3)),
            ("projected R", lambda j, x, r: 544 * j + 32 * ModularIndexing(r, 1, 3) + x),
        ):
            with self.subTest(name=name):
                def access(i, r, address=address):
                    index = ops.indirect_indexing(ops.load("ids", i[0]), 4)
                    return address(index, i[1], r[0])

                self.assert_default_table_layout(self.node("out", (7, 32), (17,), access=access))
        self.assertEqual(tuple(self.sizevars.shape_env.guards), guards)

    def test_indirect_dependencies_are_scoped_to_each_table_and_transitive(self):
        def reduce(i, r):
            z, x = i
            row = ops.indirect_indexing(ops.load("rows", z), 4)
            col = ops.indirect_indexing(ops.load("cols", x), 8)
            offset = ops.indirect_indexing(ops.load("offsets", 8 * row + col), r[0] + 1)
            value = ops.load("table", 544 * offset + 32 * r[0] + x)
            total = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("out", 32 * z + x, total)

        node = self.node("out", (7, 32), (17,), fn=reduce)
        plan, roots, _ = self.prepare([node])
        variables = tuple(root.index for root in roots)
        z, x, r = variables
        row, col, offset = node._body.indirect_vars
        deps = bind_indirect_axes(plan.node_maps[0], variables, node._body.indirect_vars)
        self.assertEqual(deps, {row: {z}, col: {x}, offset: {z, x, r}})
        for index, expected in (
            (row, (AxisStride.STRIDED, AxisStride.CONTIGUOUS)),
            (col, (AxisStride.STRIDED, AxisStride.UNKNOWN)),
            (offset, (AxisStride.UNKNOWN, AxisStride.UNKNOWN)),
        ):
            read = analyze_access_strides(544 * index + 32 * r + x, variables, deps, self.analyzer)
            self.assertEqual((read.kinds[r], read.kinds[x]), expected)

    def test_single_reduction_checks_only_materialized_outputs(self):
        from torch._inductor.dependencies import StarDep
        from torch._inductor.scheduler import NodeUser, OutputNode, Scheduler

        def reduce(i, r):
            value = ops.load("input", 32 * r[0] + i[0])
            total = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("tmp", 2 * i[0], total)

        def finish(i, r):
            return ops.store("out", i[0], ops.load("tmp", 2 * i[0]))

        tmp = self.node("tmp", (32,), (17,), fn=reduce)
        out = self.node("out", (32,), fn=finish)
        schedule = self.prepare([tmp, DisableReduction, out])
        scheduler = self.graph.scheduler = object.__new__(Scheduler)
        scheduler.mutation_renames, scheduler.mutation_real_name = {}, {}
        scheduler.name_to_buf = {
            "tmp": SimpleNamespace(users=[NodeUser(out)]),
            "out": SimpleNamespace(users=[NodeUser(OutputNode(StarDep("out")))]),
        }
        for materialized in (False, True):
            if materialized:
                scheduler.name_to_buf["tmp"].users.append(NodeUser(OutputNode(StarDep("tmp"))))
            execution, _ = SplitTiling.execution_for_schedule(
                *schedule, False, prefer_contiguous_rows=True,
            )
            expected = ("s:0", "r:0") if materialized else ("r:0", "s:0")
            self.assertEqual(execution.value_layout.axes, expected)

    def test_indirect_table_rejects_conflicting_table_or_output(self):
        for conflict, reverse in itertools.product(("table", "direct", "output"), (False, True)):
            with self.subTest(conflict=conflict, reverse=reverse):
                def reduce(i, r, conflict=conflict, reverse=reverse):
                    z, x = i
                    base = 544 * ops.indirect_indexing(ops.load("ids", z), 4)
                    other_base = 544 * z if conflict == "direct" else base
                    offset = 32 * r[0] + x if conflict == "output" else 17 * x + r[0]
                    loads = [("table", base + 32 * r[0] + x), ("other", other_base + offset)]
                    if reverse:
                        loads.reverse()
                    value = ops.add(*(ops.load(name, index) for name, index in loads))
                    total = ops.reduction(torch.float32, torch.float32, "sum", value)
                    output = 7 * x + z if conflict == "output" else 32 * z + x
                    return ops.store_reduction("out", output, total)

                self.assert_default_table_layout(self.node("out", (7, 32), (17,), fn=reduce))

    def assert_default_table_layout(self, node):
        execution, _ = SplitTiling.execution_for_schedule(
            *self.prepare([node]), False, prefer_contiguous_rows=True,
        )
        self.assertEqual(execution.value_layout.axes, ("s:0", "s:1", "r:0"))

    def lane_schedule(self, kind="sum", width=128, reduction=(3, 5), *, broadcast_x=False):
        def reduce(i, r):
            x = i[0]
            value = ops.load("input", (r[0] * reduction[1] + r[1]) * width + x)
            bias = ops.load("bias", r[1] if broadcast_x else r[1] * width + x)
            dtype = torch.int64 if kind == "argmax" else torch.float32
            total = ops.reduction(dtype, torch.float32, kind, ops.add(value, bias))
            return ops.store_reduction("out", x, total)

        node = self.node("out", (width,), reduction, fn=reduce)
        schedule = self.prepare([node])
        node.node.data = SimpleNamespace(reduction_type=kind)
        return schedule

    def test_persistent_multi_r_lane_selection(self):
        from torch_npu._inductor import config as npu_config
        from torch_npu._inductor.codegen.kernel_analysis import ReductionAnalysis

        self.exit_stack.enter_context(mock.patch.object(npu_config, "is_ascend950", True))
        for kind in ("sum", "min", "max"):
            with self.subTest(kind=kind):
                coordinate, roots, features = self.lane_schedule(kind)
                execution, _ = SplitTiling.execution_for_schedule(coordinate, roots, features, True)
                plans = ReductionAnalysis.plan_schedule(features, coordinate, execution, self.sizevars, True)
                layout = plans["out"].layout
                self.assertEqual(layout.input_layout.axes, ("r:0", "r:1", "s:0"))
                self.assertEqual(layout.permutation, (0, 1, 2))
                self.assertEqual(layout.reduction_dim, 0)
                xblock = execution.roots[0].vector_block
                self.assertEqual(layout.packed_shape, (15, xblock))
                self.assertEqual(layout.keepdims.shape, (1, 1, xblock))

    def test_multi_r_lane_guards(self):
        from torch_npu._inductor import config as npu_config

        leading = ("r:0", "r:1", "s:0")
        trailing = ("s:0", "r:0", "r:1")
        for options, persistent, ascend950, shared, expected in (
            ({}, False, True, False, trailing),
            ({}, True, False, False, trailing),
            ({}, True, True, True, trailing),
            ({"kind": "prod"}, True, True, False, trailing),
            ({"broadcast_x": True}, True, True, False, trailing),
            ({"reduction": (32, 64), "width": 32}, True, True, False, leading),
            ({"reduction": (33, 64), "width": 66}, True, True, False, leading),
            ({"reduction": (33, 64), "width": 65}, True, True, False, trailing),
        ):
            with (
                self.subTest(options=options, persistent=persistent, ascend950=ascend950, shared=shared),
                mock.patch.object(npu_config, "is_ascend950", ascend950),
            ):
                execution, _ = SplitTiling.execution_for_schedule(
                    *self.lane_schedule(**options), persistent, shared_combo=shared,
                )
                self.assertEqual(execution.value_layout.axes, expected)

        self.exit_stack.enter_context(mock.patch.object(npu_config, "is_ascend950", True))
        schedule = self.lane_schedule()
        node, = schedule[2].scheduler_nodes()
        body = node._body
        stores = body.memory_usage[MemoryUsageType.STORE_REDUCTION]
        for guard in (
            mock.patch.object(body, "indirect_vars", [sympy.Symbol("indirect0")]),
            mock.patch.object(body, "subblocks", {"masked": mock.sentinel.block}),
            mock.patch.object(node.node.data, "reduction_type", "welford_reduce"),
            mock.patch.dict(body.memory_usage, {
                MemoryUsageType.STORE_REDUCTION: [stores[0]._replace(mode="atomic_add")],
            }),
        ):
            with guard:
                execution, _ = SplitTiling.execution_for_schedule(*schedule, True)
                self.assertEqual(execution.value_layout.axes, trailing)

    def test_multi_r_permutation_rejected_before_emission(self):
        from torch_npu._inductor.codegen.kernel_analysis import CannotPlanReduction, ReductionAnalysis

        coordinate, roots, features = self.lane_schedule()
        axes = tuple(root.axis_id for root in roots)
        for vector in (("r:0", "s:0", "r:1"), ("s:0", "r:1", "r:0")):
            with self.subTest(vector=vector):
                selection = _AxisSelection(axes, ("s:0",), vector, ("r:0", "r:1"))
                execution = SplitTiling.build_execution(roots, selection, vector_blocks=(("s:0", 2),))
                layout = ReductionAnalysis.for_region(execution)
                self.assertEqual(layout.reduction_dim, 1)
                self.assertEqual(layout.packed_shape, (2, 15))
                data = torch.arange(30).reshape(tuple(map(int, layout.input_layout.shape)))
                packed = data.permute(layout.permutation).reshape(2, 15)
                dims = tuple(vector.index(axis) for axis in ("r:0", "r:1"))
                torch.testing.assert_close(packed.sum(layout.reduction_dim), data.sum(dims))
                with self.assertRaisesRegex(CannotPlanReduction, "requires a permutation"):
                    ReductionAnalysis.plan_schedule(features, coordinate, execution, self.sizevars, True)

    def test_nontrailing_multi_r_argreduce_rejected_before_emission(self):
        from torch_npu._inductor.codegen.kernel_analysis import CannotPlanReduction, ReductionAnalysis

        coordinate, roots, features = self.lane_schedule("argmax")
        axes = tuple(root.axis_id for root in roots)
        selection = _AxisSelection(axes, ("s:0",), ("r:0", "r:1", "s:0"), ("r:0", "r:1"))
        execution = SplitTiling.build_execution(roots, selection)
        with self.assertRaisesRegex(CannotPlanReduction, "requires ordinary reduction"):
            ReductionAnalysis.plan_schedule(features, coordinate, execution, self.sizevars, True)

    def test_contiguous_multi_reduction_uses_external_read_layout(self):
        for external_contiguous, kind, persistent in itertools.product(
            (False, True), ("sum", "max", "min"), (False, True),
        ):
            with self.subTest(external_contiguous=external_contiguous, kind=kind, persistent=persistent):
                producer = self.node("producer", (4, 6, 6))

                def reduce(i, r):
                    flat = 36 * i[0] + 6 * r[0] + r[1]
                    value = ops.add(
                        ops.load("arg0" if external_contiguous else "producer", flat),
                        ops.load("other", 6 * i[0] + 24 * r[0] + r[1]),
                    )
                    value = ops.reduction(torch.float32, torch.float32, kind, value)
                    return ops.store_reduction("main", i[0], value)

                main = self.node("main", (4,), (6, 6), fn=reduce)
                coordinate, roots, features = self.prepare([producer, main])
                (execution, _), _ = self.collect(coordinate, roots, features, persistent)
                self.assertEqual(
                    execution.value_layout.axes,
                    ("s:0", "r:0", "r:1") if external_contiguous else ("r:0", "r:1"),
                )
                self.assertEqual(
                    execution.roots[0].traversal, "loop" if external_contiguous else "scalar",
                )

    def test_welford_promotes_a_loop_row_after_whole_axis_selection(self):
        # R0 and R1 are separated by Y. X is already a whole vector axis.
        node = self.node(
            "out", (4096, 2, 4), (6, 6),
            access=lambda i, r: 288 * i[0] + 24 * i[1] + i[2] + 48 * r[0] + 4 * r[1],
        )
        schedule = self.prepare([node])
        for welford in (False, True):
            with self.subTest(welford=welford):
                execution, _ = SplitTiling.execution_for_schedule(
                    *schedule, True, vectorize_welford_rows=welford, prefer_contiguous_rows=True,
                )
                self.assertEqual(
                    execution.value_layout.axes,
                    ("s:1", "s:2", "r:0", "r:1") if welford else ("s:2", "r:0", "r:1"),
                )
                self.assertEqual(execution.roots[1].traversal, "loop" if welford else "scalar")
                self.assertEqual(execution.roots[2].traversal, "whole")

    def test_contiguous_multi_reduction_uses_materialized_output_layout(self):
        from torch._inductor.dependencies import StarDep
        from torch._inductor.scheduler import NodeUser, OutputNode, Scheduler

        rows = sympy.Symbol("rows", integer=True, positive=True)
        self.sizevars.shape_env.backed_var_to_val[rows] = sympy.Integer(4)

        def separated(s, r0, r1):
            return 6 * s + 6 * rows * r0 + r1

        def adjacent(s, r0, r1):
            return 36 * s + 6 * r0 + r1

        def indirect(s, r0, r1):
            offset = ops.indirect_indexing(ops.load("indices", s), 16)
            return adjacent(s, r0, r1) + offset

        def schedule(tmp_index, out_index, return_tmp, mode):
            stats = self.node("stats", (rows,), (6, 6), access=lambda i, r: separated(*i, *r))

            def normalize(i, r):
                s, r0, r1 = i
                value = ops.sub(ops.load("input", separated(*i)), ops.load("stats", s))
                value = ops.mul(value, ops.load("weight", 6 * r0 + r1))
                return ops.store("tmp", tmp_index(*i), value)

            def finish(i, r):
                return ops.store("out", out_index(*i), ops.load("tmp", tmp_index(*i)), mode=mode)

            norm = self.node("normalize", (rows, 6, 6), fn=normalize)
            out = self.node("finish", (rows, 6, 6), fn=finish)
            norm.ancestors.add(stats.get_name())
            out.ancestors.update((stats.get_name(), norm.get_name()))
            plan = self.prepare([stats, DisableReduction, EnableReduction, norm, out])
            # Scheduler operation names and buffer names are distinct in a real graph.
            norm.node.name, out.node.name = "tmp", "out"
            scheduler = self.graph.scheduler = object.__new__(Scheduler)
            scheduler.mutation_renames, scheduler.mutation_real_name = {}, {}
            scheduler.name_to_buf = {
                "stats": SimpleNamespace(users=[NodeUser(norm)]),
                "tmp": SimpleNamespace(users=[NodeUser(out)]),
                "out": SimpleNamespace(users=[NodeUser(OutputNode(StarDep("out")))]),
            }
            if return_tmp:
                scheduler.name_to_buf["tmp"].users.append(NodeUser(OutputNode(StarDep("tmp"))))
            return plan

        for tmp_index, out_index, return_tmp, mode, expected in (
            (separated, adjacent, False, None, True),
            (separated, separated, False, None, False),
            (adjacent, separated, False, None, False),
            (adjacent, separated, True, None, True),
            (separated, adjacent, False, "atomic_add", False),
            (separated, indirect, False, None, False),
        ):
            with self.subTest(tmp=tmp_index.__name__, out=out_index.__name__, return_tmp=return_tmp, mode=mode):
                plan = schedule(tmp_index, out_index, return_tmp, mode)
                for persistent in (False, True):
                    (execution, _), _ = self.collect(*plan, persistent=persistent)
                    row, *reductions = execution.roots
                    self.assertEqual(
                        execution.value_layout.axes, ("s:0", "r:0", "r:1") if expected else ("r:0", "r:1"),
                    )
                    self.assertEqual(row.traversal, "loop" if expected else "scalar")
                    self.assertEqual([r.traversal for r in reductions], ["whole" if persistent else "loop"] * 2)
                    if expected:
                        # A runtime row count different from the hint leaves a partial tile.
                        counts, owners = execute_domain(execution, config_for(execution, program=3, vector=2), {rows: 5})
                        self.assertEqual(counts, collections.Counter(itertools.product(range(5), range(6), range(6))))
                        self.assertTrue(all(len(programs) == 1 for programs in owners.values()))

    def test_projected_spatial_whole_blocks_keep_logical_extents(self):
        node = self.node(
            "out", (256, 3, 5),
            access=lambda i, r: 15 * i[0] + 5 * i[1] + ModularIndexing(i[2], 1, 3),
        )
        coordinate, roots, features = self.prepare([node])
        self.assertTrue(coordinate.has_loop_projections)
        (execution, _), _ = self.collect(coordinate, roots, features)
        whole = [root for root in execution.roots if root.traversal == "whole"]
        self.assertTrue(whole)
        self.assertTrue(any(int(root.extent) & (int(root.extent) - 1) for root in whole))
        for root in whole:
            self.assertEqual(root.role, "spatial")
            self.assertEqual(root.vector_block, root.extent)


class LinearKernelFixture:
    """Build a kernel with the planned roots and bound entries used by emission."""

    def setUp(self):
        super().setUp()
        fixtures.TestCoordinateLinearization.setUp(self)

    def kernel(self, *, whole=False, space=(3,), reduction=(5,), vector_axes=None, vector_blocks=None):
        from torch._inductor.codegen.common import KernelArgs
        from torch._inductor.utils import IndentedBuffer
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.codegen.kernel_analysis import ReductionAnalysis
        from torch_npu._inductor.codegen.loop_emitter import LoopEmitter
        from torch_npu._inductor.codegen.triton import NPUIterationRangesRoot, NPULinearTritonCSE, NPULinearTritonKernel

        roots = SplitTiling.build_roots(plan_for(space, reduction), self.sizevars)
        axes = tuple(root.axis_id for root in roots)
        whole_axes = tuple(root.axis_id for root in roots if whole and root.role == "reduction")
        if vector_blocks is None:
            vector_blocks = [(axis, 2) for axis in axes if axis not in whole_axes]
        execution = SplitTiling.build_execution(
            roots, _AxisSelection(axes, (), vector_axes or axes, whole_axes),
            vector_blocks=vector_blocks,
        )
        kernel = object.__new__(NPULinearTritonKernel)
        kernel.execution_plan = execution
        if reduction:
            layout = ReductionAnalysis.for_region(execution)
            kernel.reduction_plans = collections.defaultdict(lambda: SimpleNamespace(layout=layout))
        kernel._planned_roots = roots
        kernel.loop_emitter = LoopEmitter(execution)
        kernel.numels = {root.prefix: root.extent for root in roots}
        kernel.range_trees = []
        kernel.range_tree_nodes = {}
        kernel.iter_vars_count = itertools.count()
        kernel.inside_reduction = bool(reduction)
        kernel.persistent_reduction = whole
        kernel.cooperative_reduction = False
        kernel.is_native_matmul = False
        kernel.is_combo_kernel = False
        kernel.no_x_dim = False
        kernel.mix_order_reduction = False
        kernel.features = SIMDKernelFeatures([], sympy.prod(space), sympy.prod(reduction))
        # The fixture can explicitly retain a unit reduction axis.
        kernel.features.is_reduction = lambda: bool(reduction)
        kernel.optimize_mask = True
        kernel.fixed_config = None
        kernel._index_dtype = torch.int32
        kernel._load_mask = None
        kernel._load_other = None
        kernel._reduction_mask_rows = ()
        kernel._reduction_index = None
        kernel._reduction_finalizer = None
        kernel._reduction_row_masks = {}
        kernel.outside_loop_vars = OrderedSet()
        kernel.pointer_advancements = collections.defaultdict(dict)
        kernel.block_ptr_to_buffer = {}
        kernel.args = KernelArgs()
        kernel.cse = NPULinearTritonCSE("", "")
        kernel.current_node = None
        kernel.simplify_indexing = lambda index: self.sizevars.simplify_with_ranges(index, kernel.var_ranges())
        for name in ("body", "indexing_code", "loads", "compute", "stores", "post_loop_combine", "post_loop_store"):
            setattr(kernel, name, IndentedBuffer())
        self.exit_stack.enter_context(V.set_kernel_handler(kernel))
        entries = []
        for i, root in enumerate(execution.roots):
            tree = NPUIterationRangesRoot(
                f"{root.prefix}index", root.extent, root.prefix, i, kernel,
                is_loop=root.role == "reduction" and root.traversal == "loop",
                tensor_dim=root.tensor_dim, grid_dim=None, has_zdim=False,
            )
            tree.plan = root
            kernel.range_trees.append(tree)
            entries.append(tree.full_range().symbol())
        kernel._planned_entry_symbols = tuple(entries)
        return kernel


class TestCommunityEmissionAdapters(LinearKernelFixture, unittest.TestCase):
    def test_shape_and_store_interfaces_are_inherited(self):
        from torch._inductor.codegen.triton import TritonKernel
        from torch_npu._inductor.codegen.triton import NPULinearTritonKernel

        for name in (
            "indexing", "store", "store_reduction", "triton_tensor_ndim",
            "dense_size_list", "dense_size_str", "reduction_resize",
        ):
            self.assertIs(getattr(NPULinearTritonKernel, name), getattr(TritonKernel, name))
        kernel = self.kernel(reduction=(3, 5))
        self.assertEqual(kernel.triton_tensor_ndim(), 3)
        kernel.inside_reduction = False
        self.assertEqual(kernel.dense_size_list()[1:], ["1", "1"])

    def test_multi_stream_launch_respects_workspace_lifetime(self):
        import os
        from torch._inductor import config
        from torch._inductor.codegen.wrapper import AllocateLine, FreeIfNotReusedLine
        from torch_npu._inductor.codegen.wrapper import NPUPythonWrapperCodeGen

        origin = SimpleNamespace(multi_stream_name="stream_2", multi_stream_intent=4)
        self.graph.scheduler = SimpleNamespace(current_node=origin, nodes=[origin])
        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        self.graph.workspace_id = itertools.count()
        wrapper = object.__new__(NPUPythonWrapperCodeGen)
        self.graph.wrapper_code = wrapper
        wrapper._triton_origin_node = None
        wrapper.buffer_define_multi_stream = {}
        wrapper.buffer_args_multi_stream_intent = {}
        wrapper.write_triton_header_once = mock.Mock()
        wrapper.prepare_triton_kernel_call = lambda args: list(map(str, args))
        wrapper.debug_printer = mock.MagicMock()
        kernel = self.kernel(reduction=())
        kernel.inductor_meta = {}
        kernel.triton_meta = {}
        _, workspace, _ = kernel.args.workspace(sympy.Integer(8), zero_fill=False)

        with (
            mock.patch.dict(os.environ, ENABLE_PARALLEL_SCHEDULER="true"),
            config.patch("triton.autotune_at_compile_time", False),
        ):
            for release in (False, True):
                with self.subTest(deallocate_ws=release):
                    lines = []
                    wrapper.writeline = lines.append
                    kernel.call_kernel("example", origin_node=origin, deallocate_ws=release)
                    self.assertIsNone(wrapper._triton_origin_node)
                    self.assertEqual(len(lines), 3 if release else 2)
                    self.assertIsInstance(lines[0], AllocateLine)
                    self.assertIn("    example.run(", lines[1])
                    self.assertIn("stream=stream_2", lines[1])
                    self.assertEqual(wrapper.buffer_define_multi_stream, {workspace: 4})
                    self.assertEqual(
                        wrapper.buffer_args_multi_stream_intent, {workspace: 4} if release else {}
                    )
                    if release:
                        self.assertIsInstance(lines[2], FreeIfNotReusedLine)

    def outer_kernel(self, whole, vector_axes=("s:0", "r:0", "s:1")):
        kernel = self.kernel(
            whole=whole, space=(3, 32), reduction=(9,), vector_axes=vector_axes,
        )
        kernel.features.select_index_dtype = lambda: torch.int32
        kernel.current_node = mock.Mock()
        kernel.current_node.get_name.return_value = "outer"
        kernel._reduction_row_masks = {"outer": (kernel.range_trees[0].mask_name(),)}
        return kernel

    def test_multi_r_packing_and_keepdims_follow_planned_position(self):
        from torch._inductor.codegen.common import CSEProxy

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        cases = (
            (("r:0", "r:1", "s:0"), 0, "[RBLOCK, X0BLOCK_SUB]", "[None, None, :]"),
            (("s:0", "r:0", "r:1", "s:1"), 1, "[Y0BLOCK_SUB, RBLOCK, X1BLOCK_SUB]", "[:, None, None, :]"),
            (("s:0", "r:0", "r:1"), 1, "[X0BLOCK_SUB, RBLOCK]", "[:, None, None]"),
        )
        functions = {"sum": "tl.sum", "min": "triton_helpers.min2", "max": "triton_helpers.max2"}
        for (axes, dim, packed, view), (kind, function), whole in itertools.product(
            cases, functions.items(), (False, True),
        ):
            with self.subTest(axes=axes, kind=kind, whole=whole):
                space = (7, 128) if len(axes) == 4 else (128,)
                kernel = self.kernel(whole=whole, space=space, reduction=(3, 5), vector_axes=axes)
                kernel.current_node = mock.Mock()
                kernel.current_node.get_name.return_value = "out"
                kernel._reduction_row_masks = {"out": ()}
                dense = kernel.dense_size_list()
                value = kernel.cse.newvar(dtype=torch.float32, shape=tuple(dense))
                with V.set_ops_handler(CSEProxy(kernel, kernel.overrides())):
                    result = kernel.reduction(torch.float32, torch.float32, kind, value)
                    epilogue = ops.add(result, ops.constant(2, torch.float32)).value
                dense[dim:dim + 2] = ["1", "1"]
                self.assertEqual(tuple(map(str, result.shape)), tuple(dense))
                self.assertEqual(tuple(map(str, epilogue.shape)), tuple(dense))
                source = (kernel.compute if whole else kernel.post_loop_combine).getvalue()
                self.assertIn(f", {packed})", source)
                self.assertIn(f"{function}(", source)
                self.assertIn(f", {dim}){view}", source)

    def test_nonlast_reduction_emits_physical_dim_for_whole_and_looped(self):
        from torch._inductor import config
        from torch._inductor.codegen.common import CSEProxy
        from torch._inductor.codegen.triton import TritonKernel

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        cases = (
            ("sum", torch.int64, r"tl\.sum"),
            ("prod", torch.float32, r"triton_helpers\.prod"),
            ("min", torch.float16, r"triton_helpers\.min2"),
            ("max", torch.bfloat16, r"triton_helpers\.max2"),
            ("any", torch.bool, r"triton_helpers\.any"),
            ("xor_sum", torch.int32, r"tl\.xor_sum"),
            ("welford_reduce", torch.float32, None),
        )
        for whole, (kind, dtype, fn) in itertools.product((True, False), cases):
            with self.subTest(whole=whole, kind=kind), config.patch("triton.codegen_upcast_to_fp32", False):
                kernel = self.outer_kernel(whole)
                dense = tuple(kernel.dense_size_list())
                value = kernel.cse.newvar(dtype=dtype, shape=dense)
                with (
                    V.set_ops_handler(CSEProxy(kernel, kernel.overrides())),
                    mock.patch.object(
                        TritonKernel, "reduction", autospec=True, side_effect=TritonKernel.reduction,
                    ) as community,
                ):
                    result = kernel.reduction(dtype, dtype, kind, value)
                    self.assertIs(kernel.reduction(dtype, dtype, kind, value), result)
                    self.assertEqual(community.call_count, 2)
                self.assertIsNone(kernel._reduction_finalizer)
                self.assertEqual(kernel._reduction_mask_rows, ())
                components = result if isinstance(result, tuple) else (result,)
                for component in components:
                    self.assertEqual(tuple(map(str, component.shape)), (dense[0], "1", dense[2]))
                    self.assertIn(kernel.range_trees[0].mask_name(), component.mask_vars)
                emitted = kernel.compute.getvalue() + kernel.post_loop_combine.getvalue()
                self.assertNotIn("tl.permute(", emitted)
                if fn is not None:
                    self.assertRegex(emitted, rf"{fn}\(\w+, 1\)\[:, None, :\]")
                    if not whole:
                        self.assertIn(f"tl.full({kernel.dense_size_str()},", kernel.body.getvalue())
                        self.assertIn("[:, None, :]", kernel.post_loop_combine.getvalue())
                elif whole:
                    self.assertIn("axis=1, keep_dims=True", emitted)
                else:
                    self.assertRegex(emitted, r"triton_helpers\.welford(?:_raw)?\(\w+, \w+, \w+, 1\)")
                if dtype in (torch.float16, torch.bfloat16):
                    self.assertIn(f".to({kernel.dtype_to_str(dtype)})", kernel.post_loop_combine.getvalue())

    def test_argreduce_cache_separates_implicit_and_explicit_indices_in_both_layouts(self):
        from torch._inductor.codegen.common import CSEProxy

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        layouts = (("s:0", "r:0", "s:1"), ("s:0", "s:1", "r:0"))
        kinds = ("argmax", "argmin_value", "argmax_with_value")
        for whole, kind, axes in itertools.product((True, False), kinds, layouts):
            with self.subTest(whole=whole, kind=kind, axes=axes):
                kernel = self.outer_kernel(whole, axes)
                dense = tuple(kernel.dense_size_list())
                dim = axes.index("r:0")
                value = kernel.cse.newvar(dtype=torch.float32, shape=dense)
                indices = [kernel.cse.newvar(dtype=torch.int32, shape=dense) for _ in range(2)]
                dtype = torch.int64 if kind == "argmax" else torch.float32
                with V.set_ops_handler(CSEProxy(kernel, kernel.overrides())):
                    result = kernel.reduction(dtype, value.dtype, kind, (value, indices[0]))
                    self.assertIs(kernel.reduction(dtype, value.dtype, kind, (value, indices[0])), result)
                    self.assertIsNot(kernel.reduction(dtype, value.dtype, kind, (value, indices[1])), result)
                    implicit = kernel.reduction(dtype, value.dtype, kind, value)
                    self.assertIsNot(implicit, result)
                    self.assertIs(kernel.reduction(dtype, value.dtype, kind, value), implicit)
                self.assertIsNone(kernel._reduction_index)
                components = result if isinstance(result, tuple) else (result,)
                self.assertEqual(len(components), 2 if kind.endswith("_with_value") else 1)
                final = kernel.compute if whole else kernel.post_loop_combine
                op = "max" if kind.startswith("argmax") else "min"
                self.assertEqual(final.getvalue().count(f"triton_helpers.{op}_with_index("), 3)
                if whole:
                    self.assertIn("tl.broadcast_to(rindex,", kernel.compute.getvalue())
                else:
                    self.assertRegex(
                        kernel.compute.getvalue(), rf"{op}imum_with_index\([^)]*,\s*rindex\s*\)"
                    )
                self.assertRegex(final.getvalue(), rf"{op}_with_index\(\w+, .+, {dim}\)")
                self.assertIn("[:, None, :]" if dim == 1 else "[:, :, None]", final.getvalue())
                for component in components:
                    self.assertEqual(component.shape, (*dense[:dim], "1", *dense[dim + 1:]))

    def test_nonlast_finalizer_restores_scope_on_changed_community_call(self):
        from torch._inductor.codegen.triton import TritonKernel
        from torch_npu._inductor.codegen.kernel_analysis import CannotPlanReduction

        kernel = self.outer_kernel(True)
        value = kernel.cse.newvar(dtype=torch.float32, shape=tuple(kernel.dense_size_list()))

        def changed_call(owner, dtype, src_dtype, kind, operand):
            tile = owner.reduction_collapse_dims(owner.compute, operand, dtype)
            owner.reduction_resize_and_shape(f"tl.sum({tile}, 2, keep_dims=True)", tile.shape)

        with mock.patch.object(TritonKernel, "reduction", changed_call):
            with self.assertRaisesRegex(CannotPlanReduction, "unexpected community reduction finalizer"):
                kernel.reduction(value.dtype, value.dtype, "sum", value)
        self.assertIsNone(kernel._reduction_finalizer)
        self.assertEqual(kernel._reduction_mask_rows, ())

    def test_full_reduction_cse_and_epilogue_have_singleton_shape(self):
        from torch._inductor.codegen.common import CSEProxy

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        for whole, reduction, kind in itertools.product(
            (False, True), ((33,), (3, 11)), ("sum", "max"),
        ):
            with self.subTest(whole=whole, reduction=reduction, kind=kind):
                kernel = self.kernel(whole=whole, space=(), reduction=reduction)
                kernel.num_reduction = 0
                kernel.current_node = mock.Mock()
                kernel.current_node.get_name.return_value = "reduce"
                kernel._reduction_row_masks = {"reduce": ()}
                value = kernel.cse.newvar(dtype=torch.float32, shape=tuple(kernel.dense_size_list()))
                with V.set_ops_handler(CSEProxy(kernel, kernel.overrides())):
                    result = kernel.reduction(torch.float32, torch.float32, kind, value)
                    epilogue = ops.add(result, ops.constant(2, torch.float32)).value
                    self.assertIs(kernel.reduction(torch.float32, torch.float32, kind, value), result)
                expected = ("1",) * len(reduction)
                self.assertEqual(tuple(map(str, result.shape)), expected)
                self.assertEqual(tuple(map(str, epilogue.shape)), expected)

    def test_full_reduction_epilogue_keeps_symbolic_sizes_scalar(self):
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        self.graph.scheduler = None
        self.graph.removed_buffers = set()
        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        backend = NPUTritonScheduling(SimpleNamespace())
        s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
        for reduction, persistent in itertools.product(((33,), (3, 11)), (False, True)):
            with self.subTest(reduction=reduction, persistent=persistent):
                coordinate = plan_for((), reduction)
                roots = SplitTiling.build_roots(coordinate, self.sizevars)
                features = SIMDKernelFeatures([], sympy.S.One, sympy.prod(coordinate.kernel_ranges[1]))
                kernel = backend._create_schedule_kernel(
                    features, coordinate, roots, override_persistent_reduction=persistent,
                )
                x, *reductions = kernel.active_range_trees()
                self.assertEqual((x.prefix, x.numel, x.tensor_dim, x.grid_dim), ("x", 1, None, None))
                self.assertEqual([tree.plan for tree in reductions], list(kernel.execution_plan.roots))
                self.assertEqual([entry.root for entry in kernel.ordered_entries()], reductions)
                self.assertEqual(kernel.triton_tensor_ndim(), len(reduction))
                kernel.loop_emitter.begin_codegen()
                with V.set_kernel_handler(kernel), kernel.disable_reduction():
                    self.assertEqual(kernel.active_range_trees(), [x])
                    size = kernel.overrides.value_expr(s0 * s1, torch.float32)
                    constant = kernel.overrides.index_expr(sympy.Integer(2), torch.int32)
                    self.assertEqual(size.shape, ())
                    self.assertEqual(tuple(map(str, constant.shape)), ("1",) * len(reduction))

    def test_linear_kernel_helper_bindings(self):
        from types import ModuleType
        from torch._inductor.codegen.triton import TritonKernelOverrides
        from torch._inductor.runtime import triton_helpers as upstream_helpers
        from torch_npu._inductor.codegen.triton import NPULinearTritonKernel, NPUTritonKernel
        from torch_npu._inductor.runtime import triton_helpers as npu_helpers

        namespace = {}
        exec(NPULinearTritonKernel.gen_common_triton_imports(), namespace)
        helpers = namespace["triton_helpers"]
        self.assertIs(type(helpers), ModuleType)
        self.assertIs(helpers, npu_helpers.npu_adapted_upstream_helpers)
        self.assertNotIn("npu_triton_helpers", namespace)
        self.assertIs(NPULinearTritonKernel.overrides.frexp, TritonKernelOverrides.frexp)
        fallback_namespace = {}
        exec(NPUTritonKernel.gen_common_triton_imports(), fallback_namespace)
        self.assertIs(fallback_namespace["triton_helpers"], npu_helpers)
        overrides = {"frexp", "max2", "min2", "max_with_index", "min_with_index", "welford"}
        for name in overrides:
            helper = getattr(helpers, name)
            self.assertIs(helper, getattr(npu_helpers, name), name)
            self.assertIsNot(helper, getattr(upstream_helpers, name), name)
        self.assertIs(helpers.welford_raw, npu_helpers.welford_raw)
        for name, value in vars(upstream_helpers).items():
            if not name.startswith("__") and name not in overrides:
                self.assertIs(getattr(helpers, name), value, name)

    def test_program_mask_checks_actual_program_and_vector_blocks(self):
        from torch._inductor.codegen.triton import FixedTritonConfig

        kernel = self.kernel(space=(30,), reduction=())
        tree = kernel.range_trees[0]
        tree.plan = dataclasses.replace(
            tree.plan, extent=sympy.Integer(30), program_block=sympy.Integer(10), vector_block=sympy.Integer(8)
        )
        self.assertFalse(kernel._has_constant_mask(tree))
        tree.plan = dataclasses.replace(tree.plan, extent=sympy.Integer(32), program_block=sympy.Integer(10))
        self.assertFalse(kernel._has_constant_mask(tree))
        tree.plan = dataclasses.replace(tree.plan, program_block=sympy.Integer(16))
        self.assertTrue(kernel._has_constant_mask(tree))
        tree.plan = dataclasses.replace(tree.plan, vector_block=sympy.Symbol("V", positive=True, integer=True))
        self.assertFalse(kernel._has_constant_mask(tree))
        kernel.fixed_config = FixedTritonConfig({tree.block_size_str(): 8})
        self.assertTrue(kernel._has_constant_mask(tree))

    def test_projection_entries_follow_coordinates_and_reemit_for_each_loop(self):
        for whole in (False, True):
            with self.subTest(whole=whole):
                kernel = self.kernel(whole=whole, reduction=(6,))
                tree = kernel.range_trees[-1]
                projected = tree.lookup(sympy.Integer(2), sympy.Integer(3))
                self.assertIs(projected.root, tree)
                self.assertEqual(kernel.numof_reduction_axis(), 1)
                kernel.loop_emitter.begin_codegen()
                for region in range(2):
                    name = projected.codegen()
                    kernel.body.writeline(f"initialize({region})")
                    kernel.compute.writeline(f"consume({name})")
                    with kernel.disable_reduction():
                        kernel.compute.writeline(f"post({region})")
                kernel.loop_emitter.finish(kernel)
                source = kernel.body.getvalue()
                self.assertEqual(source.count(f"{name} ="), 1 if whole else 2)
                self.assertLess(source.index("r0_index ="), source.index(f"{name} ="))
                if whole:
                    self.assertLess(source.index("r0_index ="), source.index("initialize(0)"))
                else:
                    self.assertLess(source.index("initialize(0)"), source.index("for loop_r"))
                self.assertLess(source.index("consume("), source.index("post(0)"))

    def test_scalar_root_block_shape(self):
        from torch._inductor.codegen.triton import TritonSymbols

        kernel = self.kernel(reduction=(5, 7), vector_axes=("r:0", "r:1"))
        x, r0, r1 = kernel._planned_entry_symbols
        self.assertIsNone(kernel.range_tree_nodes[x].root.tensor_dim)
        self.assertEqual(TritonSymbols.get_block_shape(x), (1, 1))
        tmp = kernel.cse.newvar(dtype=torch.int32, shape=(7,))
        index = sympy.Symbol(tmp.name, integer=True)
        self.assertEqual(TritonSymbols.get_block_shape(index), (7,))
        self.assertEqual(TritonSymbols.get_block_shape(x + index), (1, 7))
        self.assertEqual(
            TritonSymbols.get_block_shape(x + r0 + r1),
            tuple(str(tree.block_size()) for tree in kernel.range_trees[1:]),
        )
        self.assertEqual(TritonSymbols.get_block_shape(sympy.S.Zero), ())

    def test_load_scope_version_selection(self):
        from torch._inductor.codegen.triton import TritonKernel
        from torch_npu._compat import _impl
        from torch_npu._inductor.codegen.triton import NPULinearTritonKernel, NPUTritonKernel

        point = _impl.compat_impl_container["triton_kernel_with_load_scope"]
        for version in ((2, 13), (2, 14), (2, 15)):
            with self.subTest(version=version), mock.patch.object(_impl, "CURRENT_VERSION", version):
                base = point.resolve()(TritonKernel)
                self.assertEqual(base is TritonKernel, version >= (2, 14))
        # Linear kernels specialize constant loads and delegate all other reads to this base.
        self.assertIs(NPULinearTritonKernel.get_load_buffer, NPUTritonKernel.get_load_buffer)
        for kernel_cls in (NPULinearTritonKernel.__base__, NPUTritonKernel):
            for method in ("load", "get_load_buffer"):
                self.assertEqual(
                    getattr(kernel_cls, method) is getattr(TritonKernel, method),
                    _impl.CURRENT_VERSION >= (2, 14),
                )

    def test_community_reissues_loop_local_indirect_load(self):
        from torch._inductor import config
        from torch_npu._inductor.codegen.triton import NPUTritonKernel

        self.graph.scheduler = None
        self.graph.removed_buffers = set()
        self.graph.graph_inputs = {}
        self.graph.constants = {}
        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        self.graph.is_unspec_arg = lambda name: False
        self.graph.get_dtype = lambda name: torch.int32 if name == "indices" else torch.float32
        rows, cols = sympy.Integer(13), sympy.Integer(67)
        kernel = NPUTritonKernel(
            {"x": rows, "r0_": cols},
            features=SIMDKernelFeatures([], rows, cols),
            override_persistent_reduction=False,
        )
        with V.set_kernel_handler(kernel), config.patch({
            "triton.dense_indexing": False,
            "triton.use_block_ptr": False,
        }):
            x, r = (tree.full_range().symbol() for tree in kernel.range_trees)
            index = kernel.load("indices", x)
            address = x + sympy.Symbol(index.name, integer=True)
            gathered = kernel.indirect_load("data", address)
            kernel.load("values", cols * x + r)
            with kernel.disable_reduction():
                # Only the index is defined before the loop.
                self.assertIs(kernel.load("indices", x), index)
                self.assertIsNot(kernel.indirect_load("data", address), gathered)
        source = kernel.body.getvalue()
        self.assertNotIn("eviction_policy", source)
        self.assertIn("other=0.0", source)

    def test_single_lane_load_uses_actual_schedule_mask(self):
        from torch._inductor.codegen.triton import FixedTritonConfig

        self.graph.is_unspec_arg = lambda name: name == "scalar_arg"
        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        for combo, rows in itertools.product((False, True), (4, 5)):
            with self.subTest(combo=combo, rows=rows):
                # The fixture assigns a vector block of two on each axis.
                kernel = self.kernel(space=(rows, 6), reduction=())
                kernel.is_combo_kernel = combo
                if not combo:
                    kernel.fixed_config = FixedTritonConfig({})
                index = sympy.S.Zero
                self.assertEqual(kernel.indexing(index).has_mask(), rows == 5)
                options = kernel._single_lane_indexing("scale", index)
                self.assertEqual(options is not None, rows == 4)
                self.assertIsNone(kernel._single_lane_indexing("scalar_arg", index))
                mask = kernel.cse.newvar(dtype=torch.bool, shape=(2, 2))
                with kernel.mask_loads(mask, -1):
                    self.assertIsNone(kernel._single_lane_indexing("scale", index))

    def test_single_lane_load_reused_after_reduction_loop(self):
        from torch._inductor import config

        self.graph.scheduler = None
        self.graph.removed_buffers = set()
        self.graph.is_unspec_arg = lambda name: False
        for dtype, upcast, expected, suffix in (
            (torch.float16, False, torch.float16, ""),
            (torch.bfloat16, True, torch.float32, ".to(tl.float32)"),
            (torch.bfloat16, False, torch.bfloat16, ""),
            (torch.float32, True, torch.float32, ""),
            (torch.int32, True, torch.int32, ""),
            (torch.bool, True, torch.bool, ".to(tl.int1)"),
        ):
            with self.subTest(dtype=dtype, upcast=upcast), config.patch(
                "triton.codegen_upcast_to_fp32", upcast
            ):
                self.graph.get_dtype = lambda name, dtype=dtype: dtype
                kernel = self.kernel()
                kernel._load_counts = collections.Counter()
                kernel.loop_emitter.begin_codegen()
                value = kernel.load("scale", sympy.S.Zero)
                self.assertEqual(value.dtype, expected)
                self.assertEqual(value.shape, (1, 1))
                kernel.compute.writeline(f"consume({value})")
                with kernel.disable_reduction():
                    self.assertIs(kernel.load("scale", sympy.S.Zero), value)
                    kernel.compute.writeline(f"post({value})")
                kernel.loop_emitter.finish(kernel)
                source = kernel.body.getvalue()
                self.assertEqual(kernel._load_counts["scale"], 1)
                self.assertEqual(source.count("tl.load("), 1)
                self.assertIn(f"tl.load(in_ptr0 + tl.arange(0, 1)){suffix}\n", source)
                self.assertLess(source.index("tl.reshape("), source.index("for loop_r"))

    def test_reduction_mask_only_prevents_load_hoisting(self):
        from torch._inductor import config

        kernel = self.kernel()
        x, r = kernel._planned_entry_symbols
        with config.patch("triton.dense_indexing", False):
            self.assertIs(kernel.get_load_buffer(kernel.indexing(x)), kernel.body)
            self.assertIs(kernel.get_load_buffer(kernel.indexing(r)), kernel.loads)

        dense = kernel.indexing(x, dense_indexing=True)
        self.assertFalse(dense.has_rindex())
        self.assertTrue(dense.has_rmask())
        self.assertIs(kernel.get_load_buffer(dense), kernel.loads)

        mask = kernel.cse.newvar(dtype=torch.bool, shape=tuple(kernel.dense_size_list()))
        with kernel.mask_loads(mask, 0):
            masked = kernel.indexing(x)
            self.assertTrue(masked.has_rmask())
            self.assertIs(kernel.get_load_buffer(masked), kernel.compute)

    def test_argreduce_passes_unit_r_input_directly_to_community(self):
        from torch._inductor.codegen.common import CSEProxy
        from torch._inductor.codegen.triton import TritonKernel

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        kernel = self.kernel(whole=True, reduction=(1,))
        kernel.current_node = mock.Mock()
        kernel.current_node.get_name.return_value = "arg"
        kernel.features.select_index_dtype = lambda: torch.int32
        kernel._reduction_row_masks = {"arg": ()}
        value = kernel.cse.newvar(dtype=torch.float32, shape=tuple(kernel.dense_size_list()))
        with (
            V.set_ops_handler(CSEProxy(kernel, kernel.overrides())),
            mock.patch.object(
                TritonKernel, "reduction", autospec=True, side_effect=TritonKernel.reduction,
            ) as reduction,
        ):
            kernel.reduction(torch.int64, torch.float32, "argmax", value)
        self.assertIs(reduction.call_args.args[-1], value)
        self.assertIn("tl.broadcast_to(rindex,", kernel.compute.getvalue())

    def test_reduction_mask_scope_preserves_memory_guards_and_restores_state(self):
        from torch._inductor.codegen.triton import TritonKernel
        from torch.utils._ordered_set import OrderedSet

        kernel = self.kernel(reduction=(3, 5))
        axis_masks = tuple(tree.mask_name() for tree in kernel.range_trees)
        row_mask, *reduction_masks = axis_masks
        kernel.current_node = mock.Mock()
        kernel.current_node.get_name.return_value = "reduce"
        kernel._reduction_row_masks = {"reduce": (row_mask,)}
        shape = tuple(kernel.dense_size_list())

        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int64):
            with self.subTest(dtype=dtype):
                value = kernel.cse.newvar(dtype=dtype, shape=shape)
                result = kernel.cse.newvar(dtype=dtype, shape=(shape[0], 1, 1))

                def community_reduce(owner, output_dtype, src_dtype, kind, operand):
                    self.assertIs(operand, value)
                    self.assertEqual(
                        (output_dtype, src_dtype, kind), (dtype, dtype, "sum")
                    )
                    masks = OrderedSet(axis_masks)
                    owner.filter_masks(masks)
                    self.assertEqual(masks, OrderedSet(reduction_masks))
                    return result

                with mock.patch.object(TritonKernel, "reduction", community_reduce):
                    self.assertIs(kernel.reduction(dtype, dtype, "sum", value), result)
                self.assertEqual(set(result.mask_vars), {row_mask})
                self.assertEqual(kernel._reduction_mask_rows, ())
                masks = OrderedSet(axis_masks)
                kernel.filter_masks(masks)
                self.assertEqual(masks, OrderedSet(axis_masks))

        with mock.patch.object(
            TritonKernel, "reduction", side_effect=RuntimeError("reduction fault")
        ):
            with self.assertRaisesRegex(RuntimeError, "reduction fault"):
                kernel.reduction(value.dtype, value.dtype, "sum", value)
        self.assertEqual(kernel._reduction_mask_rows, ())
        masks = OrderedSet(axis_masks)
        kernel.filter_masks(masks)
        self.assertEqual(masks, OrderedSet(axis_masks))

    def test_reduction_cse_distinguishes_contribution_masks(self):
        from torch._inductor.codegen.common import CSEProxy

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        kinds = ("sum", "min", "max", "argmin", "argmax", "welford_reduce", "welford_combine")
        for whole, kind in itertools.product((True, False), kinds):
            with self.subTest(whole=whole, kind=kind):
                kernel = self.kernel(whole=whole)
                kernel.num_reduction = 0
                kernel.current_node = mock.Mock()
                kernel.current_node.get_name.return_value = "reduce"
                kernel.features.select_index_dtype = lambda: torch.int32
                row = kernel.range_trees[0].mask_name()
                kernel._reduction_row_masks = {"reduce": (row,)}
                shape = tuple(kernel.dense_size_list())
                values = tuple(
                    kernel.cse.newvar(dtype=torch.float32, shape=shape)
                    for _ in range(3 if kind == "welford_combine" else 1)
                )
                value = values if kind == "welford_combine" else values[0]
                dtype = torch.int64 if kind in ("argmin", "argmax") else torch.float32
                with V.set_ops_handler(CSEProxy(kernel, kernel.overrides())):
                    reduced = kernel.reduction(dtype, torch.float32, kind, value)
                    self.assertIs(kernel.reduction(dtype, torch.float32, kind, value), reduced)
                    unguarded_source = kernel.compute.getvalue()
                    kernel._reduction_row_masks["reduce"] = ()
                    guarded = kernel.reduction(dtype, torch.float32, kind, value)
                    self.assertIsNot(guarded, reduced)
                    self.assertIs(kernel.reduction(dtype, torch.float32, kind, value), guarded)
                results = reduced if isinstance(reduced, tuple) else (reduced,)
                for component in results:
                    self.assertIn(row, component.mask_vars)
                self.assertNotRegex(unguarded_source, rf"\b{row}\b")
                self.assertRegex(kernel.compute.getvalue()[len(unguarded_source):], rf"\b{row}\b")
                if not whole:
                    self.assertIn(kernel.range_trees[-1].mask_name(), unguarded_source)
                self.assertEqual(kernel._reduction_mask_rows, ())
                self.assertEqual(kernel.cse.clone().augment_key("value"), kernel.cse.augment_key("value"))

    def test_welford_cache_and_formulas_follow_group_masks(self):
        from torch._inductor.codegen.common import CSEProxy
        from torch_npu._inductor import config as npu_config

        self.graph.get_current_device_or_throw = lambda: torch.device("npu")
        for two_pass in (False, True):
            kernel = self.kernel(whole=True)
            kernel.num_reduction = 0
            kernel.current_node = mock.Mock()
            row = kernel.range_trees[0].mask_name()
            kernel._reduction_row_masks = {"elided": (row,), "guarded": ()}
            value = kernel.cse.newvar(dtype=torch.float32, shape=tuple(kernel.dense_size_list()))
            results = []
            with (
                self.subTest(two_pass=two_pass),
                mock.patch.object(npu_config, "enable_welford_two_pass", two_pass),
                V.set_ops_handler(CSEProxy(kernel, kernel.overrides())),
            ):
                for name in ("elided", "guarded"):
                    kernel.current_node.get_name.return_value = name
                    before = kernel.compute.getvalue()
                    result = kernel.reduction(torch.float32, torch.float32, "welford_reduce", value)
                    source = kernel.compute.getvalue()[len(before):]
                    self.assertIs(
                        kernel.reduction(torch.float32, torch.float32, "welford_reduce", value), result,
                    )
                    results.append(result)
                    self.assertEqual(kernel._reduction_mask_rows, ())
                    self.assertEqual(row in source, name == "guarded")
                    self.assertIn("_acc_m2" if two_pass else "_acc_sum_sq", source)
                    self.assertNotIn("welford_centered", source)
                self.assertIsNot(results[0], results[1])
                self.assertTrue(all(row in component.mask_vars for component in results[0]))

    def test_runtime_nan_assertions_keep_reduction_row_masks(self):
        from torch._inductor import config

        kernel = self.kernel()
        kernel.reduction_plans = {"reduce": object()}
        with config.patch("runtime_triton_nan_asserts", True):
            self.assertEqual(kernel._plan_reduction_masks(()), {"reduce": ()})

    def test_store_guard_query_uses_community_indexing_without_emitting(self):
        from torch._inductor import config
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.codegen.codegen_contracts import AccessKey, AccessPlan
        from torch_npu._inductor.codegen.kernel_analysis import ReductionAnalysis

        kernel = self.kernel(space=(3, 5))
        x, y, _ = kernel.execution_plan.roots
        row_masks = tuple(tree.mask_name() for tree in kernel.range_trees[:2])
        stride = sympy.Symbol("stride", integer=True, positive=True)
        layout = ReductionAnalysis.for_region(kernel.execution_plan).result
        key = AccessKey("out", 0, "store_reduction", "out", stride * x.index + y.index, (), "torch.float32", None)
        plan = AccessPlan(key, layout.axes, layout)
        fragments = (kernel.body, kernel.indexing_code, kernel.compute, kernel.post_loop_store)
        before = tuple(buffer.getvalue() for buffer in fragments)
        entries = tuple(kernel.range_tree_nodes)
        with config.patch({
            "triton.use_block_ptr": False,
            "triton.use_tensor_descriptor": True,
            "triton.dense_indexing": False,
        }):
            self.assertEqual(kernel._store_guard_masks(plan), OrderedSet(row_masks))
            projected = dataclasses.replace(key, address=ModularIndexing(x.index, 1, 2) + stride * y.index)
            self.assertEqual(
                kernel._store_guard_masks(dataclasses.replace(plan, key=projected)), OrderedSet(row_masks),
            )
            one_axis = dataclasses.replace(key, address=y.index)
            self.assertEqual(
                kernel._store_guard_masks(dataclasses.replace(plan, key=one_axis)), OrderedSet(row_masks[1:]),
            )
            dense = dataclasses.replace(one_axis, kind="store")
            self.assertEqual(
                kernel._store_guard_masks(dataclasses.replace(plan, key=dense)), OrderedSet(row_masks),
            )
            constant = dataclasses.replace(key, address=sympy.S.Zero)
            self.assertFalse(kernel._store_guard_masks(dataclasses.replace(plan, key=constant)))
            atomic = dataclasses.replace(constant, kind="store", mode="atomic_add")
            self.assertEqual(
                kernel._store_guard_masks(dataclasses.replace(plan, key=atomic)), OrderedSet(row_masks),
            )
        self.assertEqual(tuple(buffer.getvalue() for buffer in fragments), before)
        self.assertEqual(tuple(kernel.range_tree_nodes), entries)
        self.assertTrue(kernel.inside_reduction)

    def test_linear_kernel_uses_regular_indexing_regardless_of_block_ptr_config(self):
        from torch._inductor import config
        from torch._inductor.codegen.triton import IndexingOptions
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.codegen.codegen_contracts import AccessKey, AccessPlan
        from torch_npu._inductor.codegen.kernel_analysis import ReductionAnalysis

        kernel = self.kernel(space=(53,))
        self.graph._shape_env = self.sizevars.shape_env
        tree = kernel.range_trees[0]
        x, r = kernel._planned_entry_symbols
        layout = ReductionAnalysis.for_region(kernel.execution_plan).result
        key = AccessKey("out", 0, "store_reduction", "out", tree.plan.index, (), "torch.float32", None)
        plan = AccessPlan(key, layout.axes, layout)
        atomic = dataclasses.replace(key, kind="store", mode="atomic_add")
        expected_masks = OrderedSet([tree.mask_name()])
        for enabled in (False, True):
            with self.subTest(use_block_ptr=enabled), config.patch("triton.use_block_ptr", enabled):
                self.assertIsInstance(kernel.indexing(5 * x + r, block_ptr=True), IndexingOptions)
                self.assertEqual(kernel._store_guard_masks(plan), expected_masks)
                self.assertEqual(kernel._store_guard_masks(dataclasses.replace(plan, key=atomic)), expected_masks)


class TestScheduledCoordinatePlan(unittest.TestCase):
    """Exercise actual value movement and a non-trailing reduction on device."""

    def setUp(self):
        from torch._inductor import config
        from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(config.patch({"force_disable_caches": True, "compile_threads": 1}))
        stack.enter_context(mock.patch.object(
            NPUCombinedScheduling, "_codegen_upstream",
            side_effect=AssertionError("unexpected community fallback"),
        ))

    def test_bool_mask_where_load_precision(self):
        from torch._inductor import config

        # A broadcast select must preserve signed zero, even for a transposed input.
        mask = torch.tensor([True, False, True, False, True])[:, None]
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype), config.patch("triton.codegen_upcast_to_fp32", True):
                left = torch.arange(35, dtype=dtype).view(7, 5).t()
                right = torch.tensor([[-0.0, 0.0, float("nan"), 1, -2, 3, 4]], dtype=dtype)
                expected = torch.where(mask, left, right)
                actual = torch.compile(torch.where, fullgraph=True)(mask.npu(), left.npu(), right.npu()).cpu()
                valid = ~expected.isnan()
                torch.testing.assert_close(actual.isnan(), expected.isnan())
                torch.testing.assert_close(actual.view(torch.int16)[valid], expected.view(torch.int16)[valid])

    def test_outer_sum_physical_dimension_reaches_load_sum_and_epilogue(self):
        from torch_npu._inductor.codegen.triton import NPULinearTritonKernel

        def fn(x, bias):
            return x.sum(dim=2).sum(dim=1) + bias

        layouts = []
        emit = NPULinearTritonKernel.codegen_kernel

        def record(kernel, *args, **kwargs):
            layouts.extend(plan.layout for plan in kernel.reduction_plans.values())
            return emit(kernel, *args, **kwargs)

        x = torch.randint(-8, 9, (257, 16, 4, 128), dtype=torch.int64)
        bias = torch.arange(128)
        with mock.patch.object(NPULinearTritonKernel, "codegen_kernel", record):
            actual = torch.compile(fn, fullgraph=True, dynamic=False)(x.npu(), bias.npu())
        torch.testing.assert_close(actual.cpu(), fn(x, bias))
        (layout,) = layouts
        self.assertEqual(layout.input_layout.axes, ("s:0", "r:0", "s:1"))
        self.assertEqual(layout.reduction_dim, 1)
        self.assertEqual(layout.input_layout.result_projection, (0, 2))


if __name__ == "__main__":
    unittest.main()
