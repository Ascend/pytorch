"""Reduction-layout/state contracts consumed by independent tensor oracles."""

import contextlib
import dataclasses
import itertools
import math
import unittest
from unittest import mock

import sympy
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from torch._inductor import config
from torch._inductor.loop_body import LoopBody
from torch._inductor.virtualized import V, ops

from torch_npu._inductor.codegen.codegen_contracts import ValueLayout
from torch_npu._inductor.codegen.kernel_analysis import (
    ReductionAnalysis,
    CannotPlanReduction,
)
from torch_npu._inductor.codegen.loop_body import reindex_loop_body
from torch_npu._inductor.codegen.split_tiling import SplitTiling, _AxisSelection
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.axis_analysis import NPUAxisAnalyzer
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.runtime import triton_helpers as npu_helpers
from torch_npu._inductor.runtime.triton_helpers import (
    npu_adapted_upstream_helpers as triton_helpers,
)
from test_linear_codegen_access_plan import AccessTransform, TensorOps, transform_value
from test_linear_codegen_loop_body import snapshot
import test_linear_codegen_axis_analysis as fixtures


@triton.jit
def _triplet_helper(
    mean_ptr, m2_ptr, weight_ptr, output, N: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    mean = tl.load(mean_ptr + lane, lane < N, 0)
    m2 = tl.load(m2_ptr + lane, lane < N, 0)
    weight = tl.load(weight_ptr + lane, lane < N, 0)
    result_mean, result_m2, result_weight = npu_helpers.welford(mean, m2, weight, 0)
    tl.store(output, result_mean)
    tl.store(output + 1, result_m2)
    tl.store(output + 2, result_weight)


@triton.jit
def _arg_helper(
    value_ptr,
    index_ptr,
    output,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX_MAX: tl.constexpr,
    MAX: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    neutral = -float("inf") if MAX else float("inf")
    value = tl.load(value_ptr + lane, lane < N, neutral)
    index = tl.load(index_ptr + lane, lane < N, INDEX_MAX)
    if MAX:
        _, result = triton_helpers.max_with_index(value, index, 0)
    else:
        _, result = triton_helpers.min_with_index(value, index, 0)
    tl.store(output, result)


def pack_value(value, plan, handler):
    layout = plan.layout
    if layout.permutation != tuple(range(len(layout.input_layout.axes))):
        value = handler.permute(value, layout.permutation)
    return handler.reshape(value, layout.packed_shape)


def restore_for_consumer(value, plan, consumer_layout, handler):
    source = plan.layout.result
    if consumer_layout.region_id != source.region_id:
        raise CannotPlanReduction(
            "result_layout",
            "cross-region result reuse requires a completion/lifetime contract",
        )
    transform = AccessTransform(
        source.axes, consumer_layout.axes, consumer_layout.shape
    )
    value = handler.reshape(value, source.shape)
    return transform_value(value, transform, handler)


def execution_selection(candidate):
    """Test-only reconstruction for making an alternative to an existing plan."""
    roots = candidate.roots
    whole = tuple(r.axis_id for r in roots if r.traversal == "whole")
    order = candidate.loop_order + whole
    return _AxisSelection(
        order,
        tuple(
            r.axis_id
            for r in sorted(
                (r for r in roots if r.grid_dim is not None), key=lambda r: r.grid_dim
            )
        ),
        tuple(
            r.axis_id
            for r in sorted(
                (r for r in roots if r.tensor_dim is not None),
                key=lambda r: r.tensor_dim,
            )
        ),
        whole,
    )


class TestReductionPlans(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node
    coordinate_plan = fixtures.TestCoordinateLinearization.plan

    def make(
        self,
        kind="sum",
        space=(2,),
        reduction=(3, 5),
        *,
        blocks=None,
        whole=False,
        dtype=torch.float32,
        explicit_index=False,
        fn=None,
        contiguous=True,
        upcast=True,
    ):
        def default(i, r):
            ridx = sum(v * math.prod(reduction[j + 1 :]) for j, v in enumerate(r))
            sidx = sum(v * math.prod(space[j + 1 :]) for j, v in enumerate(i))
            index = math.prod(reduction) * sidx + ridx
            value = ops.load("input", index)
            if kind == "scan":

                def combine(a, b):
                    return ops.mul(b[0], a[0]), ops.add(ops.mul(b[0], a[1]), b[1])

                scale, bias = ops.scan(
                    (dtype, dtype), combine, (value, ops.load("bias", index))
                )
                ops.store("scale_out", index, scale)
                return ops.store("out", index, bias)
            if kind == "welford_combine":
                value = (value, ops.load("m2", index), ops.load("weight", index))
            if explicit_index:
                value = (value, ops.index_expr(ridx, torch.int64))
            output_dtype = torch.int64 if kind in ("argmax", "argmin") else dtype
            result = ops.reduction(output_dtype, dtype, kind, value)
            if kind.startswith("welford"):
                for name, item in zip(("mean", "m2_out", "count"), result):
                    ops.store_reduction(name, sidx, item)
                return None
            return ops.store_reduction("out", sidx, result)

        node = self.node("reduction", space, reduction, fn=fn or default)
        coordinate = self.coordinate_plan([node])
        mapping = coordinate.node_maps[0]
        body = reindex_loop_body(node._body, mapping, self.sizevars)
        group = SplitTiling.build_roots(coordinate, self.sizevars)
        symbols = tuple(body.var_ranges)
        selection = SplitTiling.select_axes(
            coordinate,
            tuple(body.indexing_exprs.values()),
            symbols,
            self.sizevars,
            vector_core_count=56,
            contiguous_reduction=contiguous,
            persistent_reduction=whole,
            enable_no_loop=False,
        )
        vector = []
        program = []
        for root in group:
            axis = root.axis_id
            if axis in selection.vector_axes and not (
                root.role == "reduction" and whole
            ):
                value = (
                    root.extent
                    if root.role == "spatial" or blocks is None
                    else blocks[int(axis.split(":")[1])]
                )
                vector.append((root.axis_id, sympy.Integer(int(value))))
            if axis in selection.split_axes:
                program.append((root.axis_id, sympy.Integer(int(root.extent))))
        candidate = SplitTiling.build_execution(
            group, selection, vector_blocks=tuple(vector), program_blocks=tuple(program)
        )
        facts = ReductionAnalysis.collect_reduction_facts(
            body,
            node.get_name(),
            mapping.region_id,
            self.sizevars,
            self.graph.get_dtype,
        )
        self.assertEqual(len(facts), 1)
        bindings = tuple(zip(body.var_ranges, (r.axis_id for r in group)))
        spec = ReductionAnalysis.plan_reduction(
            facts[0],
            candidate,
            bindings,
            self.sizevars,
            upcast_low_precision=upcast,
        )
        return node, body, candidate, bindings, spec

    def test_two_r_axes_pack_values_without_merging_roots(self):
        _, _, candidate, _, spec = self.make()
        self.assertEqual(spec.layout.reduction_roots, ("r:0", "r:1"))
        self.assertEqual(spec.layout.packed_shape, (2, 15))
        self.assertEqual(tuple(r.extent for r in candidate.roots), (2, 3, 5))
        data = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
        packed = pack_value(data, spec, TensorOps)
        torch.testing.assert_close(
            packed.sum(spec.layout.reduction_dim), data.sum((1, 2))
        )
        self.assertEqual(spec.logical_count, 15)
        self.assertEqual(spec.coverage, "loop")

    def test_nonadjacent_r_and_multiple_kept_axes(self):
        _, _, candidate, bindings, spec = self.make(space=(2, 3), reduction=(2, 4))
        layout = ValueLayout(
            spec.fact.region_id,
            "main",
            ("s:1", "r:1", "s:0", "r:0"),
            (3, 4, 2, 2),
            (0, 2),
        )
        spec = ReductionAnalysis.plan_reduction(
            spec.fact,
            candidate,
            bindings,
            self.sizevars,
            input_layout=layout,
            upcast_low_precision=True,
        )
        canonical = torch.arange(48, dtype=torch.float32).reshape(2, 3, 2, 4)
        packed = pack_value(
            canonical.permute(1, 3, 0, 2), spec, TensorOps
        )
        self.assertEqual(spec.layout.permutation, (0, 2, 3, 1))
        self.assertEqual(spec.layout.packed_shape, (3, 2, 8))
        result = packed.sum(-1)
        torch.testing.assert_close(result, canonical.sum((2, 3)).t())
        target = candidate.value_layout
        restored = restore_for_consumer(
            result, spec, target, TensorOps
        )
        torch.testing.assert_close(
            restored, canonical.sum((2, 3), keepdim=True).expand_as(canonical)
        )
        self.assertEqual(
            spec.layout.keepdims.shape, (3, 1, 2, 1)
        )

    def test_scalar_outer_is_part_of_completion_but_not_value_shape(self):
        _, _, candidate, _, spec = self.make(
            space=(2, 3), reduction=(4, 5), contiguous=False
        )
        self.assertEqual(spec.layout.kept_roots, ("s:0", "s:1"))
        self.assertEqual(spec.layout.reduction_roots, ("r:0", "r:1"))
        for root in spec.layout.kept_roots:
            self.assertEqual(
                next(e.traversal for e in candidate.roots if e.axis_id == root),
                "scalar",
            )
        self.assertEqual(spec.layout.result.shape, ())

    def test_loop_sum_tail_has_exact_domain_count_and_neutral_padding(self):
        _, _, candidate, _, spec = self.make(blocks=(2, 4))
        self.assertEqual(spec.layout.packed_shape, (2, 8))
        values = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
        state = torch.zeros(2, 8)
        covered = []
        for a, b in itertools.product(range(0, 3, 2), range(0, 5, 4)):
            tile = torch.full((2, 2, 4), float("nan"))
            for i, j in itertools.product(range(2), range(4)):
                if a + i < 3 and b + j < 5:
                    tile[:, i, j] = values[:, a + i, b + j]
                    covered.append((a + i, b + j))
            valid = ~torch.isnan(tile)
            packed = pack_value(
                torch.where(valid, tile, 0.0), spec, TensorOps
            )
            state += packed
        self.assertEqual(sorted(covered), list(itertools.product(range(3), range(5))))
        torch.testing.assert_close(state.sum(-1), values.sum((1, 2)))

    def test_full_reduction_and_unit_r_have_scalar_result(self):
        for reduction in ((3, 5), (1,)):
            *_, spec = self.make(space=(), reduction=reduction, whole=True)
            self.assertEqual(spec.layout.result.shape, ())
            self.assertEqual(spec.layout.reduction_dim, 0)
            self.assertEqual(spec.coverage, "whole")
            self.assertIsNone(spec.update_helper)
            value = torch.arange(math.prod(reduction), dtype=torch.float32).reshape(
                reduction
            )
            torch.testing.assert_close(
                pack_value(value, spec, TensorOps).sum(0), value.sum()
            )

    def test_argreduce_preserves_logical_domain_with_padded_tiles(self):
        for kind in ("argmax", "argmin"):
            *_, spec = self.make(kind, blocks=(2, 4))
            self.assertEqual(spec.layout.reduction_roots, ("r:0", "r:1"))
            self.assertEqual(spec.layout.packed_shape, (2, 8))
            self.assertEqual(spec.logical_count, 15)
            self.assertEqual(spec.nan_rule, "community_argreduce_nan_and_lowest_index")
            self.assertIsNone(spec.index_input)

    def test_explicit_arg_index_provenance_is_preserved(self):
        *_, spec = self.make("argmax", explicit_index=True)
        self.assertIsNotNone(spec.index_input)
        self.assertEqual(spec.index_input, spec.fact.inputs[1])
        self.assertEqual(
            spec.finalize_helper,
            "torch_npu._inductor.runtime.triton_helpers.max_with_index",
        )

    def test_scan_order_rejects_interleaved_outer_lanes(self):
        with self.assertRaisesRegex(CannotPlanReduction, "interleave"):
            self.make("scan", blocks=(2, 2))
        for blocks in ((1, 2), (2, 5)):
            _, body, _, _, spec = self.make("scan", blocks=blocks)

            self.assertEqual(spec.algorithm, "ordered_associative_scan")
            block, position = spec.fact.site
            graph = (body.root_block if block is None else body.subblocks[block]).graph
            scan = tuple(graph.nodes)[position]
            self.assertIs(
                body.submodules[scan.target].clone.func, LoopBody.bind_scan_shim
            )
            self.assertEqual(len(spec.output_components), 2)
            self.assertEqual(spec.carry_rule, "last_valid_packed_lane")
            self.assertEqual(spec.output_ready, "after_each_valid_prefix_tile")

    def test_scan_rejects_padding_holes_and_uses_last_valid_carry(self):
        _, _, candidate, bindings, spec = self.make("scan", whole=True)
        padded = SplitTiling.build_execution(
            candidate.roots,
            execution_selection(candidate),
            vector_blocks=tuple(
                (r.axis_id, sympy.Integer(1 << (int(r.extent) - 1).bit_length()))
                for r in candidate.roots
                if r.tensor_dim is not None
            ),
        )
        with self.assertRaisesRegex(CannotPlanReduction, "padding would enter"):
            ReductionAnalysis.plan_reduction(
                spec.fact, padded, bindings, self.sizevars, upcast_low_precision=True
            )
        *_, safe = self.make("scan", space=(1,), blocks=(1, 8))
        self.assertEqual(safe.carry_rule, "last_valid_packed_lane")
        previous = 0.0
        for _ in range(3):
            local = 0.0
            outputs = []
            scales = []
            scale = 1.0
            for lane in range(8):
                a, b = (2.0, 1.0) if lane < 5 else (0.0, 0.0)
                scale, local = a * scale, a * local + b
                scales.append(scale)
                outputs.append(local)
            self.assertEqual(outputs[-1], 0.0)
            previous = scales[4] * previous + outputs[4]
        self.assertEqual(previous, 2**15 - 1)

    def test_symbolic_scan_blocks_do_not_imply_a_safe_tile_order(self):
        _, _, candidate, bindings, spec = self.make("scan", blocks=(1, 5))
        parameter = sympy.Symbol("INNER", integer=True, positive=True)
        inner = dataclasses.replace(candidate.roots[-1], vector_block=parameter)
        changed = dataclasses.replace(
            candidate,
            roots=(*candidate.roots[:-1], inner),
        )
        # One outer lane makes an arbitrary positive inner tile sequential.
        allowed = ReductionAnalysis.plan_reduction(
            spec.fact,
            changed,
            bindings,
            self.sizevars,
            upcast_low_precision=True,
        )
        self.assertEqual(allowed.carry_rule, "last_valid_packed_lane")
        outer = dataclasses.replace(changed.roots[-2], vector_block=sympy.Integer(2))
        unsafe = dataclasses.replace(
            changed,
            roots=(*changed.roots[:-2], outer, inner),
        )
        with self.assertRaisesRegex(CannotPlanReduction, "interleave"):
            ReductionAnalysis.plan_reduction(
                spec.fact,
                unsafe,
                bindings,
                self.sizevars,
                upcast_low_precision=True,
            )

    def test_noncommutative_scan_packing_preserves_sequence(self):
        *_, spec = self.make("scan", space=(1,), whole=True)
        scale = torch.tensor([1.0, 2.0, 1.0, 3.0, 1.0] * 3).reshape(1, 3, 5)
        bias = torch.arange(1, 16, dtype=torch.float32).reshape(1, 3, 5)
        a = pack_value(scale, spec, TensorOps)[0]
        b = pack_value(bias, spec, TensorOps)[0]
        result = []
        state = 0.0
        for x, y in zip(a, b):
            state = x * state + y
            result.append(float(state))
        expected = []
        state = 0.0
        for i, j in itertools.product(range(3), range(5)):
            state = float(scale[0, i, j]) * state + float(bias[0, i, j])
            expected.append(state)
        self.assertEqual(result, expected)

    def test_welford_whole_and_loop_follow_baseline_algorithm_switch(self):
        for two_pass in (False, True):
            with self.subTest(two_pass=two_pass), mock.patch.object(
                npu_config, "enable_welford_two_pass", two_pass
            ):
                *_, whole = self.make("welford_reduce", whole=True)
                *_, online = self.make("welford_reduce", blocks=(2, 4))
                self.assertEqual(whole.algorithm, "npu_centered_two_pass" if two_pass else "npu_raw_moments")
                self.assertEqual(online.algorithm, "online_welford_two_pass" if two_pass else "online_welford_raw_moments")
                self.assertEqual(whole.count_mode, "logical_domain")
                self.assertEqual(online.count_mode, "valid_samples")
                self.assertEqual(whole.output_components, ("mean", "m2", "weight"))
                helper = "welford" if two_pass else "welford_raw"
                self.assertEqual(online.finalize_helper, f"torch_npu._inductor.runtime.triton_helpers.{helper}")
                self.assertEqual(whole.logical_count, 15)

    def test_large_mean_small_variance_retains_centered_choice(self):
        with mock.patch.object(npu_config, "enable_welford_two_pass", True):
            *_, centered = self.make("welford_reduce", reduction=(4,), whole=True)
        x = torch.tensor([10000.0, 10000.25, 10000.5, 10000.75], dtype=torch.float32)
        raw_m2 = (x * x).sum() - x.sum() * x.sum() / int(centered.logical_count)
        centered_m2 = ((x - x.mean()) ** 2).sum()
        reference = ((x.double() - x.double().mean()) ** 2).sum()
        self.assertEqual(centered.algorithm, "npu_centered_two_pass")
        self.assertNotEqual(float(raw_m2), float(reference))
        torch.testing.assert_close(centered_m2.double(), reference)

    def test_online_welford_tail_count_ignores_only_padding(self):
        *_, spec = self.make("welford_reduce", blocks=(2, 4), dtype=torch.float64)
        x = torch.arange(30, dtype=torch.float64).reshape(2, 3, 5) / 7
        mean = torch.zeros(2, 8, dtype=torch.float64)
        m2 = torch.zeros_like(mean)
        weight = torch.zeros_like(mean)
        for a, b in itertools.product(range(0, 3, 2), range(0, 5, 4)):
            tile = torch.zeros(2, 2, 4, dtype=torch.float64)
            valid = torch.zeros(2, 2, 4, dtype=torch.bool)
            for i, j in itertools.product(range(2), range(4)):
                if a + i < 3 and b + j < 5:
                    tile[:, i, j] = x[:, a + i, b + j]
                    valid[:, i, j] = True
            value = pack_value(tile, spec, TensorOps)
            mask = pack_value(valid, spec, TensorOps)
            delta = value - mean
            new_weight = weight + 1
            new_mean = mean + delta / new_weight
            m2 = torch.where(mask, m2 + delta * (value - new_mean), m2)
            mean = torch.where(mask, new_mean, mean)
            weight = torch.where(mask, new_weight, weight)
        total = weight.sum(-1)
        summed = (weight * mean).sum(-1)
        final_mean = summed / total
        final_m2 = (m2 + weight * (mean - final_mean[:, None]).square()).sum(-1)
        torch.testing.assert_close(total, torch.full((2,), 15.0, dtype=torch.float64))
        torch.testing.assert_close(final_mean, x.mean((1, 2)))
        torch.testing.assert_close(final_m2, x.var((1, 2), correction=0) * 15)

    def test_combine_uses_input_weights_not_logical_capacity(self):
        *_, spec = self.make(
            "welford_combine", space=(1,), reduction=(3,), blocks=(2,)
        )

        self.assertEqual(spec.count_mode, "input_weights")
        self.assertEqual(spec.weight_input, spec.fact.inputs[2])
        mean = torch.tensor([1.0, 0.0, 4.0], dtype=torch.float64)
        m2 = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)
        weight = torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64)
        samples = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
        w = weight.sum()
        mu = (weight * mean).sum() / w
        moment = (m2 + weight * (mean - mu).square()).sum()
        torch.testing.assert_close(mu, samples.mean())
        torch.testing.assert_close(moment, ((samples - samples.mean()) ** 2).sum())
        weight = torch.tensor([2.0, 0.0, 3.0])
        self.assertNotEqual(float(weight.sum()), float(spec.logical_count))
        for two_pass in (False, True):
            with mock.patch.object(npu_config, "enable_welford_two_pass", two_pass):
                *_, loop = self.make("welford_combine", reduction=(3,), blocks=(2,))
                self.assertEqual(loop.algorithm, "weighted_online_two_pass" if two_pass else "weighted_online_raw_moments")

    def test_persistent_welford_combine_requests_baseline_fallback(self):
        with self.assertRaisesRegex(CannotPlanReduction, "persistent Welford combine"):
            self.make("welford_combine", space=(1,), reduction=(3,), whole=True)

    def test_masked_sample_fill_counts_as_a_logical_sample(self):
        def fn(i, r):
            x = ops.masked(
                ops.lt(ops.index_expr(r[0], torch.int32), ops.constant(3, torch.int32)),
                lambda: ops.load("input", r[0]),
                7.0,
            )
            mean, m2, weight = ops.reduction(
                torch.float32, torch.float32, "welford_reduce", x
            )
            return ops.store_reduction("out", i[0], mean)

        *_, spec = self.make("welford_reduce", reduction=(5,), whole=True, fn=fn)
        self.assertEqual(spec.logical_count, 5)
        self.assertEqual(spec.count_mode, "logical_domain")
        self.assertEqual(spec.fact.masks, ())
        values = torch.tensor([1.0, 2.0, 3.0, 7.0, 7.0])
        self.assertEqual(values.numel(), int(spec.logical_count))

    def test_accumulation_dtypes_match_community_reductions(self):
        for kind, src, acc in (
            ("sum", torch.float16, "torch.float32"),
            ("prod", torch.bfloat16, "torch.float32"),
            ("sum", torch.int8, "torch.int32"),
        ):
            *_, spec = self.make(kind, reduction=(5,), blocks=(3,), dtype=src)
            self.assertEqual(spec.accumulation_dtypes, (acc,))

    def test_explicit_precision_policy_matches_community_rule(self):
        from torch._inductor.codegen.triton import upcast_acc_dtype

        self.graph.get_current_device_or_throw = lambda: torch.device("npu:0")
        for enabled in (False, True):
            for dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.int8,
                torch.int64,
            ):
                with config.patch({"triton.codegen_upcast_to_fp32": enabled}):
                    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                    expected = str(upcast_acc_dtype(compute_dtype))
                *_, spec = self.make(
                    "sum", reduction=(5,), blocks=(3,), dtype=dtype, upcast=enabled
                )
                self.assertEqual(spec.accumulation_dtypes, (expected,))
        for enabled in (False, True):
            *_, scan = self.make("scan", reduction=(5,), dtype=torch.float16, upcast=enabled)
            self.assertEqual(scan.accumulation_dtypes, ("torch.float32" if enabled else "torch.float16",) * 2)

    def test_minmax_math_uses_nan_propagating_community_helpers(self):
        for kind in ("min", "max"):
            *_, spec = self.make(kind)
            self.assertEqual(spec.finalize_helper, f"triton_helpers.{kind}2")
            self.assertEqual(spec.nan_rule, "propagate_nan")

    def test_program_and_root_tails_both_enter_validity(self):
        _, _, candidate, bindings, spec = self.make(
            space=(10,), reduction=(3,), blocks=(2,)
        )
        # Rebuild the selected execution using the normal factory to update its grid/layout.
        candidate = SplitTiling.build_execution(
            candidate.roots,
            execution_selection(candidate),
            vector_blocks=(
                ("s:0", sympy.Integer(4)),
                ("r:0", sympy.Integer(2)),
            ),
            program_blocks=(("s:0", sympy.Integer(8)),),
        )
        spec = ReductionAnalysis.plan_reduction(
            spec.fact, candidate, bindings, self.sizevars, upcast_low_precision=True
        )
        roots = {r.axis_id: r for r in candidate.roots}
        pid = next(r.program_id for r in candidate.roots if r.grid_dim == 0)
        values = {roots["s:0"].index: 9, roots["r:0"].index: 0, pid: 0}
        self.assertFalse(all(bool(v.subs(values)) for v in spec.validity))
        values[pid] = 1
        self.assertTrue(all(bool(v.subs(values)) for v in spec.validity))
        values[roots["r:0"].index] = 3
        self.assertFalse(all(bool(v.subs(values)) for v in spec.validity))

    def test_wrong_roles_layout_regions_and_callback_order_are_rejected(self):
        _, _, candidate, bindings, spec = self.make()
        wrong = dataclasses.replace(spec.fact, reduction_vars=())
        with self.assertRaisesRegex(CannotPlanReduction, "R roles"):
            ReductionAnalysis.plan_reduction(
                wrong, candidate, bindings, self.sizevars, upcast_low_precision=True
            )
        with self.assertRaises(CannotPlanReduction):
            ReductionAnalysis.for_region(
                candidate,
                input_layout=dataclasses.replace(
                    candidate.value_layout,
                    axes=tuple(reversed(candidate.value_layout.axes)),
                ),
            )
        with self.assertRaisesRegex(CannotPlanReduction, "different regions"):
            ReductionAnalysis.plan_reduction(
                dataclasses.replace(spec.fact, region_id=99),
                candidate,
                bindings,
                self.sizevars,
                upcast_low_precision=True,
            )
        with self.assertRaises(CannotPlanReduction):
            restore_for_consumer(
                torch.zeros(2),
                spec,
                dataclasses.replace(spec.layout.result, region_id=99),
                TensorOps,
            )

    def test_unknown_reduction_operation_is_rejected_during_analysis(self):
        _, _, candidate, bindings, spec = self.make()
        with self.assertRaises(CannotPlanReduction):
            ReductionAnalysis.plan_reduction(
                dataclasses.replace(spec.fact, kind="mystery"),
                candidate,
                bindings,
                self.sizevars,
                upcast_low_precision=True,
            )

    def test_dynamic_count_stays_symbolic_and_is_not_tile_capacity(self):
        n = sympy.Symbol("N", integer=True, positive=True)
        _, _, candidate, _, spec = self.make(
            "welford_reduce", reduction=(n,), blocks=(4,)
        )
        self.assertEqual(spec.logical_count, n)
        self.assertEqual(spec.count_mode, "valid_samples")
        self.assertEqual(spec.layout.input_layout.shape, (2, 4))
        for extent in (7, 13):
            root = next(r for r in candidate.roots if r.role == "reduction")
            valid = next(p for p in spec.validity if p.has(root.index))
            count = sum(
                bool(valid.subs({root.index: offset + lane, n: extent}))
                for offset in range(0, extent, 4)
                for lane in range(4)
            )
            self.assertEqual(count, extent)

    def test_completion_must_follow_the_selected_execution(self):
        _, _, candidate, bindings, spec = self.make()
        order = ("r:0", "s:0", "r:1")
        selection = dataclasses.replace(
            execution_selection(candidate),
            axis_order=order,
            vector_axes=order,
        )
        interleaved = SplitTiling.build_execution(candidate.roots, selection)
        with self.assertRaisesRegex(CannotPlanReduction, "spatial tile loops"):
            ReductionAnalysis.plan_reduction(
                spec.fact,
                interleaved,
                bindings,
                self.sizevars,
                upcast_low_precision=True,
            )

    def test_output_groups_cannot_mix_regions_or_duplicate_output_slots(self):
        _, _, candidate, bindings, spec = self.make("welford_reduce")
        group = ("buf0", 3)
        first, second, third = (
            dataclasses.replace(
                spec.fact, node_name=f"buf{i}", output_group=group, output_index=i
            )
            for i in range(3)
        )

        def plan(items):
            return ReductionAnalysis.plan_group(
                items, candidate, bindings, self.sizevars, upcast_low_precision=True
            )

        for slots in ((0, 1, 2), (0, 2, 1)):
            items = tuple(
                dataclasses.replace(f, output_index=i)
                for f, i in zip((first, second, third), slots)
            )
            self.assertEqual(
                plan(items).members,
                tuple((f.node_name, f.site, f.output_index) for f in items),
            )
        with self.assertRaises(CannotPlanReduction):
            plan((first, second))
        for bad in (
            dataclasses.replace(second, output_group=("other", 3)),
            dataclasses.replace(second, region_id=99),
            dataclasses.replace(second, output_index=0),
        ):
            with self.assertRaises(CannotPlanReduction):
                plan((first, bad, third))

    def test_collect_reduction_facts_skips_access_metadata(self):
        node = self.node("out", (3,), (5,))
        get_dtype = mock.Mock(side_effect=AssertionError("unexpected buffer dtype lookup"))
        facts = ReductionAnalysis.collect_reduction_facts(
            node._body, node.get_name(), 0, self.sizevars, get_dtype
        )
        self.assertEqual([fact.kind for fact in facts], ["sum"])
        self.assertEqual(facts[0].inputs[0].coordinates, tuple(node._body.var_ranges))

    def test_readonly_no_kernel_hint_or_callback_execution(self):
        _, body, candidate, bindings, spec = self.make("scan", whole=True)
        before = snapshot(body)
        env = self.sizevars.shape_env
        guards = tuple(env.guards)

        class Forbidden:
            def __getattribute__(self, name):
                raise AssertionError(name)

        with (
            V.set_kernel_handler(Forbidden()),
            mock.patch.object(
                self.sizevars, "optimization_hint", side_effect=AssertionError("hint")
            ),
        ):
            facts = ReductionAnalysis.collect_reduction_facts(
                body,
                "reduction",
                spec.fact.region_id,
                self.sizevars,
                self.graph.get_dtype,
            )
            planned = ReductionAnalysis.plan_reduction(
                facts[0], candidate, bindings, self.sizevars, upcast_low_precision=True
            )
        self.assertEqual(snapshot(body), before)
        self.assertEqual(tuple(env.guards), guards)
        self.assertEqual(planned.algorithm, "ordered_associative_scan")
        hash(planned)


class TestReductionPlanNPU(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            config.patch(
                {
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                    "unroll_reductions_threshold": 1,
                }
            )
        )

    def test_existing_welford_output_group_produces_one_plan(self):
        original = NPUCombinedScheduling.codegen_node
        observed = []

        def inspect(combined, root):
            nodes = list(root.get_nodes())
            if any(
                getattr(node.node, "_torch_npu_welford_output_group", None) is not None
                for node in nodes
            ):
                backend = combined._triton_scheduling
                _, (n, r) = max(nodes, key=lambda node: int(node.is_reduction())).group
                schedule = backend.generate_node_schedule(nodes, n, r)
                coordinate = NPUAxisAnalyzer(V.graph.sizevars).build_best_plan(schedule)
                from torch_npu._inductor.codegen.codegen_contracts import CoordinatePlan

                self.assertIsInstance(coordinate, CoordinatePlan)
                by_name = {node.get_name(): node for node in nodes}
                bodies = {
                    by_name[m.node_name]: reindex_loop_body(
                        by_name[m.node_name]._body, m, V.graph.sizevars
                    )
                    for m in coordinate.node_maps
                }
                with backend._use_loop_bodies([root], bodies):
                    facts = ReductionAnalysis.collect_schedule_facts(
                        nodes,
                        {m.node_name: m.region_id for m in coordinate.node_maps},
                        V.graph.sizevars,
                        V.graph.get_dtype,
                    )
                    grouped = {}
                    for fact in facts:
                        if fact.output_group is not None:
                            grouped.setdefault(fact.output_group, []).append(fact)
                    for items in grouped.values():
                        group = SplitTiling.build_roots(coordinate, V.graph.sizevars)
                        first = by_name[items[0].node_name]
                        selection = SplitTiling.select_axes(
                            coordinate,
                            tuple(first._body.indexing_exprs.values()),
                            tuple(first._body.var_ranges),
                            V.graph.sizevars,
                            vector_core_count=56,
                            contiguous_reduction=True,
                            persistent_reduction=True,
                        )
                        candidate = SplitTiling.build_execution(
                            group, selection, region_id=items[0].region_id
                        )
                        bindings = tuple(
                            zip(first._body.var_ranges, (r.axis_id for r in group))
                        )
                        spec = ReductionAnalysis.plan_group(
                            items,
                            candidate,
                            bindings,
                            V.graph.sizevars,
                            upcast_low_precision=True,
                        )
                        self.assertEqual(
                            spec.members,
                            tuple(
                                sorted(
                                    (
                                        f.node_name,
                                        f.site,
                                        by_name[f.node_name].node.data.output_index,
                                    )
                                    for f in items
                                )
                            ),
                        )
                        self.assertEqual(
                            spec.output_components, ("mean", "m2", "weight")
                        )
                        observed.append((len(items), spec.algorithm))
            return original(combined, root)

        x = torch.randn(4, 32, device="npu")
        with (
            mock.patch.object(npu_config, "enable_welford", True),
            mock.patch.object(NPUCombinedScheduling, "codegen_node", inspect),
        ):
            actual = torch.compile(
                lambda value: torch.var_mean(value, dim=1, correction=0), fullgraph=True
            )(x)
        torch.testing.assert_close(
            actual, torch.var_mean(x, dim=1, correction=0), atol=1e-5, rtol=1e-4
        )
        self.assertTrue(any(size >= 2 for size, _ in observed))

    def test_selected_weighted_helper_on_real_npu_with_tail_and_zero_weight(self):
        for means, moments, weights, expected in (
            ([1.0, float("nan"), 4.0], [2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [float("nan"), float("nan"), 3.0]),
            ([10000.0, 10000.25, 10000.5], [0.0] * 3, [1.0] * 3, [10000.25, 0.125, 3.0]),
            ([float("nan")] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3),
            ([float("inf"), float("inf"), 0.0], [1.0, 2.0, 0.0], [1.0, 1.0, 0.0], [float("inf"), float("nan"), 2.0]),
        ):
            with self.subTest(means=means, weights=weights):
                mean, m2, weight = [torch.tensor(data, device="npu") for data in (means, moments, weights)]
                result = torch.empty(3, device="npu")
                _triplet_helper[(1,)](mean, m2, weight, result, 3, 8, compile_mode="simt_only")
                torch.testing.assert_close(result, torch.tensor(expected, device="npu"), atol=1e-5, rtol=1e-5, equal_nan=True)

    def test_selected_arg_helper_uses_carried_index_with_ties_and_padding(self):
        modes = (
            ("simd_simt_template", "simt_only") if npu_config.is_ascend950 else ("simd",)
        )
        for values, indices, dtype, argmax, argmin in (
            ([7.0], [37], torch.int32, 37, 37),
            ([9.0, 9.0, 2.0, -1.0, 9.0], [11, 2, 4, 8, 7], torch.int64, 2, 8),
            ([1.0, math.nan, 3.0, math.nan], [100, 23, 42, 7], torch.int32, 7, 7),
        ):
            value_input = torch.tensor(values, device="npu")
            index_input = torch.tensor(indices, device="npu", dtype=dtype)
            result = torch.empty(1, device="npu", dtype=dtype)
            for mode, (maximum, expected) in itertools.product(
                modes, ((True, argmax), (False, argmin))
            ):
                with self.subTest(compile_mode=mode, indices=indices, maximum=maximum):
                    _arg_helper[(1,)](
                        value_input, index_input, result,
                        N=len(values), BLOCK=triton.next_power_of_2(len(values)),
                        INDEX_MAX=torch.iinfo(dtype).max, MAX=maximum, compile_mode=mode,
                    )
                    self.assertEqual(result.item(), expected)


if __name__ == "__main__":
    unittest.main()
