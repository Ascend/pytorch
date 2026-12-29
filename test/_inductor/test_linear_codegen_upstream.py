import contextlib
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    SIMDKernelFeatures,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.virtualized import ops
from torch.testing._internal.common_utils import DeterministicGuard
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling
from torch_npu._inductor.codegen.triton import NPULinearTritonKernel, _select_npu_kernel_type
from torch_npu._inductor.codegen.triton_utils import NPUKernelType
import test_linear_codegen_axis_analysis as fixtures


class TestIndirectSumRouting(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node

    @config.patch(deterministic=False, batch_invariant=False)
    def test_linear_and_community_modes_require_pure_simt_support(self):
        template = NPUKernelType.SIMT_TEMPLATE
        mix = NPUKernelType.SIMD_SIMT_MIX
        pure = NPUKernelType.SIMT_ONLY
        for indirect, masked, linear_mode in (
            (False, False, template),
            (False, True, mix),
            (True, False, mix),
            (True, True, mix),
        ):
            def body(i, r):
                x = i[0]
                address = ops.indirect_indexing(ops.load("ids", x), 16) if indirect else x
                if masked:
                    mask = ops.lt(ops.index_expr(x, torch.int64), ops.constant(7, torch.int64))
                    value = ops.masked(mask, lambda: ops.load("input", address), 0.0)
                else:
                    value = ops.load("input", address)
                return ops.store("out", x, value)

            node = self.node("out", (16,), fn=body)
            features = SIMDKernelFeatures([node], sympy.Integer(16), sympy.S.One)
            plan, _ = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
            for ascend950 in (False, True):
                with (
                    self.subTest(indirect=indirect, masked=masked, ascend950=ascend950),
                    mock.patch.object(npu_config, "is_ascend950", ascend950),
                    DeterministicGuard(False),
                ):
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan),
                        linear_mode if ascend950 else template,
                    )
                    self.assertEqual(_select_npu_kernel_type(features), pure if ascend950 else template)
            with mock.patch.object(npu_config, "is_ascend950", True):
                for flag in ("deterministic", "batch_invariant", "torch"):
                    with (
                        self.subTest(indirect=indirect, masked=masked, flag=flag),
                        # use_deterministic_algorithms also writes config.deterministic.
                        DeterministicGuard(flag == "torch"),
                        config.patch(
                            deterministic=flag == "deterministic", batch_invariant=flag == "batch_invariant"
                        ),
                    ):
                        self.assertEqual(_select_npu_kernel_type(features, coordinate_plan=plan), template)
                        self.assertEqual(_select_npu_kernel_type(features), pure)

    @config.patch(deterministic=False, batch_invariant=False)
    def test_div_mod_mode_uses_planned_coordinates(self):
        # An axis of length 15 can split into (5, 3) to eliminate both projections.
        def access(i, _):
            return FloorDiv(i[0], 3) + 8 * ModularIndexing(i[0], 1, 3)

        for extent, expected in (
            (15, NPUKernelType.SIMT_TEMPLATE),
            (16, NPUKernelType.SIMD_SIMT_MIX),
        ):
            with (
                self.subTest(extent=extent),
                mock.patch.object(npu_config, "is_ascend950", True),
                DeterministicGuard(False),
            ):
                node = self.node("out", (extent,), access=access)
                features = SIMDKernelFeatures([node], sympy.Integer(extent), sympy.S.One)
                plan, _ = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
                self.assertEqual(plan.has_loop_projections, extent == 16)
                self.assertEqual(_select_npu_kernel_type(features, coordinate_plan=plan), expected)
                with config.patch(deterministic=True):
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan),
                        NPUKernelType.SIMT_TEMPLATE,
                    )

    def _indirect_sum(self, rows, width, length):
        def address(i, r):
            y, x = i
            index = ops.indirect_indexing(ops.load("ids", y), 11)
            return width * (length * index + r[0]) + x

        return self.node("out", (rows, width), (length,), access=address)

    @config.patch(deterministic=False, batch_invariant=False)
    def test_indirect_sum_uses_mix(self):
        node = self._indirect_sum(1024, 64, 16)
        features = SIMDKernelFeatures([node], sympy.Integer(1024 * 64), sympy.Integer(16))
        plan, _ = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
        with mock.patch.object(npu_config, "is_ascend950", True), DeterministicGuard(False):
            self.assertEqual(_select_npu_kernel_type(features, coordinate_plan=plan), NPUKernelType.SIMD_SIMT_MIX)

    @config.patch({"triton.persistent_reductions": True, "triton.multi_kernel": 0})
    @mock.patch.object(npu_config, "num_vector_core", 56)
    def _check_persistent_decision(self, schedule, *, expect_loop):
        spatial, reduction = schedule[0].get_ranges()
        features = SIMDKernelFeatures(schedule, sympy.prod(spatial), sympy.prod(reduction))
        backend = NPUTritonScheduling(schedule[0].scheduler)
        plan, roots = backend._coordinate_plan(features)
        nodes = list(features.scheduler_nodes())
        with backend._install_coordinate_plan(features, nodes, plan) as installed:
            installed.get_reduction_hint = lambda: ReductionHint.DEFAULT
            kernel = object.__new__(NPULinearTritonKernel)
            kernel.features = installed
            kernel.coordinate_plan = plan
            kernel._planned_roots = roots
            for ascend950 in (True, False):
                with self.subTest(ascend950=ascend950), mock.patch.object(npu_config, "is_ascend950", ascend950):
                    self.assertEqual(kernel.should_use_persistent_reduction(), not expect_loop)

    def test_indirect_outer_reduction_extents(self):
        env = self.sizevars.shape_env

        def extent(lower, upper):
            symbol = env.create_unbacked_symint().node.expr
            env._constrain_range_for_size(symbol, min=lower, max=upper)
            return symbol

        for rows, width, length, loop in (
            (1024, 64, 16, True),
            (1024, 64, 15, False),
            (1024, 1024, 16, True),
            (1024, 64, extent(8, 32), True),
            (extent(896, 2048), extent(32, 128), 16, True),
            (extent(895, 2048), 64, 16, False),
            (1024, extent(31, 128), 16, False),
        ):
            with self.subTest(rows=rows, width=width, length=length):
                node = self._indirect_sum(rows, width, length)
                self._check_persistent_decision([node], expect_loop=loop)

        self.assertEqual(env.guards, [])
        self.assertFalse(env.deferred_runtime_asserts)

    def test_weighted_indirect_outer_reduction(self):
        rows, width, length = 1024, 32, 16
        for case in ("per_r", "per_x", "strided_store", "argmax"):
            def reduce(i, r):
                y, x = i
                row = length * y + r[0]
                source = width * row + x if case == "per_x" else row
                index = ops.indirect_indexing(ops.load("ids", source), 11)
                value = ops.mul(ops.load("table", width * index + x), ops.load("weight", row))
                dtype, kind = (torch.int64, "argmax") if case == "argmax" else (torch.float16, "sum")
                result = ops.reduction(dtype, torch.float16, kind, value)
                output = rows * x + y if case == "strided_store" else width * y + x
                return ops.store_reduction("out", output, result)

            with self.subTest(case=case):
                node = self.node("out", (rows, width), (length,), fn=reduce)
                self._check_persistent_decision([node], expect_loop=case == "per_r")

    def test_loop_for_indirect_outer_reduction_schedules(self):
        rows, width, length = 1024, 64, 16

        def other_max(i, r):
            y, x = i
            index = ops.indirect_indexing(ops.load("other_ids", y), 11)
            value = ops.load("other", width * (length * index + r[0]) + x)
            result = ops.reduction(torch.float32, torch.float32, "max", value)
            return ops.store_reduction("maximum", width * y + x, result)

        def inner_address(i, r):
            y, x = i
            index = ops.indirect_indexing(ops.load("ids", y), 11)
            return length * (width * index + x) + r[0]

        total = self._indirect_sum(rows, width, length)
        maximum = self.node("maximum", (rows, width), (length,), fn=other_max)
        inner = self.node("inner", (rows, width), (length,), access=inner_address)
        self._check_persistent_decision([total, maximum], expect_loop=True)
        self._check_persistent_decision([total, DisableReduction, EnableReduction, maximum], expect_loop=False)
        self._check_persistent_decision([inner], expect_loop=False)
        self._check_persistent_decision([inner, total], expect_loop=True)

    @config.patch(deterministic=False, batch_invariant=False)
    def test_indexed_dot_product_preserves_four_axis_plan_and_mix(self):
        # Model 5 kernel 104 indexes a key row, then reduces its dot product.
        def dot(i, r):
            x, lane = i[0], r[0]
            group = FloorDiv(x, 4952 * 32)
            row = ModularIndexing(x, 32, 4952)
            column = ModularIndexing(x, 1, 32)
            index = ops.indirect_indexing(ops.load("indices", FloorDiv(x, 32)), 12)
            offset = lane + 64 * ModularIndexing(index, 3, 4)
            key = ops.load("key", offset + 256 * column + 8192 * ModularIndexing(index, 1, 3))
            bias = ops.load("bias", offset)
            query = ops.load("query", lane + 64 * group + 256 * row)
            value = ops.mul(query, ops.add(key, bias))
            return ops.store_reduction("out", x, ops.reduction(torch.float32, torch.float32, "sum", value))

        node = self.node("out", (4 * 4952 * 32,), (64,), fn=dot)
        features = SIMDKernelFeatures([node], sympy.Integer(4 * 4952 * 32), sympy.Integer(64))
        plan, roots = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
        self.assertEqual(plan.kernel_ranges, ((4, 4952, 32), (64,)))
        self.assertEqual(tuple(root.extent for root in roots), (4, 4952, 32, 64))
        with mock.patch.object(npu_config, "is_ascend950", True), DeterministicGuard(False):
            for enabled in (False, True):
                with self.subTest(deterministic=enabled), config.patch(deterministic=enabled):
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan),
                        NPUKernelType.SIMT_TEMPLATE if enabled else NPUKernelType.SIMD_SIMT_MIX,
                    )


class TestCommunityCodegen(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node

    def test_flat_indirect_pointwise_uses_community_before_coordinate_search(self):
        # All three consumers must make the same decision from the original ranges.
        for ascend950, spatial, grid, group_count, direct in (
            (True, (32,), ("x",), 1, True),
            (True, (1, 32, 1), ("x",), 1, True),
            (False, (32,), ("x",), 1, False),
            (True, (4, 8), ("x",), 1, False),
            (True, (32,), ("x", "y"), 1, False),
            (True, (32,), ("x",), 2, False),
        ):
            node = self.node("out", spatial)
            node.read_writes.reads.add(MemoryDep("table", sympy.Symbol("indirect0"), (), ()))
            node.group = (torch.device("npu"), (sympy.Integer(32), sympy.S.One))
            backend = NPUCombinedScheduling(None)
            linear = backend._triton_scheduling
            community = backend._nolinear_triton_scheduling
            community.generate_node_schedule = mock.Mock(return_value=[node])
            community.select_tiling = mock.Mock(return_value=dict.fromkeys(grid, 32))
            backend._catlass_scheduling.is_catlass_template = mock.Mock(return_value=False)
            groups = contextlib.nullcontext([node] * group_count)
            with (
                self.subTest(device950=ascend950, spatial=spatial, grid=grid, groups=group_count),
                mock.patch.object(npu_config, "is_ascend950", ascend950),
                mock.patch.object(backend, "_upstream_kernel_groups", return_value=groups),
                config.patch("triton.coalesce_tiling_analysis", False),
            ):
                chosen, other = (community, linear) if direct else (linear, community)
                for name, arg in (
                    ("codegen_node", node),
                    ("generate_kernel_code_from_nodes", [node]),
                    ("benchmark_fused_nodes", [node]),
                ):
                    with mock.patch.object(chosen, name) as emit, mock.patch.object(other, name) as bypass:
                        getattr(backend, name)(arg)
                        emit.assert_called_once()
                        bypass.assert_not_called()

    @mock.patch.dict("os.environ", TRITON_INTERPRET="1")
    def test_interpreter_skips_ttir_precompilation(self):
        with mock.patch("torch_npu._inductor.codegen.scheduling.PyCodeCache.load") as load:
            NPUTritonScheduling(None).make_ttir_for_check("    inductor_meta={},")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
