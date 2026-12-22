import contextlib
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import ops
from torch.testing._internal.common_utils import DeterministicGuard
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.access_facts import has_simple_indirect_sum
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling
from torch_npu._inductor.codegen.triton import _select_npu_kernel_type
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
            plan, _, _ = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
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
                plan, _, _ = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
                self.assertEqual(plan.has_loop_projections, extent == 16)
                self.assertEqual(_select_npu_kernel_type(features, coordinate_plan=plan), expected)
                with config.patch(deterministic=True):
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan),
                        NPUKernelType.SIMT_TEMPLATE,
                    )

    def test_sum_requires_an_indirect_load_in_its_input(self):
        for kind, value_kind in (
            ("sum", "load"), ("sum", "mul"), ("sum", "add"),
            ("sum", "weighted"), ("sum", "masked"), ("sum", "cast"),
            ("max", "load"), ("sum", "unrelated"), ("sum", "index_value"),
            ("sum", "indirect_store"),
        ):
            with self.subTest(kind=kind, value=value_kind):
                def fn(i, r):
                    index = ops.indirect_indexing(ops.load("indices", 4 * i[0] + r[0]), 7)
                    if value_kind == "index_value":
                        value = ops.index_expr(index, torch.float32)
                    elif value_kind == "indirect_store":
                        value = ops.load("input", 4 * i[0] + r[0])
                        ops.store("side", 7 * i[0] + index, value)
                    elif value_kind == "masked":
                        value = ops.masked(
                            ops.gt(ops.index_expr(r[0], torch.int64), ops.constant(0, torch.int64)),
                            lambda: ops.load("input", 7 * i[0] + index), 0.0,
                        )
                    else:
                        value = ops.load("input", 7 * i[0] + index)
                        if value_kind == "unrelated":
                            ops.store("side", 4 * i[0] + r[0], value)
                            value = ops.load("other", 4 * i[0] + r[0])
                        elif value_kind == "mul":
                            value = ops.mul(value, ops.constant(2, torch.float32))
                        elif value_kind == "add":
                            value = ops.add(ops.constant(1, torch.float32), value)
                        elif value_kind == "cast":
                            value = ops.to_dtype(value, torch.float64)
                        elif value_kind == "weighted":
                            value = ops.add(ops.mul(value, ops.constant(2, torch.float32)), ops.constant(1, torch.float32))
                    result = ops.reduction(torch.float32, torch.float32, kind, value)
                    return ops.store_reduction("out", i[0], result)

                body = self.node("out", (3,), (4,), fn=fn)._body
                self.assertEqual(
                    has_simple_indirect_sum(body),
                    kind == "sum" and value_kind in ("load", "mul", "add"),
                )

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
        plan, roots, simt_only = NPUTritonScheduling(node.scheduler)._coordinate_plan(features)
        self.assertEqual(plan.kernel_ranges, ((4, 4952, 32), (64,)))
        self.assertEqual(tuple(root.extent for root in roots), (4, 4952, 32, 64))
        self.assertFalse(simt_only)
        with mock.patch.object(npu_config, "is_ascend950", True), DeterministicGuard(False):
            for enabled in (False, True):
                with self.subTest(deterministic=enabled), config.patch(deterministic=enabled):
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan),
                        NPUKernelType.SIMT_TEMPLATE if enabled else NPUKernelType.SIMD_SIMT_MIX,
                    )
                    self.assertEqual(
                        _select_npu_kernel_type(features, coordinate_plan=plan, simt_only_indirect_sum=True),
                        NPUKernelType.SIMT_ONLY,
                    )

    def test_sum_across_fused_pointwise_producers_keeps_mix(self):
        def gather(i, _):
            index = ops.indirect_indexing(ops.load("indices", i[0]), 12)
            return ops.store("gathered", i[0], ops.load("input", index))

        def pointwise(i, _):
            value = ops.mul(ops.load("gathered", i[0]), ops.constant(2, torch.float32))
            return ops.store("weighted", i[0], value)

        def reduction(i, r):
            value = ops.load(input_buffer, 4 * i[0] + r[0])
            return ops.store_reduction("out", i[0], ops.reduction(torch.float32, torch.float32, "sum", value))

        producers = [
            self.node("gathered", (12,), fn=gather)._body,
            self.node("weighted", (12,), fn=pointwise)._body,
        ]
        for input_buffer in ("weighted", "independent"):
            with self.subTest(input_buffer=input_buffer):
                consumer = self.node("out", (3,), (4,), fn=reduction)._body
                self.assertFalse(any(map(has_simple_indirect_sum, [*producers, consumer])))

    def test_sum_does_not_follow_atomic_or_completed_reduction_stores(self):
        def producer(i, r):
            index = ops.indirect_indexing(ops.load("indices", 4 * i[0] + r[0]), 7)
            value = ops.load("input", 7 * i[0] + index)
            if atomic:
                return ops.store("intermediate", i[0], value, mode="atomic_add")
            value = ops.reduction(torch.float32, torch.float32, "max", value)
            return ops.store_reduction("intermediate", i[0], value)

        def consumer(i, r):
            value = ops.load("intermediate", r[0])
            result = ops.reduction(torch.float32, torch.float32, "sum", value)
            return ops.store_reduction("out", 0, result)

        for atomic in (False, True):
            with self.subTest(atomic=atomic):
                bodies = [
                    self.node("intermediate", (3,), (4,), fn=producer)._body,
                    self.node("out", (), (3,), fn=consumer)._body,
                ]
                self.assertFalse(any(map(has_simple_indirect_sum, bodies)))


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

    def test_ttir_check_runs_by_default_before_publication(self):
        backend = NPUTritonScheduling(None)
        kernel = mock.Mock()
        kernel.codegen_kernel.return_value = "source"
        with (
            mock.patch.object(backend, "_create_schedule_kernel", return_value=kernel),
            mock.patch.object(backend, "_codegen_linear_body"),
            mock.patch.object(backend, "make_ttir_for_check") as verify,
        ):
            self.assertEqual(backend._codegen_schedule_source(None, None, ()), (kernel, "source"))
            verify.assert_called_once_with("source")

            verify.reset_mock()
            backend._codegen_schedule_source(None, None, (), check_ttir=False)
            with mock.patch.object(npu_config, "enable_ttir_check", False):
                backend._codegen_schedule_source(None, None, ())
            verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
