# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen.common import get_scheduling_for_device
from torch._inductor.ir import Reduction
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import TestCase, run_tests
from torch._inductor.virtualized import V

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "default")

import torch_npu  # noqa: E402,F401
from torch_npu._inductor import ir  # noqa: E402
from torch_npu._inductor.codegen.npu_combined_scheduling import (  # noqa: E402
    NPUCombinedScheduling,
)
from torch_npu.utils._dynamo import has_triton  # noqa: E402


class TestReductionSplitPolicy(TestCase):
    def setUp(self):
        super().setUp()
        self.graph = SimpleNamespace(
            sizevars=SizeVarAllocator(),
            has_feature=lambda *_: False,
        )
        self.enterContext(V.set_graph_handler(self.graph))
        self.enterContext(config.patch({
            "split_reductions": True,
            "triton.mix_order_reduction": False,
        }))
        self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="default"))
        self.enterContext(mock.patch.object(ir, "_orig_num_splits", None))
        self.upstream = self.enterContext(mock.patch.object(Reduction, "num_splits"))
        ir.patch_num_splits()

    def choose_split(self, *, reduction_type="sum", ranges=(1,), reduction_ranges=(524_288,)):
        return Reduction.num_splits(
            device=torch.device("npu"),
            dst_dtype=torch.float32,
            src_dtype=torch.float32,
            inner_fn=None,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            reduction_numel=sympy.prod(reduction_ranges),
        )

    def test_uses_upstream_split_and_hint(self):
        for split in (1, 64):
            with self.subTest(split=split):
                expected = (ReductionHint.INNER, split)
                self.upstream.return_value = expected
                self.assertEqual(self.choose_split(), expected)
        self.assertEqual(self.upstream.call_count, 2)

    def test_static_split_boundaries(self):
        for hint, ranges, minimum in (
            (ReductionHint.INNER, (), 262_144),
            (ReductionHint.INNER, (1,), 262_144),
            (ReductionHint.INNER, (1, 1), 262_144),
            (ReductionHint.INNER, (2,), 262_144),
            (ReductionHint.INNER, (8,), 262_144),
            (ReductionHint.INNER, (1, 2), 262_144),
            (ReductionHint.INNER, (2, 2, 2), 262_144),
            (ReductionHint.OUTER, (2,), 8_192),
            (ReductionHint.OUTER, (128,), 8_192),
            (ReductionHint.OUTER, (1, 64), 8_192),
            (ReductionHint.OUTER, (8, 16), 8_192),
        ):
            self.upstream.return_value = (hint, 16)
            below = (ReductionHint.INNER, minimum - 1) if all(size == 1 for size in ranges) else (hint, 1)
            for size, expected in (
                (minimum - 1, below),
                (minimum, (hint, 16)),
                (minimum + 1, (hint, 16)),
            ):
                with self.subTest(hint=hint, ranges=ranges, size=size):
                    self.assertEqual(self.choose_split(ranges=ranges, reduction_ranges=(size,)), expected)

    def test_single_output_outside_range_uses_existing_split_factor(self):
        for hint, ranges, reduction_ranges, expected in (
            (ReductionHint.INNER, (), (32_768,), 32_768),
            (ReductionHint.INNER, (), (128, 512), 128),
            (ReductionHint.OUTER, (1,), (65_536,), 65_536),
        ):
            with self.subTest(hint=hint, ranges=ranges, reduction_ranges=reduction_ranges):
                self.upstream.return_value = (hint, 16)
                self.assertEqual(
                    self.choose_split(ranges=ranges, reduction_ranges=reduction_ranges),
                    (hint, expected),
                )

    def test_multiple_outputs_outside_range_keep_upstream_hint(self):
        for hint, ranges, reduction_ranges in (
            (ReductionHint.INNER, (9,), (1_048_576,)),
            (ReductionHint.INNER, (15,), (1_048_576,)),
            (ReductionHint.OUTER, (129,), (8_192,)),
            (ReductionHint.DEFAULT, (2,), (262_144,)),
            (ReductionHint.INNER, (2,), (512, 512)),
            (ReductionHint.INNER, (8,), (1, 262_144)),
            (ReductionHint.OUTER, (2,), (64, 128)),
            (ReductionHint.OUTER, (16,), (2, 65_536)),
        ):
            with self.subTest(hint=hint, ranges=ranges, reduction_ranges=reduction_ranges):
                self.upstream.return_value = (hint, 8)
                self.assertEqual(
                    self.choose_split(ranges=ranges, reduction_ranges=reduction_ranges),
                    (hint, 1),
                )

    def test_rejects_unsupported_split_results(self):
        for split in (-1, 0, 524_288):
            with self.subTest(split=split):
                self.upstream.return_value = (ReductionHint.INNER, split)
                self.assertEqual(self.choose_split(), (ReductionHint.INNER, 524_288))
                self.assertEqual(self.choose_split(ranges=(2,)), (ReductionHint.INNER, 1))

    def test_ordinary_reductions_allow_multiple_outputs(self):
        expected = (ReductionHint.OUTER, 64)
        self.upstream.return_value = expected
        for reduction_type in ("sum", "prod", "max", "min", "any", "xor_sum"):
            with self.subTest(reduction_type=reduction_type):
                self.assertEqual(
                    self.choose_split(reduction_type=reduction_type, ranges=(2,)),
                    expected,
                )
        self.assertEqual(self.upstream.call_count, 6)

    def test_dot_defers_to_upstream(self):
        self.upstream.return_value = (ReductionHint.DEFAULT, 1)
        self.assertEqual(
            self.choose_split(reduction_type="dot", ranges=(2,)),
            (ReductionHint.DEFAULT, 1),
        )
        self.upstream.assert_called_once()

    def test_special_reductions_keep_existing_policy(self):
        for reduction_type in ("argmax", "welford_reduce", "scan", "online_softmax_reduce"):
            with self.subTest(reduction_type=reduction_type):
                self.assertEqual(
                    self.choose_split(reduction_type=reduction_type, ranges=(2,)),
                    (ReductionHint.DEFAULT, 1),
                )
        self.upstream.assert_not_called()

    def test_reduction_type_must_be_in_upstream_combine_table(self):
        with mock.patch.object(ir, "REDUCTION_COMBINE_FN", {}):
            self.assertEqual(self.choose_split(ranges=(2,)), (ReductionHint.DEFAULT, 1))
        self.upstream.assert_not_called()

    def test_experimental_online_softmax_uses_original_policy(self):
        expected = (ReductionHint.INNER, 8)
        self.upstream.return_value = expected
        with mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"):
            ir.patch_num_splits()
            self.assertEqual(
                self.choose_split(reduction_type="online_softmax_reduce", ranges=(13,)),
                expected,
            )
        self.upstream.assert_called_once()

    def test_repeated_patching_preserves_original_policy(self):
        with mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"):
            ir.patch_num_splits()
            self.assertEqual(self.choose_split(), (ReductionHint.INNER, 524_288))
            self.assertEqual(self.choose_split(ranges=(2,)), (ReductionHint.DEFAULT, 1))
        self.upstream.assert_not_called()
        ir.patch_num_splits()
        self.assertIs(ir._orig_num_splits, self.upstream)
        self.upstream.return_value = (ReductionHint.INNER, 64)
        self.assertEqual(self.choose_split(), (ReductionHint.INNER, 64))
        self.upstream.assert_called_once()

    def test_indexed_reduction_keeps_existing_policy(self):
        self.assertEqual(
            self.choose_split(reduction_type="argmax"),
            (ReductionHint.INNER, 1),
        )
        self.upstream.assert_not_called()

    def test_symbolic_split_boundaries_use_hints(self):
        x, r = sympy.symbols("x r", integer=True, positive=True)
        for direction, x_hint, r_hint, admitted in (
            (ReductionHint.INNER, 8, 262_144, True),
            (ReductionHint.INNER, 9, 262_144, False),
            (ReductionHint.OUTER, 128, 8_192, True),
            (ReductionHint.OUTER, 128, 8_191, False),
        ):
            with self.subTest(direction=direction, x_hint=x_hint, r_hint=r_hint):
                self.upstream.return_value = (direction, 16)
                hints = {x: x_hint, r: r_hint}
                with mock.patch.object(self.graph.sizevars, "optimization_hint", side_effect=hints.__getitem__):
                    result = self.choose_split(ranges=(x,), reduction_ranges=(r,))
                self.assertEqual(result, (direction, 16 if admitted else 1))
                self.assertEqual(self.upstream.call_args.args[4:6], ((x,), (r,)))

    def test_symbolic_single_output_respects_upstream_fallback(self):
        r = sympy.Symbol("r", integer=True, positive=True)
        hint = self.graph.sizevars.optimization_hint
        with mock.patch.object(
            self.graph.sizevars,
            "optimization_hint",
            side_effect=lambda size: 524_288 if size == r else hint(size),
        ):
            self.upstream.return_value = (ReductionHint.INNER, 64)
            self.assertEqual(self.choose_split(reduction_ranges=(r,)), (ReductionHint.INNER, 64))
            self.upstream.return_value = (ReductionHint.DEFAULT, 1)
            self.assertEqual(self.choose_split(reduction_ranges=(r,)), (ReductionHint.DEFAULT, 1))

    def test_global_split_option(self):
        self.upstream.return_value = (ReductionHint.DEFAULT, 16)
        with config.patch(split_reductions=False):
            self.assertEqual(self.choose_split(), (ReductionHint.DEFAULT, 1))
        self.upstream.assert_called_once()

    def test_keepdim_outside_range_keeps_direction_with_either_split_setting(self):
        self.upstream.return_value = (ReductionHint.OUTER, 16)
        for enabled in (True, False):
            with self.subTest(enabled=enabled), config.patch(split_reductions=enabled):
                self.assertEqual(
                    self.choose_split(ranges=(1, 2048), reduction_ranges=(2048,)),
                    (ReductionHint.OUTER, 1),
                )
        self.assertEqual(self.upstream.call_count, 2)

    def test_single_element_feature_only_blocks_split_count(self):
        self.upstream.return_value = (ReductionHint.OUTER, 64)
        with mock.patch.object(self.graph, "has_feature", return_value=True):
            self.assertEqual(self.choose_split(ranges=(2,)), (ReductionHint.OUTER, 1))
        self.upstream.assert_called_once()

    def test_mix_order_allows_upstream_split(self):
        shape = {"ranges": (128,), "reduction_ranges": (32_768,)}
        with config.patch("triton.mix_order_reduction", True):
            expected = (ReductionHint.OUTER, 32)
            self.upstream.return_value = expected
            with config.patch(split_reductions=False):
                self.assertEqual(self.choose_split(**shape), (ReductionHint.OUTER, 1))
            self.assertEqual(self.choose_split(**shape), expected)
            self.assertEqual(self.upstream.call_count, 2)


@unittest.skipUnless(torch.npu.is_available() and has_triton(), "requires NPU Triton")
class TestCompiledReductionSplit(TestCase):
    @config.patch({
        "split_reductions": True,
        "triton.mix_order_reduction": False,
        "triton.cooperative_reductions": False,
        "force_disable_caches": True,
    })
    def test_value_reductions_use_upstream_policy(self):
        if get_scheduling_for_device("npu") is not NPUCombinedScheduling:
            self.skipTest("requires the default NPU Triton backend")

        generator = torch.Generator().manual_seed(0)
        values = torch.randn((2, 262_144), generator=generator)
        for op, value in ((torch.sum, values[:1]), (torch.amax, values), (torch.amin, values)):
            with self.subTest(reduction=op.__name__, output_elements=value.size(0)):
                self.check_compiled_split(
                    lambda x, op=op: op(x, dim=-1), value, op(value, dim=-1),
                )

        small = values[0, :32_768]
        self.check_compiled_split(torch.sum, small, small.sum(), expected_policy=(ReductionHint.INNER, 32_768))

        outside = values[:, :131_072].contiguous()
        self.check_compiled_split(
            lambda x: x.sum(dim=-1), outside, outside.sum(dim=-1),
            expected_policy=(ReductionHint.INNER, 1),
        )

        multi = torch.zeros((2, 65_536, 16), dtype=torch.float16)
        multi[:, -1, :] = 1
        self.check_compiled_split(
            lambda x: x.sum(dim=(0, 1)), multi, multi.sum(dim=(0, 1)),
            expected_policy=(ReductionHint.OUTER, 1),
        )

        flags = torch.zeros(262_144, dtype=torch.bool)
        flags[-1] = True
        with self.subTest(reduction="any", output_elements=1):
            self.check_compiled_split(lambda x: torch.any(x), flags, torch.any(flags))

    def check_compiled_split(self, fn, value, expected, *, expected_policy=None):
        policies = []
        choose_split = Reduction.num_splits

        def record_split(*args, **kwargs):
            hint, split = choose_split(*args, **kwargs)
            policies.append((hint, split))
            return hint, split

        with mock.patch.object(Reduction, "num_splits", side_effect=record_split):
            actual = torch.compile(fn, fullgraph=True, dynamic=False)(value.npu()).cpu()

        self.assertEqual(actual, expected, atol=2e-3, rtol=1e-4)
        if expected_policy is None:
            self.assertTrue(policies and 1 < policies[0][1] < value.size(-1), policies)
        else:
            self.assertEqual(policies, [expected_policy])


if __name__ == "__main__":
    run_tests()
