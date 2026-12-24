# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import contextlib
import os
import unittest
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "default")
os.environ["TORCHINDUCTOR_ENABLE_WELFORD"] = "1"

import torch
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import torch_npu  # noqa: F401
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.triton import NPULinearTritonKernel


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
@unittest.skipUnless(
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "default",
    "requires the default NPU Inductor backend",
)
class TestPersistentWelfordAccuracy(TestCase):
    def setUp(self):
        super().setUp()
        # unittest.TestCase.enterContext is Python 3.11+ only, while the UT
        # container for this branch is Python 3.10; use ExitStack instead.
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(npu_config, "enable_welford", True))
        # The accuracy cases target the two-pass algorithm. The legacy
        # raw-moment form is checked separately.
        stack.enter_context(
            mock.patch.object(npu_config, "enable_welford_two_pass", True)
        )
        stack.enter_context(config.patch({
            "combo_kernels": False,
            "force_disable_caches": True,
            "split_reductions": False,
        }))
        # Exercise the same persistent algorithm on A2 and A5, including
        # lengths above A2's normal threshold. These small inputs fit in UB.
        stack.enter_context(mock.patch.object(
            NPULinearTritonKernel, "should_use_persistent_reduction", return_value=True,
        ))

    @parametrize("rnumel", (256, 1023, 4095))
    @parametrize("scalar", (False, True))
    @parametrize("correction", (0, 1))
    def test_large_mean_var_mean(self, rnumel, scalar, correction):
        def fn(value):
            return torch.var_mean(value, dim=-1, correction=correction)

        # Distinct rows also catch state accidentally carried between tiles.
        offsets = torch.arange(3, dtype=torch.float32).reshape(3, 1) * 16
        value = 10000 + offsets + (torch.arange(rnumel) % 5 - 2).float()
        if scalar:
            value = value[0]
        expected = fn(value.double())
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), value.npu(),
        )
        # Full-tensor reductions can select a different template. Check the
        # dedicated persistent path for rows and numerical results for both.
        if not scalar:
            self.assertIn("_acc_m2", "\n".join(code))
        # The scalar template reduces the whole extent in the looped Welford
        # form, so its mean is an FP32 sum of large values and the variance
        # inherits the centering error: measured ~6e-5 on both A2 and A5, and
        # which reduction config autotune picks changes it run to run. The
        # persistent row path keeps the mean to one ULP (~2e-7 variance error),
        # so it needs a much tighter bound than the scalar path.
        var_atol = 1e-3 if scalar else 1e-5
        var_rtol = 1e-3 if scalar else 1e-5
        self.assertEqual(
            actual[0].cpu().double(), expected[0], atol=var_atol, rtol=var_rtol
        )
        self.assertEqual(actual[1].cpu().double(), expected[1], atol=2e-3, rtol=0)

    def test_legacy_raw_moment_codegen(self):
        def fn(value):
            return torch.var_mean(value, dim=-1, correction=0)

        # Keep the mean near zero so the legacy closed form is accurate and
        # only the codegen switch is under test.
        value = torch.randn(3, 512)
        expected = fn(value.double())
        with mock.patch.object(npu_config, "enable_welford_two_pass", False):
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), value.npu(),
            )
        self.assertIn("_acc_sum_sq", "\n".join(code))
        self.assertNotIn("_acc_m2", "\n".join(code))
        self.assertEqual(actual[0].cpu().double(), expected[0], atol=2e-6, rtol=2e-5)
        self.assertEqual(actual[1].cpu().double(), expected[1], atol=2e-3, rtol=0)

    @parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
    @unittest.skipUnless(npu_config.is_ascend950, "requires the A5 LayerNorm decomposition")
    def test_constant_tail_layer_norm(self, dtype):
        def fn(value):
            return torch.nn.functional.layer_norm(value, (4095,), eps=1e-6)

        value = torch.full((3, 4095), 10000, device="npu", dtype=dtype)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=False), value,
        )
        self.assertIn("_acc_m2", "\n".join(code))
        # Device division may round the mean by one FP32 ULP. A constant
        # row then has nonzero centered variance, but its normalized value
        # must remain finite and bounded by one with the two-pass formula.
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertLessEqual(actual.abs().float().max().item(), 1.0)


instantiate_parametrized_tests(TestPersistentWelfordAccuracy)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
@unittest.skipUnless(
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "default",
    "requires the default NPU Inductor backend",
)
class TestLoopedWelfordAccuracy(TestCase):
    @parametrize("multi_kernel", (0, 1))
    @parametrize("enable_v4", (False, True))
    @parametrize("shape,dtype,above_threshold", [
        ((4096,), torch.float16, False),
        ((4097,), torch.float16, True),
        ((64, 80), torch.bfloat16, True),
        ((8192,), torch.float16, True),
    ])
    @unittest.skipUnless(npu_config.is_ascend950, "requires the A5 LayerNorm decomposition")
    def test_layer_norm_fallback_boundary(self, shape, dtype, enable_v4, above_threshold, multi_kernel):
        def fn(x):
            return torch.ops.aten.native_layer_norm.default(x, shape, None, None, 1e-6)

        x = torch.randn((8, *shape), device="npu", dtype=dtype)
        with (
            mock.patch.object(npu_config, "enable_welford", True),
            mock.patch.object(npu_config, "enable_layernorm_v4", enable_v4),
            config.patch({"force_disable_caches": True, "triton.multi_kernel": multi_kernel}),
        ):
            actual, code = run_and_get_code(torch.compile(fn, fullgraph=True, dynamic=False), x)

        self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-2)
        # A lowering-only change is ineffective if AOT already decomposed the op.
        uses_native = "= torch.ops.aten.native_layer_norm.default(" in "\n".join(code)
        self.assertEqual(uses_native, enable_v4 and above_threshold)

    @parametrize("rnumel", (4097, 6143, 8191))
    @parametrize("scalar", (False, True))
    def test_large_mean_state_merge(self, rnumel, scalar):
        def fn(value):
            return torch.var_mean(value, dim=-1, correction=0)

        # Alternating values keep lane-local states exact for even R tiles,
        # isolating cancellation in the final merge. Odd N also tests a tail.
        value = 9999 + 2 * (torch.arange(rnumel) % 2).float()
        if not scalar:
            value = value.repeat(3, 1)
        expected = fn(value.double())
        with (
            mock.patch.object(npu_config, "enable_welford", True),
            mock.patch.object(npu_config, "enable_welford_two_pass", True),
            config.patch({
                "combo_kernels": False,
                "force_disable_caches": True,
                "split_reductions": False,
                "triton.persistent_reductions": False,
            }),
        ):
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), value.npu(),
            )
        self.assertIn("triton_helpers.welford(", "\n".join(code))
        self.assertEqual(actual[0].cpu().double(), expected[0], atol=2e-6, rtol=2e-5)
        self.assertEqual(actual[1].cpu().double(), expected[1], atol=2e-3, rtol=0)

    def test_legacy_raw_moment_merge(self):
        def fn(value):
            return torch.var_mean(value, dim=-1, correction=0)

        # Near-zero mean keeps the legacy merge accurate; the assertion is on
        # which merge helper the codegen picked.
        value = torch.randn(3, 4097)
        expected = fn(value.double())
        with (
            mock.patch.object(npu_config, "enable_welford", True),
            mock.patch.object(npu_config, "enable_welford_two_pass", False),
            config.patch({
                "combo_kernels": False,
                "force_disable_caches": True,
                "split_reductions": False,
                "triton.persistent_reductions": False,
            }),
        ):
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), value.npu(),
            )
        self.assertIn("triton_helpers.welford_raw(", "\n".join(code))
        self.assertEqual(actual[0].cpu().double(), expected[0], atol=2e-6, rtol=2e-5)
        self.assertEqual(actual[1].cpu().double(), expected[1], atol=2e-3, rtol=0)


instantiate_parametrized_tests(TestLoopedWelfordAccuracy)


if __name__ == "__main__":
    run_tests()
