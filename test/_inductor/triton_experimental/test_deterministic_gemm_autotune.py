# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Deterministic mode must not autotune GEMM choices on NPU.

``torch.use_deterministic_algorithms(True)`` (and ``TORCHINDUCTOR_DETERMINISTIC=1``)
sets ``torch._inductor.config.deterministic``. Upstream's
``AlgorithmSelectorCache.__call__`` then returns a fixed choice before
precompiling or benchmarking anything, so
``counters["inductor"]["select_algorithm_autotune"]`` stays 0.

``torch_npu`` replaces ``__call__`` wholesale (``patch_algorithm_selector``),
which used to drop that branch. The tests below pin the restored contract. They
are backend agnostic on purpose: the ``default`` / ``ascendc`` / ``dvm``
backends build their mm choices directly in ``kernel/mm.py``, while
``triton_experimental`` builds them through the template heuristics; both hand
the list to the same selector, so one selector-level fix covers all of them.
"""
from unittest import mock

import torch
import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401  (applies patch_algorithm_selector)
from torch._dynamo.utils import counters
from torch._inductor import config as inductor_config
from torch._inductor.select_algorithm import (
    AlgorithmSelectorCache,
    ExternKernelCaller,
)
from torch.testing._internal.common_utils import TestCase, run_tests


class _FakeChoice:
    """Minimal ChoiceCaller stand-in; the deterministic path must not use it."""

    def __init__(self, name):
        self.name = name
        self.precompile_calls = 0

    def precompile(self):
        self.precompile_calls += 1
        raise AssertionError(f"{self.name} must not be precompiled")

    def output_node(self):
        return self.name


class _FakeExternChoice(_FakeChoice, ExternKernelCaller):
    """Extern-kernel stub: isinstance() must route the pick to this choice."""

    def __init__(self, name):
        _FakeChoice.__init__(self, name)


class TestDeterministicGemmAutotune(TestCase):
    def test_selector_returns_before_autotune(self):
        self.assertTrue(
            AlgorithmSelectorCache.__call__.__module__.startswith("torch_npu"),
            "NPU algorithm selector is not active",
        )
        choices = [_FakeChoice("first"), _FakeChoice("second")]
        layout = mock.Mock()
        layout.device.type = "npu"
        with (
            mock.patch(
                "torch_npu._inductor.select_algorithm.get_mm_log_filename",
                return_value=None,
            ),
            inductor_config.patch(deterministic=True),
        ):
            node, choice = AlgorithmSelectorCache()("mm", choices, [], layout)

        self.assertEqual(node, "first")
        self.assertIs(choice, choices[0])
        # No choice may be precompiled, let alone benchmarked.
        self.assertEqual([c.precompile_calls for c in choices], [0, 0])

    def test_selector_prefers_extern_in_deterministic_mode(self):
        """The real GEMM path offers ExternKernelCaller; it wins over choices[0]."""
        self.assertTrue(
            AlgorithmSelectorCache.__call__.__module__.startswith("torch_npu"),
            "NPU algorithm selector is not active",
        )
        choices = [_FakeChoice("triton"), _FakeExternChoice("extern")]
        layout = mock.Mock()
        layout.device.type = "npu"
        with (
            mock.patch(
                "torch_npu._inductor.select_algorithm.get_mm_log_filename",
                return_value=None,
            ),
            inductor_config.patch(deterministic=True),
        ):
            node, choice = AlgorithmSelectorCache()("mm", choices, [], layout)

        self.assertEqual(node, "extern")
        self.assertIs(choice, choices[1])
        self.assertEqual([c.precompile_calls for c in choices], [0, 0])

    def test_compile_does_not_autotune_in_deterministic_mode(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        torch._dynamo.reset()
        counters["inductor"]["select_algorithm_autotune"] = 0
        counters["inductor"]["select_algorithm_precompile"] = 0
        torch.manual_seed(0)
        patch_kwargs = {"max_autotune": True, "deterministic": True}
        # The SM threshold knob only exists on newer torch (not 2.13). Where it
        # exists, lower it so this small NPU (20 AI cores) still reaches the
        # template candidates the selector is supposed to skip.
        if hasattr(inductor_config, "max_autotune_gemm_min_sms"):
            patch_kwargs["max_autotune_gemm_min_sms"] = 16
        with inductor_config.patch(**patch_kwargs):

            @torch.compile
            def foo(a, b):
                return a @ b

            a = torch.randn(512, 512, device="npu")
            b = torch.randn(512, 512, device="npu")
            out = foo(a, b)
        torch.npu.synchronize()

        self.assertEqual(
            counters["inductor"]["select_algorithm_autotune"],
            0,
            "deterministic mode must not benchmark GEMM candidates",
        )
        self.assertEqual(
            counters["inductor"]["select_algorithm_precompile"],
            0,
            "deterministic mode must not precompile GEMM candidates",
        )
        self.assertEqual(out.shape, (512, 512))
        self.assertEqual(out, a @ b)


if __name__ == "__main__":
    run_tests()
