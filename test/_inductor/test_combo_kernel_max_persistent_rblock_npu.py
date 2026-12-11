# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Owner(s): ["module: inductor"]
"""NPU-side coverage for ``max_persistent_rblock`` on combo kernels.

Upstream ``test/inductor/test_combo_kernels.py``
``ComboKernelTests.test_combo_max_persistent_rblock_gated_on_per_subkernel``
is decorated ``@requires_gpu_and_triton``, and that guard currently resolves to
``HAS_XPU_AND_TRITON or HAS_CUDA_AND_TRITON or HAS_MTIA_AND_TRITON``
(``torch/testing/_internal/triton_utils.py``). NPU is not one of the three, so
the upstream test does not run here yet -- decoupling these guards is work in
progress (``test/inductor/test_combo_kernels.py``, PR #192734). Until then this
file asserts the same capability in NPU terms.

The case below is the upstream test itself: one parametrized body over the two
settings of ``combo_kernel_per_subkernel_blocks``, the same asymmetric
assertion (``False`` -> ``'max_persistent_rblock': 1024`` present, ``True`` ->
absent), the same workload. Only the harness differs: upstream gets the combo
switches from ``ComboKernelTests.setUp``, so they are patched locally here.

NPU status:

* ``False`` -- matches upstream. The field is computed in
  ``NPUComboKernel.jit_line`` from the persistent reduction members and the
  measured value is 1024 on the workload below. A single combo kernel forms
  (one ``def triton_for_fused_`` kernel, ``npu_combo_per_subkernel: False``).
* ``True``  -- the key must be absent regardless of how the graph lowers.
  ``jit_line`` only writes ``max_persistent_rblock`` when
  ``self.per_subkernel_blocks`` is false, so if a per-subkernel combo forms the
  key is gated off; if the per-subkernel path instead lowers to standalone
  kernels there is no combo meta at all and the key is likewise absent. Both
  outcomes are asserted explicitly rather than assumed: when a per-subkernel
  combo does form, the test checks ``npu_combo_per_subkernel: True`` and that
  the key is absent, so a regression that wrongly emits the bound in the
  per-subkernel path fails. On hardware where the per-subkernel combo does not
  yet form, the standalone-kernel path is accepted.

Measured on Ascend910B2, default NPU backend.

Tracking: Ascend/pytorch#6426 (per-subkernel noinline).
"""

import unittest

import torch
import torch_npu  # noqa: F401
import torch._inductor.config as inductor_config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests

from testutils import TestUtils
from version_mark import runIfVersion

NPU = "npu"


def _fn(a, b):
    """The upstream workload: two bare reductions, 32x256 and 32x1024."""
    return a.sum(-1), b.sum(-1)


def _inputs():
    return [torch.rand(32, 256, device=NPU), torch.rand(32, 1024, device=NPU)]


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestComboMaxPersistentRblockNpu(TestUtils):
    """``max_persistent_rblock`` gated on ``combo_kernel_per_subkernel_blocks``."""

    def _compile(self, per_subkernel):
        inps = _inputs()
        eager = _fn(*inps)
        torch._dynamo.reset()
        with inductor_config.patch(
            {
                "combo_kernels": True,
                "benchmark_combo_kernel": False,
                "combo_kernel_max_distance": -1,
                "combo_kernel_peak_memory_increase_gb": None,
                "combo_kernel_peak_memory_pct_threshold": None,
                "combo_kernel_per_subkernel_blocks": per_subkernel,
                "combo_kernels_autotune": 0,
            }
        ):
            out, code = run_and_get_code(torch.compile(_fn), *inps)
        self.assertEqual(len(out), len(eager))
        for got, want in zip(out, eager):
            # A 1024-long float32 reduction reassociates across cores, so use
            # the tolerance the other reduction cases in the repo use.
            torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
        return " ".join(code)

    @runIfVersion(min="2.13")
    @parametrize("per_subkernel", [True, False])
    def test_combo_max_persistent_rblock_gated_on_per_subkernel(self, per_subkernel):
        """``False`` must emit the combo-max bound; ``True`` must not, whether or
        not the per-subkernel combo forms."""
        joined = self._compile(per_subkernel=per_subkernel)
        if not per_subkernel:
            # Combo-formation guard: exactly one combo kernel, tagged
            # per_subkernel=False, carrying the bound. A regression that
            # degrades this into standalone kernels turns this red. Count
            # combo KERNELS, not 'combo_grid_meta' occurrences -- see the note
            # in the per_subkernel branch below.
            self.assertEqual(joined.count("def triton_for_fused_"), 1,
                             "expected exactly one combo kernel to form")
            self.assertIn("'npu_combo_per_subkernel': False", joined)
            self.assertIn("'max_persistent_rblock': 1024", joined)
        else:
            # The bound must never appear in the per-subkernel path. When a
            # per-subkernel combo forms, confirm it is tagged and gated off; on
            # hardware where the combo does not form, the graph lowers to
            # standalone kernels and the key is simply absent.
            # Count combo KERNELS, not 'combo_grid_meta' occurrences: on
            # Ascend950DT a single combo kernel's inductor_meta carries the
            # 'combo_grid_meta' string three times (top level + once inside
            # each sub-kernel's combo_subkernel_meta), so counting that string
            # yields 3 and the == 1 guard misfires. A formed per-subkernel
            # combo lowers to exactly one 'def triton_for_fused_' kernel.
            n_combo = joined.count("def triton_for_fused_")
            if n_combo:
                self.assertEqual(n_combo, 1)
                self.assertIn("'npu_combo_per_subkernel': True", joined)
            self.assertNotIn("'max_persistent_rblock'", joined)


instantiate_parametrized_tests(TestComboMaxPersistentRblockNpu)

if __name__ == "__main__":
    run_tests()
