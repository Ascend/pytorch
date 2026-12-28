#!/usr/bin/env python
#  Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""The four rng higher-order operators leave the TE fallback name list.

``torch/_inductor/lowering.py`` already calls ``make_fallback`` on all four
(``run_and_save_rng_state`` / ``run_with_rng_state`` /
``graphsafe_run_with_rng_state`` / ``run_dtensor_rng_op``) when Inductor is
imported, so their ``LOWERING_FALLBACK_NAMES`` entries only re-register the
same handler and add the HOP to ``FALLBACK_LIST``.

Deleting the entries must leave the lowering table untouched: the upstream
fallback handler stays, and the policy sweep now skips the HOP instead of
re-registering it.  Restoring any of the names turns the assertions below red.
"""

import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

from torch.testing._internal.common_utils import TestCase, run_tests  # noqa: E402
import torch_npu  # noqa: E402,F401
import torch_npu._inductor  # noqa: E402,F401
from torch_npu._inductor.triton_experimental.lowering import (  # noqa: E402
    FALLBACK_LIST,
)
from torch_npu._inductor.triton_experimental.lowering_fallback_list import (  # noqa: E402
    LOWERING_FALLBACK_NAMES,
    is_lowering_fallback,
)

from torch._inductor.lowering import lowerings  # noqa: E402


class TestHopRngFallbackRemoved(TestCase):
    """The rng HOP entries duplicate upstream's make_fallback calls.

    Removing them must leave the lowering table unchanged.
    """

    REMOVED = (
        "higher_order.run_and_save_rng_state",
        "higher_order.run_with_rng_state",
        "higher_order.graphsafe_run_with_rng_state",
        "higher_order.run_dtensor_rng_op",
    )

    # Both entries still route to the NPU fallback sweep: auto_functionalized
    # because upstream has no lowering of its own, inline_asm_elementwise
    # because the native path is CUDA-only.
    RETAINED = (
        "higher_order.auto_functionalized",
        "higher_order.inline_asm_elementwise",
    )

    @staticmethod
    def _rng_hop_ops():
        from torch._prims import rng_prims

        return {
            "higher_order.run_and_save_rng_state": rng_prims.run_and_save_rng_state,
            "higher_order.run_with_rng_state": rng_prims.run_with_rng_state,
            "higher_order.graphsafe_run_with_rng_state": (
                rng_prims.graphsafe_run_with_rng_state
            ),
            "higher_order.run_dtensor_rng_op": rng_prims.run_dtensor_rng_op,
        }

    def test_entries_removed_from_fallback_list(self):
        for name in self.REMOVED:
            self.assertNotIn(
                name, LOWERING_FALLBACK_NAMES, f"{name} is still in the fallback list"
            )

    def test_policy_no_longer_selects_the_rng_hops(self):
        ops = self._rng_hop_ops()
        for name in self.REMOVED:
            self.assertIs(is_lowering_fallback(ops[name]), False, name)
            self.assertNotIn(ops[name], FALLBACK_LIST, name)

    def test_upstream_rng_fallback_stays_registered(self):
        # The redundancy argument only holds if upstream really keeps a
        # fallback handler in the lowering table after the entries are gone.
        for name, op in self._rng_hop_ops().items():
            handler = lowerings[op]
            self.assertTrue(
                getattr(handler, "_is_fallback_handler", False),
                f"{name} is no longer a fallback handler",
            )

    def test_unrelated_hop_entries_stay(self):
        for name in self.RETAINED:
            self.assertIn(
                name, LOWERING_FALLBACK_NAMES, f"{name} was removed by mistake"
            )


if __name__ == "__main__":
    run_tests()
