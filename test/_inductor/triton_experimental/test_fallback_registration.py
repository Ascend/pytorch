# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Triton-EX fallback registration must not depend on the CI environment (#6411).

``make_fallback()`` rejects, under CI, an op that has a decomposition in
PyTorch's global registry even when Inductor's active table does not carry it.
The NPU policy selects its fallbacks against the active table, so the
registration skips that CI-only check for a single call instead of aborting
backend activation.
"""
import os
import subprocess
import sys
import textwrap
from contextlib import ExitStack
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._decomp import get_decompositions
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental import (
    lowering,
    lowering_fallback_list as policy,
)

aten = torch.ops.aten


class TestFallbackRegistration(TestCase):
    # The three table states the registration rule has to tell apart, on the
    # aten.ldexp overloads the issue was reported with.
    GLOBAL_ONLY = aten.ldexp.out  # blacklisted; global registry only
    NO_DECOMPOSITION = aten.ldexp.default  # blacklisted; no decomposition anywhere
    SIBLING = aten.ldexp.Tensor  # not blacklisted (precision fallback only)

    def _sweep(self, names, active=(), registered=None):
        """Run the blacklist sweep with a synthetic policy.

        Returns the ``make_fallback()`` calls as ``(op, kwargs)``, the
        recorded ``FALLBACK_LIST`` and the synthetic ``lowerings`` table.
        """
        calls, recorded = [], []
        if registered is None:
            registered = {
                aten.ldexp: object(),
                self.GLOBAL_ONLY: object(),
                self.SIBLING: object(),
            }

        def fake_make_fallback(op, **kwargs):
            calls.append((op, kwargs))

        patches = dict(
            lowerings=registered,
            decompositions=dict.fromkeys(active, object()),
            EXPLICIT_FALLBACK_LIST=(),
            FALLBACK_LIST=recorded,
            make_fallback=mock.Mock(side_effect=fake_make_fallback),
        )
        with ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(lowering, name, value))
            stack.enter_context(
                mock.patch.object(policy, "LOWERING_FALLBACK_NAMES", names)
            )
            lowering._orig_npu_inductor_fallbacks()
        return calls, recorded, registered

    def test_active_decomposition_is_kept(self):
        # Inductor currently uses this overload's decomposition: no fallback.
        self.assertTrue(get_decompositions([self.GLOBAL_ONLY]))
        calls, recorded, _ = self._sweep(
            {str(self.GLOBAL_ONLY)}, active=(self.GLOBAL_ONLY,)
        )
        self.assertEqual(calls, [])
        self.assertEqual(recorded, [])

    def test_global_only_decomposition_keeps_the_policy_fallback(self):
        # The policy selected the fallback and only the global registry has a
        # decomposition: the fallback is registered, and only the CI-only
        # check is skipped for this one call.
        self.assertTrue(get_decompositions([self.GLOBAL_ONLY]))
        calls, recorded, _ = self._sweep({str(self.GLOBAL_ONLY)})
        self.assertEqual(calls, [(self.GLOBAL_ONLY, {"warn": False})])
        self.assertEqual(recorded, [self.GLOBAL_ONLY])

    def test_policy_fallback_without_decomposition_uses_the_plain_call(self):
        self.assertFalse(get_decompositions([self.NO_DECOMPOSITION]))
        calls, recorded, _ = self._sweep({str(self.NO_DECOMPOSITION)})
        self.assertEqual(calls, [(self.NO_DECOMPOSITION, {})])
        self.assertEqual(recorded, [self.NO_DECOMPOSITION])

    def test_unselected_sibling_keeps_its_path(self):
        self.assertFalse(policy.is_lowering_fallback(self.SIBLING))
        sibling_lowering = object()
        registered = {
            aten.ldexp: object(),
            self.GLOBAL_ONLY: object(),
            self.SIBLING: sibling_lowering,
        }
        calls, recorded, after = self._sweep(
            {str(self.GLOBAL_ONLY)}, registered=registered
        )
        self.assertEqual([op for op, _ in calls], [self.GLOBAL_ONLY])
        self.assertEqual(recorded, [self.GLOBAL_ONLY])
        self.assertIs(after[self.SIBLING], sibling_lowering)

    def test_packet_entry_registers_each_overload_once(self):
        calls, recorded, _ = self._sweep({str(aten.ldexp)})
        self.assertEqual(
            {str(op): kwargs.get("warn", True) for op, kwargs in calls},
            {
                str(self.SIBLING): False,
                str(self.GLOBAL_ONLY): False,
                str(self.NO_DECOMPOSITION): True,
            },
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(recorded), 3)

    def test_packet_entry_keeps_fallback_over_active_decomposition(self):
        # A packet-level entry covers every overload, including the ones
        # Inductor currently decomposes: they keep the native fallback.
        calls, recorded, _ = self._sweep({str(aten.ldexp)}, active=(self.GLOBAL_ONLY,))
        self.assertEqual(
            {str(op): kwargs for op, kwargs in calls},
            {
                str(self.SIBLING): {"warn": False},
                str(self.GLOBAL_ONLY): {"override_decomp": True},
                str(self.NO_DECOMPOSITION): {},
            },
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(recorded), 3)

    def test_packet_entries_with_active_decomposition_stay_fallbacks(self):
        # Real registration state: these overloads are reached through
        # packet-level entries and Inductor has a decomposition for them.
        from torch._inductor.lowering import fallbacks

        for op in (
            aten.max_pool3d_with_indices.default,
            aten.max_pool3d_with_indices.out,
            aten.__xor__.Tensor,
            aten.__xor__.Scalar,
            torch.ops._dtensor.shard_dim_alltoall.default,
        ):
            with self.subTest(op=op):
                self.assertTrue(policy.is_lowering_fallback(op))
                self.assertIn(op, fallbacks)

    def test_activation_completes_under_ci(self):
        # Issue #6411: with CI set, the activation aborted at
        # make_fallback(aten.ldexp.out) before any graph was built.
        code = textwrap.dedent("""
            import torch
            import torch_npu
            from torch_npu.utils._dynamo import register_inductor_npu

            register_inductor_npu()

            from torch._inductor.lowering import fallbacks, lowerings
            from torch_npu._inductor.triton_experimental import lowering as te

            ldexp_out = torch.ops.aten.ldexp.out
            frexp = torch.ops.aten.frexp.Tensor
            sibling = torch.ops.aten.ldexp.Tensor
            assert ldexp_out in fallbacks and ldexp_out in te.FALLBACK_LIST
            assert frexp in fallbacks and frexp in te.FALLBACK_LIST
            assert sibling in lowerings
            assert sibling not in fallbacks and sibling not in te.FALLBACK_LIST
        """)
        env = dict(
            os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental", CI="1"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            timeout=600, env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    run_tests()
