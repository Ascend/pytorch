# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Shared base for the blacklist-slim batch regression tests.

Each batch PR ships a ``test_lowering_fallback_list_batchb*.py`` under
``test/_inductor/triton_experimental/`` that declares which operator entries
the batch removes from ``LOWERING_FALLBACK_NAMES``, which sibling entries must
stay blacklisted, and which full-overload guards it adds to
``LOWERING_PRECISION_FALLBACK_NAMES``.  The membership / ``is_lowering_fallback``
assertions are identical across batches, so they live here as a mixin: a new
batch only mixes :class:`LoweringFallbackListBatchMixin` into its
``unittest.TestCase``, declares its frozensets and adds any batch-specific
behavioral tests.

This module deliberately does NOT match ``test_*.py`` so ``run_test.py`` does
not collect it as a standalone test file; the mixin is not a ``TestCase``
subclass, so ``unittest.main()`` in a batch test file runs it once (through the
concrete batch class), not as a vacuous base suite.
"""
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    LOWERING_PRECISION_FALLBACK_NAMES,
    is_lowering_fallback,
    is_precision_fallback,
)

AT = torch.ops.aten
PR = torch.ops.prims


def _op(key):
    """Resolve a ``"aten.<name>.<overload>"`` / ``"prims.<name>"`` key to its
    operator object, matching ``torch_npu._inductor.triton_experimental.
    lowering_fallback_list._is_fallback``'s packet/concrete lookup."""
    ns, sub = key.split(".", 1)
    obj = {"aten": AT, "prims": PR}[ns]
    if "." in sub:
        name, overload = sub.rsplit(".", 1)
        return getattr(getattr(obj, name), overload)
    return obj.__getattr__(sub)


class LoweringFallbackListBatchMixin:
    """Assertion mixin for the blacklist-slim batch regression tests.

    A batch class mixes this in and declares only the entries it touches:

    * ``REMOVED`` — entries this batch removes from ``LOWERING_FALLBACK_NAMES``;
    * ``RETAINED`` — sibling entries that must stay blacklisted (guard against
      over-deletion: only the exact overloads above are released);
    * ``PRECISION_ADDED`` — full-overload guards this batch adds to
      ``LOWERING_PRECISION_FALLBACK_NAMES``;
    * ``PRECISION_VERIFY_ONLY`` — existing precision guards this batch only
      verifies (present + active), not added here.

    plus any batch-specific behavioral tests (compile vs eager).
    """

    REMOVED = frozenset()
    RETAINED = frozenset()
    PRECISION_ADDED = frozenset()
    PRECISION_VERIFY_ONLY = frozenset()

    @property
    def _all(self):
        return self.REMOVED | self.RETAINED

    def test_removed_entries_absent(self):
        for key in self.REMOVED:
            self.assertNotIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_retained_entries_present(self):
        for key in self.RETAINED:
            self.assertIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_is_lowering_fallback_semantics(self):
        # mirror the oracle `blacklisted` field: removed -> False, retained -> True
        for key in self._all:
            expect = key in self.RETAINED
            self.assertEqual(is_lowering_fallback(_op(key)), expect, key)

    def test_precision_guards_present(self):
        for key in self.PRECISION_ADDED:
            self.assertIn(key, LOWERING_PRECISION_FALLBACK_NAMES, key)

    def test_precision_guards_not_fallback(self):
        # a guard overload is a released (real-lowering) overload, so it must
        # not simultaneously sit in the main fallback list.
        for key in self.PRECISION_ADDED:
            self.assertNotIn(key, LOWERING_FALLBACK_NAMES, key)

    def test_is_precision_fallback_semantics(self):
        for key in self.PRECISION_ADDED:
            self.assertTrue(is_precision_fallback(_op(key)), key)

    def test_verify_only_guards_present(self):
        for key in self.PRECISION_VERIFY_ONLY:
            self.assertIn(key, LOWERING_PRECISION_FALLBACK_NAMES, key)
            self.assertTrue(is_precision_fallback(_op(key)), key)
