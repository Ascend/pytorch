#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Subgraph-carrying HOPs are no longer registered in the TE fallback list.

While ``higher_order.cond`` / ``while_loop`` sit in
``LOWERING_FALLBACK_NAMES``, ``fallback_handler`` treats the ``Subgraph``
arguments as Tensors (it reads ``.dtype``) and every TE compile aborts with
``AttributeError: 'Subgraph' object has no attribute 'dtype'``.

The static assertions pin the list itself; the compile cases are the actual
red/green evidence -- with the entries present they fail on that
AttributeError, with the entries removed they compile and match eager.
"""
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import unittest  # noqa: E402

import torch  # noqa: E402
from torch.testing._internal.common_utils import TestCase, run_tests  # noqa: E402
import torch_npu  # noqa: E402,F401
import torch_npu._inductor  # noqa: E402,F401
from torch_npu._inductor.triton_experimental.lowering_fallback_list import (  # noqa: E402
    LOWERING_FALLBACK_NAMES,
)

_OPT = {"npu_backend": "triton_experimental"}

requires_npu = unittest.skipUnless(
    torch.npu.is_available(), "requires an NPU device"
)


class TestHopFallbackRemoved(TestCase):
    """带 Subgraph 的 HOP 不再登记进 fallback 名单，且确实能编译出正确数值。

    这些名字在名单里时，``fallback_handler`` 会把 ``Subgraph`` 实参按 Tensor
    处理（读 ``.dtype``）并抛 ``AttributeError``，TE 下 cond / while_loop 一律编译失败。
    """

    REMOVED = (
        "higher_order.cond",
        "higher_order.foreach_map",
        "higher_order.invoke_quant",
        "higher_order.invoke_subgraph",
        "higher_order.while_loop",
        "higher_order.while_loop_stack_output",
        "higher_order.with_effects",
    )

    # ``higher_order.inline_asm_elementwise`` is kept only because removing it
    # buys nothing: torch already registers a real lowering for it
    # (``lower_inline_asm_elementwise`` in torch/_inductor/lowering.py) which
    # this entry replaces with ``fallback_handler``, and on NPU both states fail
    # -- so deleting the entry changes the error, not the outcome.  This is *not*
    # a claim that removing it would be unsafe.
    #
    # ``higher_order.auto_functionalized`` is deliberately NOT pinned here:
    # torch already falls back to it upstream (``make_fallback(
    # auto_functionalized)`` in torch/_inductor/lowering.py), so its entry in
    # this list is redundant and deleting it leaves the lowering table
    # unchanged.  #50248 removes it.
    #
    # ``higher_order.triton_kernel_wrapper_mutation`` is deliberately NOT listed:
    # torch registers a real lowering for it (``triton_kernel_wrap_*``) and this
    # fallback entry replaces that lowering with ``fallback_handler``, which drops
    # user ``@triton.jit`` kernels and leaves the output uninitialized (#6413).
    # It was already removed from the list by #49515; pinning it here would turn
    # a revert of that MR into a red test.
    RETAINED = ("higher_order.inline_asm_elementwise",)

    def test_entries_removed_from_fallback_list(self):
        for name in self.REMOVED:
            self.assertNotIn(name, LOWERING_FALLBACK_NAMES, f"{name} 仍在 fallback 名单中")

    def test_unrelated_hop_entries_stay(self):
        for name in self.RETAINED:
            self.assertIn(name, LOWERING_FALLBACK_NAMES, f"{name} 被误删")

    @staticmethod
    def _compile(fn, *args):
        torch._dynamo.reset()
        compiled = torch.compile(
            fn, backend="inductor", fullgraph=True, options=_OPT
        )
        return compiled(*args)

    @requires_npu
    def test_cond_compiles_and_matches_eager(self):
        x = torch.randn(64, device="npu")

        def fn(t, pred):
            return torch.cond(pred, lambda u: u + 1.0, lambda u: u - 1.0, (t,))

        for flag in (True, False):
            pred = torch.tensor(flag, device="npu")
            got = self._compile(fn, x, pred)
            self.assertEqual(got, fn(x, pred))

    @requires_npu
    def test_while_loop_compiles_and_matches_eager(self):
        from torch._higher_order_ops.while_loop import while_loop

        x = torch.randn(64, device="npu")

        def fn(acc):
            def cond_loop(i, a):
                return i < 4

            def body_loop(i, a):
                return i + 1, a * 2.0

            carried = (torch.tensor(0, device="npu"), acc)
            return while_loop(cond_loop, body_loop, carried)[1]

        got = self._compile(fn, x)
        self.assertEqual(got, fn(x))

    @requires_npu
    def test_foreach_map_compiles_and_matches_eager(self):
        try:
            from torch._higher_order_ops.foreach_map import foreach_map
        except ImportError:
            self.skipTest("foreach_map HOP is not available in this torch build")

        x = torch.randn(64, device="npu")

        def fn(t):
            return foreach_map(lambda a: a * 2.0, [t, t])[0]

        got = self._compile(fn, x)
        self.assertEqual(got, fn(x))


if __name__ == "__main__":
    run_tests()
