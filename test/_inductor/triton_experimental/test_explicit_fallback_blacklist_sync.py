"""Black-list sync: EXPLICIT_FALLBACK_LIST covers the default backend's fallback
entries that the bulk pass cannot discover.

The bulk pass walks the upstream ``lowerings`` table, so an op with no entry there
is invisible to it; with ``implicit_fallbacks=False`` (strict mode) the graph then
fails with ``MissingOperatorWithoutDecomp``.

Only the two ``prims.*`` primitives qualify today.  Torch's own decompositions
never emit them, but a graph that builds the primitive directly does not compile
in strict mode without the explicit entries -- that is what the compile cases
below pin.  The default list's ``aten.bucketize.Scalar_out`` / ``Tensor_out`` are
deliberately not synced: ``out=`` calls are functionalized to the non-out form
before inductor, so those overloads never reach the lowering pass and the entries
would be inert.
"""

import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import unittest

import torch
from torch._inductor import config
from torch._inductor.lowering import lowerings
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental import lowering_fallback_list

prims = torch.ops.prims

_OPT = {"npu_backend": "triton_experimental"}

SYNCED = [
    prims.remainder.default,
    prims.signbit.default,
]


class TestExplicitFallbackBlacklistSync(TestCase):
    def test_synced_ops_present(self):
        for op in SYNCED:
            self.assertIn(op, lowering_fallback_list.EXPLICIT_FALLBACK_LIST)

    def test_synced_ops_are_registered_as_fallbacks(self):
        # What the sync buys: ``lowerings`` is the table the bulk pass walks, and
        # the table strict mode reports a miss against.  Without the explicit
        # entries both ops are absent from it.  Merely being present is too weak
        # (any lowering would pass), so also pin that the registered callable is
        # the fallback handler.
        for op in SYNCED:
            with self.subTest(op=op):
                self.assertIn(op, lowerings)
                fn = lowerings[op]
                is_fb = getattr(fn, "_is_fallback_handler", False) or "fallback_handler" in getattr(
                    fn, "__qualname__", ""
                )
                self.assertTrue(is_fb, "%s is registered but not as a fallback handler" % op)

    def test_python_functions_not_carried_over(self):
        # while_loop / associative_scan in the default list are plain Python
        # functions, not ops: they never match a lowering-table key.
        from torch._higher_order_ops.associative_scan import associative_scan
        from torch._higher_order_ops.while_loop import while_loop

        for fn in (while_loop, associative_scan):
            self.assertNotIn(fn, lowering_fallback_list.EXPLICIT_FALLBACK_LIST)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_prims_nodes_compile_in_strict_mode(self):
        # Red before the sync: both cases raise MissingOperatorWithoutDecomp from
        # GraphLowering.call_function once implicit fallbacks are turned off.
        x = torch.randn(64, device="npu")
        y = torch.randn(64, device="npu").abs() + 0.5
        cases = [
            ("prims.remainder", lambda a, b: prims.remainder.default(a, b), (x, y)),
            ("prims.signbit", lambda a: prims.signbit.default(a), (x,)),
        ]
        for name, fn, args in cases:
            with self.subTest(op=name):
                torch._dynamo.reset()
                with config.patch(implicit_fallbacks=False):
                    compiled = torch.compile(
                        fn, backend="inductor", fullgraph=True, options=_OPT
                    )
                    actual = compiled(*args)
                self.assertEqual(actual, fn(*args))


if __name__ == "__main__":
    run_tests()
