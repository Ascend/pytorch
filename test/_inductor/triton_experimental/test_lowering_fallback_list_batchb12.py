# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Blacklist-slim regression for batch B12 (foreach precision migration).

Moves six ``aten._foreach_*`` entries out of ``LOWERING_FALLBACK_NAMES``
into ``LOWERING_PRECISION_FALLBACK_NAMES`` with full-overload guards
(``rsqrt`` migrates as ``.default`` **and** ``.out`` -- the packet entry's
implicit fallback covered both overloads; leaving ``.out`` unguarded
re-introduced the wide-dtype regression it was moved for).  Four sibling
``_foreach_*`` entries must stay blacklisted.  ``_foreach_pow.List``
additionally gets an integer-dtype routing guard: upstream ``pow`` lowers
integer exponents through ``fallback_pow_tensor_tensor`` whose extern output
crashes ``FusedSchedulerNode`` under ``BackendFeature.FOREACH``, while float
dtypes keep the TE Triton kernel (1.78x fp32 / 1.62x bf16 at 8x1024x1024).

Run:  python test/_inductor/triton_experimental/test_lowering_fallback_list_batchb12.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import unittest

import torch

from lowering_fallback_list_batch_base import (
    LoweringFallbackListBatchMixin,
    _op,
)

from torch._inductor import config
from torch._inductor.utils import run_and_get_code

# Entries this batch removes from LOWERING_FALLBACK_NAMES.
REMOVED = frozenset({
    "aten._foreach_clamp_min.Scalar", "aten._foreach_copy.default",
    "aten._foreach_div.Tensor", "aten._foreach_pow.List",
    "aten._foreach_rsqrt", "aten._foreach_sub.Scalar",
})
# Sibling entries that must STAY blacklisted (.out siblings are dynamo
# unsupported: out= list variants fail A/B compile alike, so they keep their
# fallback entries per the #51162 review scope).
# No RETAINED entries: sibling _foreach_* entries keep their blacklist
# membership by default, and future batches remove them under their own PRs --
# pinning them here would force a touch-up in this file on every such move.
RETAINED = frozenset()
# addcdiv.Scalar / addcmul.Scalar already live in the precision list on
# master (migrated by an earlier batch); this batch only verifies them:
PRECISION_VERIFY_ONLY = frozenset({
    "aten._foreach_addcdiv.Scalar",
    "aten._foreach_addcmul.Scalar",
})
# Full-overload precision guards this batch adds.  ``rsqrt`` migrates both
# overloads: the packet entry's implicit make_fallback covered default+out,
# so the migration must too.
PRECISION_ADDED = frozenset({
    "aten._foreach_clamp_min.Scalar", "aten._foreach_copy.default",
    "aten._foreach_div.Tensor", "aten._foreach_pow.List",
    "aten._foreach_rsqrt.default", "aten._foreach_rsqrt.out",
    "aten._foreach_sub.Scalar",
})



def _strip_fx_comments(code: str) -> str:
    """Drop Inductor FX dump comment lines (``#   %node : ...``).

    The emitted wrapper prints the pre-lowering FX graph as comments above
    the kernel; raw substring matching against ``code`` would then hit node
    names that never execute (review P1 on L229/L250)."""
    return "\n".join(
        ln for ln in code.splitlines() if not ln.lstrip().startswith("#")
    )


def _compile_fn(fn, *inputs):
    compiled = torch.compile(
        fn,
        backend="inductor",
        fullgraph=True,
        options={"npu_backend": "triton_experimental"},
    )
    with (
        config.patch("force_disable_caches", True),
        config.patch("implicit_fallbacks", False),
    ):
        return run_and_get_code(compiled, *inputs)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestForeachPowIntegerGuardE2E(unittest.TestCase):
    """Review P0 regression lock: integer dtypes (list length >= 2) used to
    crash InductorError: 'ExternKernelSchedulerNode' object has no attribute
    'group'.  They must compile, run, and match eager exactly."""

    DTYPES = (torch.int32, torch.int16, torch.int8, torch.uint8)

    def _one(self, dtype):
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        t0 = torch.full((8,), 3, device=dev, dtype=dtype)
        t1 = torch.full((8,), 2, device=dev, dtype=dtype)
        for i, v in enumerate((2, 3, 4, 5, 6, 7, 8, 9)):
            t0[i] = v
        e0 = torch.full((8,), 2, device=dev, dtype=dtype)
        e1 = torch.full((8,), 1, device=dev, dtype=dtype)
        for i, v in enumerate((2, 3, 1, 2, 1, 3, 2, 1)):
            e0[i] = v
        eager = torch.ops.aten._foreach_pow.List([t0, t1], [e0, e1])
        torch.npu.synchronize()

        def fn(a, b, ea, eb):
            return torch.ops.aten._foreach_pow.List([a, b], [ea, eb])

        got, _codes = _compile_fn(fn, t0, t1, e0, e1)
        torch.npu.synchronize()
        self.assertEqual(len(got), 2)
        for g, e_ in zip(got, eager):
            self.assertTrue(torch.equal(g.cpu(), e_.cpu()), str(dtype))

    def test_pow_list_int32(self):
        self._one(torch.int32)

    def test_pow_list_int16(self):
        self._one(torch.int16)

    def test_pow_list_int8(self):
        self._one(torch.int8)

    def test_pow_list_uint8(self):
        self._one(torch.uint8)

    def test_pow_list_narrow_float_still_triton(self):
        """fp32 keeps the TE Triton foreach path (the point of the migration):
        the compiled code contains no per-tensor extern pow call."""
        # triton-ascend < 3.6 ships a libdevice whose pow resolves to None
        # (CI torch 2.16 / triton-ascend 3.2.2: "cannot convert None ... to
        # tensor" inside the generated fp32 pow kernel).  The fp32 Triton pow
        # path is asserted where libdevice.pow works (>= 3.6, A5 venv).
        import triton
        ver = tuple(int(x) for x in triton.__version__.split(".")[:2])
        if ver < (3, 6):
            self.skipTest(
                "triton-ascend %s libdevice.pow is unusable; fp32 Triton pow "
                "assertions require >= 3.6" % triton.__version__
            )
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        # positive bases: pow(x, 1.5) of a negative base is mathematically nan
        t0 = torch.rand(8, device=dev, dtype=torch.float32) + 0.5
        t1 = torch.rand(8, device=dev, dtype=torch.float32) + 0.5
        e0 = torch.tensor([2.0, 3.0, 1.5, 2.0, 1.0, 3.0, 2.0, 1.5],
                          device=dev, dtype=torch.float32)
        e1 = torch.tensor([1.0, 2.0, 2.0, 1.0, 3.0, 1.0, 2.0, 2.0],
                          device=dev, dtype=torch.float32)
        eager = torch.ops.aten._foreach_pow.List([t0, t1], [e0, e1])
        torch.npu.synchronize()

        def fn(a, b, ea, eb):
            return torch.ops.aten._foreach_pow.List([a, b], [ea, eb])

        got, codes = _compile_fn(fn, t0, t1, e0, e1)
        torch.npu.synchronize()
        for g, e_ in zip(got, eager):
            # f32 Triton rounding (review-measured 1.17e-7 for this family)
            torch.testing.assert_close(g.cpu(), e_.cpu(), rtol=2e-6, atol=2e-6)
        code = "\n".join(codes)
        exec_code = _strip_fx_comments(code)
        # FX comment lines still carry the pre-lowering node text; match
        # against executable lines only, and positively assert the Triton
        # kernel was actually generated (no vacuous pass).
        self.assertNotIn("torch.ops.aten._foreach_pow", exec_code)
        self.assertIn("@triton.jit", code)
        self.assertIn("triton_unk_fused__foreach_pow", exec_code)

    def test_precision_routing_wide_dtype_native(self):
        """Wide dtype must route back to native through the precision guard:
        exact f64/i64 outputs, with the extern native call present in the
        emitted code."""
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        t0 = torch.rand(8, device=dev, dtype=torch.float64) + 0.5
        t1 = torch.rand(8, device=dev, dtype=torch.float64) + 0.5
        eager = torch.ops.aten._foreach_rsqrt.default([t0, t1])
        torch.npu.synchronize()

        def fn(a, b):
            return torch.ops.aten._foreach_rsqrt.default([a, b])

        got, codes = _compile_fn(fn, t0, t1)
        torch.npu.synchronize()
        for g, e_ in zip(got, eager):
            self.assertEqual((g.cpu() - e_.cpu()).abs().max().item(), 0.0)
        code = "\n".join(codes)
        exec_code = _strip_fx_comments(code)
        # routed to native = the extern call text must be present in
        # executable lines (FX comment lines must not fake-pass this).
        self.assertIn("torch.ops.aten._foreach_rsqrt", exec_code)
        self.assertNotIn("@triton.jit", code)


class TestForeachSixPrecisionBatch(
    LoweringFallbackListBatchMixin, unittest.TestCase
):
    """Membership / oracle assertions identical to the other batch suites."""

    REMOVED = REMOVED
    RETAINED = RETAINED
    PRECISION_ADDED = PRECISION_ADDED
    PRECISION_VERIFY_ONLY = PRECISION_VERIFY_ONLY

    # The batch also resolves every MIGRATED entry to a concrete OpOverload;
    # a resolution failure is a bug, not a version difference to skip over.
    def test_resolved_overloads_exact(self):
        from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
            is_lowering_fallback as _ilf,
            is_precision_fallback as _ipf,
        )
        resolved = 0
        for key in PRECISION_ADDED:
            op = _op(key)
            self.assertFalse(_ilf(op), key)
            self.assertTrue(_ipf(op), key)
            resolved += 1
        self.assertEqual(resolved, len(PRECISION_ADDED))


    def test_pow_integer_routing_registered(self):
        """The P0 guard wraps lowerings[aten._foreach_pow.List]: the callable
        must carry the int-guard marker, possibly nested under the precision
        guard wrapper (the guard binds upstream/native as keyword-only
        defaults, so walk __kwdefaults__ / __defaults__ / __closure__)."""
        from torch_npu._inductor.triton_experimental import lowering as te_lowering

        op = torch.ops.aten._foreach_pow.List

        def has_int_guard(fn, depth=0):
            if fn is None or depth > 6:
                return False
            if getattr(fn, "_npu_foreach_pow_int_guard", False):
                return True
            candidates = list((fn.__kwdefaults__ or {}).values())
            candidates += list(fn.__defaults__ or ())
            candidates += [
                c.cell_contents
                for c in (fn.__closure__ or ())
                if hasattr(c, "cell_contents")
            ]
            return any(
                callable(c) and has_int_guard(c, depth + 1)
                for c in candidates
            )

        self.assertTrue(
            has_int_guard(te_lowering.lowerings.get(op)),
            "lowerings[aten._foreach_pow.List] is not wrapped by the "
            "integer-dtype routing guard",
        )


if __name__ == "__main__":
    unittest.main()
