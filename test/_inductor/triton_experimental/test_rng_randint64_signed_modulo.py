# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

"""TE backend: torch.compile(randint) must compile on NPU (issue 6787).

Upstream inductor emits every randint through ``triton_helpers.randint64``
(no 32-bit path exists), whose composed u64 modulo is out of spec on
memory-based targets (910B family). Emission is routed per SoC: A5 (950
family) keeps the upstream u64 implementation; 910B uses the vendor
signed-i64 helper in ``npu_triton_helpers``, which is bitwise-equal to the
upstream result on the whole span domain 0 < high - low <= 2**64 - 1 --
one signed i64 modulo on the draw's low 63 bits plus a single conditional
correction for narrow spans, bitcast-domain arithmetic for spans >= 2**63
-- with no u64 div/rem/compare on any path, so dynamic bounds and
full-range spans stay on the inline triton route. The helper's integer
semantics are locked by a pure-Python mirror test against the exact u64
reference over boundary and seeded random draws (the hardware equivalence
evidence from the review round); the earlier shrink + span-guard draft
(63-bit bias amplification, dead lowering-layer guard, silent full-span
collapse) is retired.

The behavioral tests compile one emission form per case and check the
contract: int64 output with every value inside [low, high). The class is
gated to triton-ascend >= 3.6: older bishengir lines miscompile or reject
the u64 shift chain this path relies on.
"""

import random
import unittest
from unittest import mock

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

try:
    from torch._inductor.utils import run_and_get_code
except ImportError:  # older torch keeps the helper under testing._internal
    from torch.testing._internal.inductor_utils import run_and_get_code

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401


def _ta_compiles_u64_randint_chain():
    try:
        import triton

        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
        return (major, minor) >= (3, 6)
    except Exception:
        return False


def _soc_routes_randint64_upstream():
    """True where the SoC supports u64 div/rem (A5/950 family): randint64
    emission keeps the upstream implementation."""
    try:
        from torch_npu._inductor.triton_experimental.device_props import is_a5

        return is_a5()
    except Exception:
        return False


def _compile(fn, **kwargs):
    return torch.compile(fn, options={"npu_backend": "triton_experimental"}, **kwargs)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
@unittest.skipUnless(
    _ta_compiles_u64_randint_chain(),
    "requires triton-ascend >= 3.6 (older bishengir lines miscompile the "
    "u64 shift/remainder chain randint64 relies on, or reject u64 ops "
    "outright; verify on a triton-ascend 3.6+ environment)",
)
class TestRandint64SignedModulo(TestCase):
    def setUp(self):
        super().setUp()
        from torch_npu._inductor.triton_experimental import npu_triton_helpers

        if not hasattr(npu_triton_helpers, "randint64"):
            self.skipTest(
                "requires the vendor signed-i64 randint helper from this "
                "MR: the CI UT wheel is cut from master, so these legs "
                "activate once the MR lands and the master wheel rebuilds")
        torch._dynamo.reset()
        torch.npu.manual_seed(0)

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def _assert_in_range(self, out, low, high):
        self.assertEqual(out.dtype, torch.int64)
        self.assertGreaterEqual(out.min().item(), low)
        self.assertLess(out.max().item(), high)

    def test_plain_small_range(self):
        # compiled randint routes through randint64 at every bound magnitude;
        # the small plain business form failed to compile exactly like the
        # large-range forms before the override.
        out = _compile(lambda: torch.randint(0, 1000, (64,), device="npu"))()
        self._assert_in_range(out, 0, 1000)

    def test_bounds_past_int32(self):
        low, high = 2**32, 2**40
        out = _compile(lambda: torch.randint(low, high, (64,), device="npu"))()
        self._assert_in_range(out, low, high)

    def test_dynamic_symbolic_upper_bound(self):
        def fn(h):
            torch._check(h >= 0)
            return torch.randint(0, h, (16,), device="npu", dtype=torch.int64)

        high = 2**31 + 1234
        out = _compile(fn, dynamic=True)(high)
        self._assert_in_range(out, 0, high)

    @unittest.skipUnless(
        _soc_routes_randint64_upstream(),
        "full-range randint keeps the upstream u64 path on A5 (950 family) only",
    )
    def test_full_range_upstream_soc950(self):
        # Regression for the global-override era: the signed helper collapsed
        # every full-range draw onto `low` (the 2**64-1 span wraps to -1 as
        # i64). On A5 the upstream u64 implementation must stay in range and
        # spread across the span.
        low, high = -(2**63), 2**63 - 1
        out, codes = run_and_get_code(
            _compile(lambda: torch.randint(low, high, (256,), device="npu")))
        self._assert_in_range(out, low, high)
        self.assertNotEqual(out.min().item(), out.max().item())
        self.assertTrue(any(
            "from torch._inductor.runtime import triton_helpers as upstream_triton_helpers" in c
            and "upstream_triton_helpers.randint64(" in c
            for c in codes
        ), "full-range A5 draw did not use the upstream helper binding")

    @unittest.skipIf(
        _soc_routes_randint64_upstream(),
        "full-range randint stays on the upstream u64 path on A5 (950 family)",
    )
    def test_full_span_inline_exact_on_910b(self):
        # review round: the shrink draft collapsed every full-range draw
        # onto `low` (nunique = 1) and the lowering-layer guard meant to
        # divert wide spans never ran (randint lowers to
        # prims.inductor_randint before lowering). The signed helper is
        # exact across the whole span domain, so a full-span draw compiles
        # INLINE -- no extern detour, no business-level error, in range
        # with real spread.
        low, high = -(2**63), 2**63 - 1
        out, codes = run_and_get_code(
            _compile(lambda: torch.randint(low, high, (256,), device="npu")))
        self._assert_in_range(out, low, high)
        self.assertNotEqual(out.min().item(), out.max().item())
        self.assertTrue(
            any("@triton.jit" in c for c in codes),
            "full-span draw did not stay on the inline triton route")
        self.assertTrue(
            any("npu_triton_helpers.randint64(" in c for c in codes),
            "full-span 910B draw did not use the vendor helper binding")


class TestRandint64EmissionRouting(TestCase):
    """Per-SoC emission of the randint64 helper (decision-level, no device).

    A5 (950 family) keeps the upstream u64 implementation; memory-based
    targets (910B family) take the vendor signed-i64 helper.
    """

    def test_common_imports_bind_combo_helper_aliases(self):
        from torch_npu._inductor.triton_experimental.codegen.triton import NPUTritonKernel

        imports = NPUTritonKernel.gen_common_triton_imports()
        upstream = "from torch._inductor.runtime import triton_helpers, triton_heuristics"
        local = "from torch_npu._inductor.triton_experimental import npu_triton_helpers as triton_helpers"
        self.assertIn(upstream, imports)
        self.assertIn(local, imports)
        self.assertGreater(imports.index(local), imports.index(upstream))
        self.assertIn(
            "from torch._inductor.runtime import triton_helpers as upstream_triton_helpers", imports
        )
        local_math = (
            "from torch_npu._inductor.triton_experimental.npu_triton_helpers "
            "import libdevice, math as tl_math"
        )
        self.assertIn(local_math, imports)
        self.assertGreater(imports.index(local_math), imports.index(upstream))

    def test_a5_routes_upstream_and_910b_routes_vendor(self):
        from torch_npu._inductor.triton_experimental import device_props
        from torch_npu._inductor.triton_experimental.codegen.triton import (
            NPUTritonKernelOverrides,
        )

        with mock.patch.object(device_props, "is_a5", return_value=True):
            self.assertEqual(
                NPUTritonKernelOverrides.randint64("s", "o", "l", "h"),
                "upstream_triton_helpers.randint64(s, o, l, h)")
        with mock.patch.object(device_props, "is_a5", return_value=False):
            self.assertEqual(
                NPUTritonKernelOverrides.randint64("s", "o", "l", "h"),
                "npu_triton_helpers.randint64(s, o, l, h)")


class TestRandint64ExactnessSimulation(TestCase):
    """Bitwise mirror of the vendor helper against exact u64 sampling.

    The helper's integer semantics are SoC-independent, so a pure-Python
    mirror of the signed-i64 algorithm is checked against the exact
    reference ``(draw mod span) + low`` in the u64 domain: every boundary
    draw x boundary span, plus seeded random draws per span class. This
    locks the algorithm the hardware equivalence evidence (review round)
    was collected for -- any future edit to the helper must re-derive it.
    """

    SPANS = [
        (0, 1), (0, 2), (0, 3), (-7, 13), (2**62, 2**62 + 3),
        (0, 2**61 - 1), (0, 3 * 2**61),
        (0, 2**63 - 1), (0, 2**63), (-(2**63), 0),
        (0, 2**63 + 1), (-(2**63), 2**63 - 1), (0, 2**64 - 1),
    ]
    DRAWS = [
        0, 1, 2, 3, 2**32 - 1, 2**32, 2**63 - 2, 2**63 - 1, 2**63,
        2**63 + 1, 2**64 - 2, 2**64 - 1,
    ]

    @staticmethod
    def _mirror(r, low, high):
        # mirrors npu_triton_helpers.randint64's integer semantics in the
        # u64 domain (i64 wraparound == u64 wraparound bitwise)
        mask = (1 << 64) - 1
        size = (high - low) & mask
        if size < (1 << 63):
            m = (r >> 1) % size
            b = r & 1
            sub = size - m - b
            rem = (m - sub) if m >= sub else (m + m + b)
        else:
            rem = (r - size) if r >= size else r
        return (rem + low) & mask

    def test_boundary_draws_times_spans_exact(self):
        mask = (1 << 64) - 1
        for low, high in self.SPANS:
            size = (high - low) & mask
            for r in self.DRAWS:
                ref = ((r % size) + low) & mask
                self.assertEqual(
                    self._mirror(r, low, high), ref,
                    f"draw={r} span={size} low={low}")

    def test_random_draws_exact(self):
        mask = (1 << 64) - 1
        rng = random.Random(20261225)
        for low, high in ((0, 2**63 - 1), (-(2**63), 2**63 - 1),
                          (5, 10**18), (0, 3 * 2**61)):
            size = (high - low) & mask
            for _ in range(20000):
                r = rng.getrandbits(64)
                ref = ((r % size) + low) & mask
                self.assertEqual(self._mirror(r, low, high), ref)



if __name__ == "__main__":
    run_tests()
