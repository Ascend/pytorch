# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Invariant tests for the TE combo reduction tile derivation.

``te_combo_reduction_tile`` is a pure function: no device, no compilation,
so these run on CPU in any CI line.  The assertions pin the safety
invariants of the derived tile, not exact values - the formula and its
candidates may change freely as long as every derived tile still satisfies:

1. UB budget: x * r * itemsize * buffers < _NPU_UB_CAPACITY_BYTES
2. r-trips cap: rnumel // r <= _TE_COMBO_MAX_R_TRIPS
3. core coverage: num_members * ceil(numel / x) fills the vector cores
   (or x has been shrunk to its floor of 1)
4. infeasible inputs (no candidate fits) return None so the caller routes
   to the standalone fallback

Performance quality of the derived tile is owned by the combo2_probe
out-of-repo harness, not by this file.
"""

import unittest
from unittest import mock

import torch  # noqa: F401


from torch_npu._inductor.triton_experimental.codegen.triton_combo_kernel import (
    _TE_COMBO_MAX_R_TRIPS,
    te_combo_reduction_tile,
)
from torch_npu._inductor.triton_experimental.npu_triton_heuristics import (
    _NPU_UB_CAPACITY_BYTES,
    _NPU_UB_OVERHEAD_FACTOR,
)

# the body's performance-table shapes: (numel, rnumel, itemsize) with the
# probe's num_load=8 / num_members=2 (amax + sum pair)
BODY_SHAPES = [
    (2048, 512, 4),  # fp32, tile 128/32/16
    (1024, 512, 4),  # fp32, tile 64/64/16
    (4096, 256, 4),  # fp32, tile 128/32/16
    (2048, 2048, 4),  # fp32, tile 32/128/16
    (2048, 512, 2),  # bf16, tile 128/64/16
]

NUM_LOAD = 8
NUM_MEMBERS = 2


def _buffers(num_load):
    return max(2, num_load + 2)


def _ub_cap(itemsize, num_load):
    return max(
        1,
        _NPU_UB_CAPACITY_BYTES
        // (itemsize * _buffers(num_load) * _NPU_UB_OVERHEAD_FACTOR),
    )


class TestComboReductionTileInvariants(unittest.TestCase):
    """Every derived tile must stay inside the UB budget and the r-trips
    cap, and must cover the reduction with the member fleet."""

    def _assert_invariants(self, tile, numel, rnumel, itemsize, num_load):
        self.assertIsNotNone(tile)
        x, r, warps = tile
        self.assertGreaterEqual(x, 1)
        self.assertGreaterEqual(r, 1)
        # 1. UB budget in elements (strict < mirrors the candidate filter)
        self.assertLess(x * r, _ub_cap(itemsize, num_load) + 1)
        # 2. r-trips cap
        self.assertLessEqual(-(-rnumel // r), _TE_COMBO_MAX_R_TRIPS)
        # 3. core coverage or the shrink floor
        programs = NUM_MEMBERS * -(-numel // x)
        self.assertTrue(
            programs >= self._cores() or x == 1,
            f"programs={programs} below cores with x={x} not shrunk to floor",
        )
        # 4. warps legality
        self.assertGreaterEqual(warps, 1)
        self.assertLessEqual(warps, 32)

    def _cores(self):
        from torch_npu._inductor.triton_experimental import device_props

        return device_props.get_npu_vector_core_count()

    def test_body_performance_shapes(self):
        from torch_npu._inductor.triton_experimental import device_props

        cores = device_props.get_npu_vector_core_count()
        for numel, rnumel, itemsize in BODY_SHAPES:
            tile = te_combo_reduction_tile(
                numel, rnumel, itemsize, NUM_LOAD, NUM_MEMBERS
            )
            self._assert_invariants(tile, numel, rnumel, itemsize, NUM_LOAD)
            x, r, warps = tile
            programs = NUM_MEMBERS * -(-numel // x)
            # the body's perf table assumes the fleet is filled: record the
            # coverage so a formula change that drops it below the core
            # count is visible in the failure, not silently absorbed
            self.assertGreaterEqual(
                programs,
                cores,
                f"({numel}, {rnumel}, itemsize={itemsize}): programs "
                f"{programs} < cores {cores} - the body perf table is "
                f"stale, re-measure or shrink x further",
            )

    def test_r_trips_cap_holds_for_long_reductions(self):
        for rnumel in (8192, 65536, 1 << 20):
            tile = te_combo_reduction_tile(2048, rnumel, 4, NUM_LOAD, NUM_MEMBERS)
            if tile is None:
                # every candidate exceeded the trips cap: the caller falls
                # back to standalone - acceptable and covered by the None
                # contract test below
                continue
            self._assert_invariants(tile, 2048, rnumel, 4, NUM_LOAD)


class TestComboReductionTileDegenerate(unittest.TestCase):
    """Infeasible inputs must return None (the caller routes to the
    standalone fallback), never a fabricated thin tile."""

    def test_no_candidate_fits_returns_none(self):
        # rnumel so large that every formula candidate exceeds the r-trips
        # cap: the old behavior returned (1, r, 8), which defeats the
        # caller's core-utilization fallback (an xblock=1 tile makes the
        # programs-below-cores check always false)
        tile = te_combo_reduction_tile(64, 1 << 24, 4, NUM_LOAD, NUM_MEMBERS)
        self.assertIsNone(tile)

    def test_zero_numel_returns_none(self):
        tile = te_combo_reduction_tile(0, 512, 4, NUM_LOAD, NUM_MEMBERS)
        self.assertIsNone(tile)


@unittest.skipUnless(
    torch.npu.is_available(), "requires an NPU device"
)
class TestComboReductionTileEmission(unittest.TestCase):
    """With the combo machinery wired, two independent reduction members
    form a combo kernel and the derived tile constants reach its generated
    code (R0_BLOCK constexpr + the static r0_numel baked by the r-block
    passthrough)."""

    def test_tile_constants_reach_generated_code(self):
        import torch._inductor.config as inductor_config
        from torch._inductor.utils import run_and_get_code

        from torch_npu._inductor.triton_experimental import (
            config as ncfg,
            device_props,
        )

        if device_props.is_a5():
            # A5/950 is rejected by combo admission up front (the
            # te_combo_allow_a5 slot is not wired yet); unblock this test
            # there once that knob lands.
            self.skipTest("combo admission rejects A5 by design")

        a = torch.randn(2048, 512, device="npu", dtype=torch.float32)
        b = torch.randn(2048, 512, device="npu", dtype=torch.float32)

        def f(x, y):
            # Two independent reductions on different tensors so admission
            # sees two reduction members; a fused amax+sum pair would
            # collapse into one multi-output kernel before admission and
            # never reach the combo path.
            return x.amax(dim=-1, keepdim=True), y.sum(dim=-1, keepdim=True)

        with inductor_config.patch(combo_kernels=True), mock.patch.object(
            ncfg, "enable_te_combo_kernel", True
        ), mock.patch.object(
            ncfg, "te_combo_allow_reduction", True
        ), inductor_config.patch(
            {"triton.persistent_reductions": False, "split_reductions": False}
        ):
            act, codes = run_and_get_code(
                torch.compile(
                    f, options={"npu_backend": "triton_experimental"}
                ),
                a,
                b,
            )
        code = "\n".join(codes)
        eager_max, eager_sum = f(a, b)
        torch.testing.assert_close(act[0], eager_max, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(act[1], eager_sum, rtol=1e-2, atol=1e-2)
        # The combo path itself must fire: a graph that collapses into one
        # multi-output standalone kernel carries the same tile constants,
        # so this marker is what separates real emission from the
        # standalone fallback.
        self.assertIn("te_combo_meta", code)
        self.assertEqual(code.count(".run("), 1)
        # The derived tile constants must be baked into the kernel: a
        # formula/candidate change that drops the passthrough fails here.
        self.assertIn("R0_BLOCK", code)
        self.assertIn("r0_numel", code)


if __name__ == "__main__":
    unittest.main()
