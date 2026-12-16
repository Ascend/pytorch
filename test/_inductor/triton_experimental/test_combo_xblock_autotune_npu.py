# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Owner(s): ["module: inductor"]
"""Unit coverage for the TE combo XBLOCK autotune candidate set.

The switch widens the combo's shared XBLOCK to its neighbours so the normal
per-config compile+benchmark path can pick a winner. Four things have to hold
and none of them need an NPU to check, because the whole decision is pure
Python: candidate construction, the tier partition, the config snapshot the
heuristics read the switch from, and the pointwise-autotuning gate.

Set ``INDUCTOR_TEST_DEVICE`` when the import of torch_npu needs a device.
"""

import unittest
from unittest import mock

import torch  # noqa: F401
import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401

from torch_npu._inductor.triton_experimental import config as te_config
from torch_npu._inductor.triton_experimental import npu_triton_heuristics as nth


def _run_foreach(xblock, *, size_hints=(1025,), meta_extra=None, allow=None,
                 disable_pointwise=False):
    """Call foreach() and return the XBLOCK values it offered.

    ``cached_autotune`` is replaced so nothing compiles; the point is which
    configs reach it.
    """
    inductor_meta = {"te_combo_meta": {"combo_xblock": xblock},
                     "npu_backend_config": {}}
    if allow is not None:
        inductor_meta["npu_backend_config"]["te_combo_allow_autotune"] = allow
    if meta_extra:
        inductor_meta.update(meta_extra)

    seen = {}

    def fake_cached_autotune(size_hints, configs, **kwargs):
        seen["configs"] = [c.kwargs.get("XBLOCK") for c in configs]
        return "stub"

    with mock.patch.object(nth, "cached_autotune", side_effect=fake_cached_autotune), \
         mock.patch.object(nth, "disable_pointwise_autotuning",
                           return_value=disable_pointwise):
        nth.foreach({"x": size_hints[0]}, {"signature": {}},
                    filename=None, inductor_meta=inductor_meta)
    return seen.get("configs", [])


class TestComboXblockCandidates(unittest.TestCase):
    """Candidate construction around the codegen-time default."""

    def setUp(self):
        self._patch = te_config.patch(te_combo_allow_autotune=True)
        self._patch.__enter__()
        self.addCleanup(self._patch.__exit__, None, None, None)

    def test_switch_off_offers_only_the_default(self):
        got = _run_foreach(256, allow=False)
        self.assertEqual(got, [256])

    def test_switch_on_offers_one_step_either_side(self):
        # HALVINGS=1, DOUBLINGS=1 => 128, 256, 512
        self.assertEqual(_run_foreach(256, allow=True), [128, 256, 512])

    def test_halvings_and_doublings_are_not_swapped(self):
        """Widening one side must not move the other."""
        with mock.patch.object(nth, "_TE_COMBO_XBLOCK_TUNE_DOUBLINGS", 2):
            got = _run_foreach(256, allow=True)
        # One halving from 256 is 128; two doublings reach 1024. If the two
        # constants were swapped the list would run 64..512 instead.
        self.assertEqual(got, [128, 256, 512, 1024])

    def test_bounds_clamp_the_candidates(self):
        # Upper bound: a default at MAX cannot produce anything above MAX.
        got = _run_foreach(nth._TE_COMBO_XBLOCK_MAX, allow=True)
        self.assertTrue(all(v <= nth._TE_COMBO_XBLOCK_MAX for v in got), got)
        self.assertIn(nth._TE_COMBO_XBLOCK_MAX, got)
        # Lower bound: a default at MIN keeps every candidate at or above MIN;
        # the halving below MIN is clamped out (HALVINGS=1 -> MIN/2 dropped).
        got = _run_foreach(nth._TE_COMBO_XBLOCK_MIN, allow=True)
        self.assertTrue(all(v >= nth._TE_COMBO_XBLOCK_MIN for v in got), got)
        self.assertNotIn(nth._TE_COMBO_XBLOCK_MIN // 2, got)
        self.assertIn(nth._TE_COMBO_XBLOCK_MIN, got)

    def test_default_is_kept_when_outside_the_tuned_window(self):
        """A default below the min must be re-added even when other candidates exist.

        With MIN=64 and DOUBLINGS=2 the shift candidates for a default of 32 are
        64/128 (shift 1, 2) -- inside the window and none equal to the default.
        If the keep-the-default fallback were removed, the result would lose 32
        and the test would fail, so the fallback branch is genuinely covered.
        """
        with mock.patch.object(nth, "_TE_COMBO_XBLOCK_MIN", 64), \
             mock.patch.object(nth, "_TE_COMBO_XBLOCK_TUNE_DOUBLINGS", 2):
            got = _run_foreach(32, allow=True)
        self.assertEqual(got, [64, 128, 32],
                         "window candidates plus the re-added codegen default")

    def test_a_small_size_hint_does_not_change_the_candidate_set(self):
        """The candidate set is built from the XBLOCK, not from the shape.

        ``foreach`` receives the x axis hint only, which is not the member
        length the clamp applies to, so a small hint must not be taken as a
        reason to drop candidates.
        """
        small = _run_foreach(256, size_hints=(64,), allow=True)
        large = _run_foreach(256, size_hints=(65536,), allow=True)
        self.assertEqual(small, large)

    def test_combo_num_warps_passes_through_to_every_candidate(self):
        """Reduction combos derive num_warps (e.g. 16); foreach must keep it."""
        seen = {}

        def fake_cached_autotune(size_hints, configs, **kwargs):
            seen["configs"] = configs
            return "stub"

        for allow in (False, True):
            with self.subTest(allow=allow):
                inductor_meta = {
                    "te_combo_meta": {"combo_xblock": 128, "combo_num_warps": 16},
                    "npu_backend_config": {"te_combo_allow_autotune": allow},
                }
                seen.clear()
                with mock.patch.object(nth, "cached_autotune", side_effect=fake_cached_autotune):
                    nth.foreach({"x": 1025}, {"signature": {}},
                                filename=None, inductor_meta=inductor_meta)

                configs = seen["configs"]
                self.assertTrue(configs)
                self.assertEqual(
                    [c.num_warps for c in configs],
                    [16] * len(configs),
                )


class TestComboConfigSnapshot(unittest.TestCase):
    """The heuristics must read the switch from the metadata snapshot."""

    def test_snapshot_overrides_the_global(self):
        meta = {"npu_backend_config": {"te_combo_allow_autotune": True}}
        with te_config.patch(te_combo_allow_autotune=False):
            self.assertTrue(nth._runtime_config(meta, "te_combo_allow_autotune"))

    def test_global_is_the_fallback_without_a_snapshot(self):
        with te_config.patch(te_combo_allow_autotune=True):
            self.assertTrue(nth._runtime_config({}, "te_combo_allow_autotune"))

    def test_a_worker_without_the_patch_still_sees_the_producer_value(self):
        """The case the global read got wrong: patch applied after fork."""
        with te_config.patch(te_combo_allow_autotune=False):
            self.assertEqual(_run_foreach(256, allow=True), [128, 256, 512])
            self.assertNotEqual(_run_foreach(256, allow=False), [128, 256, 512])

    def test_producer_writes_the_switch_into_the_snapshot(self):
        from torch_npu._inductor.triton_experimental.codegen import triton as te

        with te_config.patch(te_combo_allow_autotune=True):
            meta = te.NPUTritonKernel.inductor_meta_common()
        self.assertTrue(
            meta.get("npu_backend_config", {}).get("te_combo_allow_autotune"),
            "inductor_meta_common must publish the switch for the heuristics",
        )


class TestComboPointwiseGate(unittest.TestCase):
    """disable_pointwise_autotuning has to collapse the candidate set."""

    def setUp(self):
        self._patch = te_config.patch(te_combo_allow_autotune=True)
        self._patch.__enter__()
        self.addCleanup(self._patch.__exit__, None, None, None)

    def test_gate_on_collapses_to_the_default(self):
        got = _run_foreach(256, allow=True, disable_pointwise=True)
        self.assertEqual(got, [256], "a disabled gate must not autotune")

    def test_gate_off_keeps_the_candidates(self):
        got = _run_foreach(256, allow=True, disable_pointwise=False)
        self.assertEqual(got, [128, 256, 512])

    def test_max_autotune_overrides_a_disabled_gate(self):
        # pointwise()/reduction() still autotune under an explicit max_autotune
        # request even when the pointwise gate is disabled; foreach() matches.
        for key in ("max_autotune", "max_autotune_pointwise"):
            with self.subTest(key=key):
                got = _run_foreach(256, allow=True, disable_pointwise=True,
                                   meta_extra={key: True})
                self.assertEqual(got, [128, 256, 512])


class TestComboTierPartition(unittest.TestCase):
    """_partition_configs_by_tier must not drop 128/256 for combo kernels."""

    @staticmethod
    def _autotuner(inductor_meta):
        tuner = object.__new__(nth.NPUCachingAutotuner)
        tuner.inductor_meta = inductor_meta
        return tuner

    @staticmethod
    def _configs(values):
        return [nth.Config({"XBLOCK": v}, num_warps=8, num_stages=1) for v in values]

    def test_combo_candidates_are_all_primary(self):
        tuner = self._autotuner({"te_combo_meta": {"combo_xblock": 256}})
        cfgs = self._configs([128, 256, 512])
        primary, fallback = tuner._partition_configs_by_tier(cfgs)
        self.assertEqual([c.kwargs["XBLOCK"] for c in primary], [128, 256, 512],
                         "a TE combo must keep every candidate in primary")
        self.assertEqual(fallback, [])

    def test_non_combo_still_uses_the_512_cut(self):
        tuner = self._autotuner({})
        cfgs = self._configs([128, 256, 512])
        primary, fallback = tuner._partition_configs_by_tier(cfgs)
        self.assertEqual([c.kwargs["XBLOCK"] for c in primary], [512])
        self.assertEqual([c.kwargs["XBLOCK"] for c in fallback], [128, 256])


if __name__ == "__main__":
    unittest.main()
