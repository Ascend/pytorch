# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit coverage for the mix-order reduction config and grid plumbing.

The mix-order kernel signature declares ``RSPLIT_SIZE`` / ``NUM_STAGES`` as
constexpr and the launcher computes an ``RSPLIT_SIZE``-wide grid, so the
heuristic must keep both sides in sync even when the upstream
``apply_rsplit_size`` registry is missing (torch 2.13/2.14).  These tests pin
that contract plus the persistent ``R0_BLOCK`` emission and a compiled
end-to-end regression.
"""

import json
import os
import sys
import types
from types import SimpleNamespace
from unittest import mock

# Must be set before torch_npu._inductor picks the backend.
os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
import torch._inductor.config as inductor_config
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu.testing  # noqa: F401
import torch_npu._inductor.triton_experimental.launcher_codegen as _launcher
import torch_npu._inductor.triton_experimental.npu_triton_heuristics as _heur
from torch_npu._inductor.triton_experimental.codegen import triton as _codegen


def _config(**kwargs):
    return _heur.Config(dict(kwargs))


class TestApplyMixOrderConfig(TestCase):
    def setUp(self):
        super().setUp()
        # The pinned tile is derived from the UB budget; keep the probe
        # deterministic and independent of the device under test.
        self._ub = mock.patch.object(
            _heur, "get_npu_ub_size_bytes", return_value=192 * 1024
        )
        self._ub.start()
        self.addCleanup(self._ub.stop)
        self._xblock = mock.patch.object(_heur.ncfg, "mix_order_xblock", 0)
        self._xblock.start()
        self.addCleanup(self._xblock.stop)

    @staticmethod
    def _without_registry():
        # Simulate torch 2.13/2.14, where the heuristic registry does not
        # ship apply_rsplit_size.
        return mock.patch.dict(
            sys.modules, {"torch._inductor.heuristics.registry": None}
        )

    def test_backfills_rsplit_size_when_registry_is_missing(self):
        configs = [_config(XBLOCK=16, NUM_STAGES=3)]
        with self._without_registry():
            out = _heur._apply_mix_order_config(
                configs, {"x": 512, "r0_": 64}, {"RSPLIT_SIZE": 128}, 64
            )

        self.assertEqual(len(out), 1)
        self.assertIs(out[0], configs[0])
        kwargs = out[0].kwargs
        self.assertEqual(kwargs["RSPLIT_SIZE"], 128)
        self.assertIn("NUM_STAGES", kwargs)
        xblock = kwargs["XBLOCK"]
        self.assertGreaterEqual(xblock, 1)
        self.assertEqual(xblock & (xblock - 1), 0)
        self.assertEqual(128 % xblock, 0)

    def test_keeps_rsplit_size_derived_by_the_heuristic(self):
        class _Heuristic:
            @staticmethod
            def apply_rsplit_size(configs, size_hints, inductor_meta):
                for config in configs:
                    config.kwargs.setdefault("RSPLIT_SIZE", 64)
                return configs

        configs = [_config(XBLOCK=1)]
        # torch 2.13 does not ship the ``torch._inductor.heuristics`` package at
        # all, so patching the attribute path raises ModuleNotFoundError there.
        # Inject the stub through ``sys.modules`` instead: ``from ... import
        # ...`` resolves it on 2.13 / 2.14 / 2.15+ alike.
        registry = SimpleNamespace(
            get_codegen_heuristic=lambda *args, **kwargs: _Heuristic()
        )
        heuristics = types.ModuleType("torch._inductor.heuristics")
        heuristics.registry = registry
        with mock.patch.dict(
            sys.modules,
            {
                "torch._inductor.heuristics": heuristics,
                "torch._inductor.heuristics.registry": registry,
            },
        ):
            out = _heur._apply_mix_order_config(
                configs, {"x": 4096, "r0_": 64}, {"RSPLIT_SIZE": 4096}, 64
            )

        kwargs = out[0].kwargs
        self.assertEqual(kwargs["RSPLIT_SIZE"], 64)
        self.assertEqual(kwargs["XBLOCK"], min(4, 64))

    def test_nonpositive_pin_does_not_raise(self):
        with mock.patch.object(_heur.ncfg, "mix_order_xblock", -8):
            with self._without_registry():
                out = _heur._apply_mix_order_config(
                    [_config()], {"x": 64, "r0_": 64}, {"RSPLIT_SIZE": 128}, 64
                )

        self.assertEqual(out[0].kwargs["XBLOCK"], 1)

    def test_invalid_rsplit_size_falls_back_to_one(self):
        with self._without_registry():
            out = _heur._apply_mix_order_config(
                [_config()], {"x": 64, "r0_": 64}, {"RSPLIT_SIZE": "bogus"}, 64
            )

        self.assertEqual(out[0].kwargs["RSPLIT_SIZE"], 1)
        self.assertEqual(out[0].kwargs["XBLOCK"], 1)

    def test_no_rsplit_size_leaves_configs_untouched(self):
        configs = [_config(XBLOCK=16)]
        out = _heur._apply_mix_order_config(
            configs, {"x": 64, "r0_": 64}, {}, 64
        )
        self.assertIs(out, configs)
        self.assertEqual(out[0].kwargs, {"XBLOCK": 16})


class TestMixOrderGrid(TestCase):
    def setUp(self):
        super().setUp()
        # max_tiles is None by default; the compiled launcher path always
        # runs with an integer tile cap.
        self._tiles = mock.patch.object(inductor_config.triton, "max_tiles", 3)
        self._tiles.start()
        self.addCleanup(self._tiles.stop)

    def test_empty_input_keeps_one_masked_program(self):
        grid = _heur.grid(0)({"RSPLIT_SIZE": 128})
        self.assertEqual(grid, (1, 1, 1))

    def test_grid_counts_rsplit_tiles(self):
        grid = _heur.grid(256)({"RSPLIT_SIZE": 128})
        self.assertEqual(grid, (2, 1, 1))

    def test_launcher_grid_expression_is_floored(self):
        lines = _launcher._gen_grid_code(
            {},
            ["xnumel"],
            [],
            SimpleNamespace(kwargs={"RSPLIT_SIZE": 128}),
            {"grid_type": "MixOrderReductionGrid"},
            num_cores=40,
            is_a5=False,
        )
        body = "\n".join(lines)
        self.assertIn("grid_0 = max(1, (xnumel + 128 - 1) // 128)", body)


class TestPersistentR0Block(TestCase):
    def test_persistent_reduction_emits_r0_block(self):
        class _Tree:
            is_reduction = True
            prefix = "r0_"
            numel = 1000

        class _Code:
            def __init__(self):
                self.lines = []

            def writeline(self, line):
                self.lines.append(line)

        kernel = SimpleNamespace(
            range_trees=[_Tree()],
            inside_reduction=False,
            persistent_reduction=True,
            cooperative_reduction=False,
            no_x_dim=False,
            _get_persistent_RBLOCK=lambda numel: 1024,
        )
        code = _Code()
        _codegen.NPUTritonKernel.codegen_static_numels(kernel, code)
        self.assertEqual(code.lines, ["R0_BLOCK: tl.constexpr = 1024"])


@inductor_config.patch(
    {
        "triton.cooperative_reductions": False,
        "triton.force_cooperative_reductions": False,
    }
)
class TestMixOrderReductionNumerics(TestCase):
    def setUp(self):
        super().setUp()
        from torch._inductor import metrics

        metrics.reset()

    def test_two_axis_sum_matches_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        if not inductor_config.triton.mix_order_reduction:
            self.skipTest("mix-order reduction is disabled")

        def f(x):
            return x.sum(dim=-1), x.sum(dim=0)

        # Fix the seed: the CI assertion runs at atol/rtol 1e-3, and the mix
        # order kernel reorders the summation, so unseeded inputs make the
        # comparison non-deterministic across shards.
        torch.manual_seed(0)
        x = torch.randn(32768, 768, device="npu")
        ref = f(x)
        act = torch.compile(f)(x)
        for expected, actual in zip(ref, act):
            self.assertEqual(expected, actual, atol=1e-3, rtol=1e-3)

        from torch._inductor import metrics

        self.assertTrue(metrics.codegen_mix_order_reduction)


class TestMixOrderWorkerSnapshot(TestCase):
    """The pinned tile must follow the metadata snapshot, not the local ncfg.

    With parallel compilation the generated wrapper can be loaded (and its
    heuristic decorator re-run) in a worker process, where a producer-side
    ``config.patch()`` never reached ``ncfg``.  The snapshot carried by
    ``inductor_meta["npu_backend_config"]`` is the only channel that keeps the
    worker on the producer's tile.
    """

    def setUp(self):
        super().setUp()
        self._ub = mock.patch.object(
            _heur, "get_npu_ub_size_bytes", return_value=192 * 1024
        )
        self._ub.start()
        self.addCleanup(self._ub.stop)
        # Worker-side defaults: the producer's override is not visible here.
        self._worker_defaults = mock.patch.multiple(
            _heur.ncfg, mix_order_xblock=0, mix_order_num_warps=8
        )
        self._worker_defaults.start()
        self.addCleanup(self._worker_defaults.stop)

    @staticmethod
    def _without_registry():
        return mock.patch.dict(
            sys.modules, {"torch._inductor.heuristics.registry": None}
        )

    def test_common_meta_snapshots_both_knobs(self):
        with mock.patch.multiple(
            _codegen.ncfg, mix_order_xblock=16, mix_order_num_warps=4
        ):
            meta = _codegen.NPUTritonKernel.inductor_meta_common()
        snapshot = meta["npu_backend_config"]
        self.assertEqual(snapshot["mix_order_xblock"], 16)
        self.assertEqual(snapshot["mix_order_num_warps"], 4)

    def test_worker_pins_tile_from_snapshot(self):
        # ncfg is back at its defaults (setUp); only the snapshot carries the
        # producer's 8 / 4 choice.
        meta = {
            "RSPLIT_SIZE": 128,
            "npu_backend_config": {
                "mix_order_xblock": 8,
                "mix_order_num_warps": 4,
            },
        }
        with self._without_registry():
            out = _heur._apply_mix_order_config(
                [_config()], {"x": 512, "r0_": 64}, meta, 64
            )
        self.assertEqual(out[0].kwargs["XBLOCK"], 8)
        self.assertEqual(out[0].num_warps, 4)

    def test_snapshot_survives_the_worker_channel(self):
        # inductor_meta crosses the process boundary as serialized data, so the
        # snapshot must stay JSON-clean and keep the producer's pin.
        with mock.patch.multiple(
            _codegen.ncfg, mix_order_xblock=8, mix_order_num_warps=4
        ):
            snapshot = _codegen.NPUTritonKernel.inductor_meta_common()[
                "npu_backend_config"
            ]
        worker_meta = json.loads(
            json.dumps({"RSPLIT_SIZE": 128, "npu_backend_config": snapshot})
        )
        with self._without_registry():
            out = _heur._apply_mix_order_config(
                [_config()], {"x": 512, "r0_": 64}, worker_meta, 64
            )
        self.assertEqual(out[0].kwargs["XBLOCK"], 8)
        self.assertEqual(out[0].num_warps, 4)

    def test_snapshot_wins_over_worker_local_config(self):
        # XBLOCK is a constexpr baked into the compiled kernel, so a stale
        # worker-local value must not override the producer's pin.
        meta = {
            "RSPLIT_SIZE": 128,
            "npu_backend_config": {
                "mix_order_xblock": 4,
                "mix_order_num_warps": 8,
            },
        }
        with mock.patch.multiple(
            _heur.ncfg, mix_order_xblock=16, mix_order_num_warps=16
        ), self._without_registry():
            out = _heur._apply_mix_order_config(
                [_config()], {"x": 512, "r0_": 64}, meta, 64
            )
        self.assertEqual(out[0].kwargs["XBLOCK"], 4)
        self.assertEqual(out[0].num_warps, 8)

    def test_meta_without_snapshot_falls_back_to_local_config(self):
        # Cached wrappers produced before the snapshot gained these keys must
        # keep working.
        with mock.patch.object(_heur.ncfg, "mix_order_xblock", 2):
            with self._without_registry():
                out = _heur._apply_mix_order_config(
                    [_config()], {"x": 512, "r0_": 64}, {"RSPLIT_SIZE": 128}, 64
                )
        self.assertEqual(out[0].kwargs["XBLOCK"], 2)


if __name__ == "__main__":
    run_tests()
