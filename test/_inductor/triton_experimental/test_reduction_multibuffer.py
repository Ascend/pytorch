# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Unit tests for >= Ascend950 Triton-EX reduction & pointwise AutoBlockify optimizations."""

import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch_npu  # noqa: F401
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.runtime.triton_compat import Config
from torch._inductor.utils import IndentedBuffer

from torch_npu._inductor.triton_experimental import (
    config as ncfg,
    device_props,
    npu_triton_heuristics as h,
)
from torch_npu._inductor.triton_experimental.codegen import npu_header
from torch_npu._inductor.triton_experimental.codegen.cpp_wrapper import _emit_recipe
from torch_npu._inductor.triton_experimental.codegen.triton import NPUTritonKernel


def _cfg(xb, rb=None):
    kw = {"XBLOCK": xb} if rb is None else {"XBLOCK": xb, "R0_BLOCK": rb}
    return Config(kw, num_warps=8, num_stages=1)


def _stages(cfgs):
    return [(c.kwargs["XBLOCK"], c.num_stages) for c in cfgs]


class TestMultibufferHeuristics(unittest.TestCase):
    def test_ub_budget_boundary(self):
        ub = 256 * 1024
        for x, r, d_ub, expected in [
            (32, 512, 4, True),
            (64, 512, 4, False),
            (128, 128, 4, True),
            (256, 128, 4, False),
            (0, 512, 4, False),
        ]:
            self.assertEqual(
                h._reduction_ub_supports_multibuffer(x, r, d_ub=d_ub, num_load=1, num_reduction=1, ub_capacity_bytes=ub),
                expected,
            )
        with mock.patch.object(ncfg.npu_triton, "codegen_upcast_to_fp32", True):
            self.assertFalse(
                h._reduction_ub_supports_multibuffer(64, 512, d_ub=2, num_load=1, num_reduction=1, ub_capacity_bytes=ub)
            )

    def test_reduction_modes_and_soc_gate(self):
        hints = {"x": 65536, "r0_": 512}
        tmeta = {"signature": {"in_ptr0": "*fp32", "out_ptr0": "*fp32"}}
        base = [_cfg(16, 512), _cfg(32, 512), _cfg(64, 512)]
        with mock.patch.object(h, "_NPU_UB_CAPACITY_BYTES", 256 * 1024):
            with mock.patch.object(device_props, "is_a5", return_value=False):
                out = h._apply_reduction_multibuffer_configs(base, hints, tmeta, {"num_load": 1, "num_reduction": 1})
                self.assertEqual(_stages(out), [(16, 1), (32, 1), (64, 1)])
            with mock.patch.object(device_props, "is_a5", return_value=True):
                for mode, expected in [
                    ("off", [(16, 1), (32, 1), (64, 1)]),
                    ("replace", [(16, 2), (32, 2), (64, 1)]),
                    ("dual", [(16, 1), (16, 2), (32, 1), (32, 2), (64, 1)]),
                ]:
                    imeta = {"num_load": 1, "num_reduction": 1, "npu_backend_config": {"reduction_multibuffer_mode": mode}}
                    self.assertEqual(_stages(h._apply_reduction_multibuffer_configs(base, hints, tmeta, imeta)), expected)

    def test_persistent_and_argreduce_ub_calibration(self):
        tmeta_bf16 = {"signature": {"in_ptr0": "*bf16", "out_ptr0": "*bf16"}}
        tmeta_fp32 = {"signature": {"in_ptr0": "*fp32", "out_ptr0": "*fp32"}}
        rep = {"reduction_multibuffer_mode": "replace"}
        with mock.patch.object(h, "_NPU_UB_CAPACITY_BYTES", 256 * 1024), mock.patch.object(
            device_props, "is_a5", return_value=True
        ):
            # LayerNorm: 2 hoisted 1D loads excluded, num_reduction capped at 2
            out_ln = h._apply_reduction_multibuffer_configs(
                [_cfg(4), _cfg(8), _cfg(16)], {"x": 8192, "r0_": 1024}, tmeta_bf16,
                {"num_load": 3, "num_reduction": 4, "npu_hoisted_1d_loads": 2, "npu_backend_config": rep},
                default_rblock=1024, is_persistent=True,
            )
            self.assertEqual(_stages(out_ln), [(4, 2), (8, 2), (16, 1)])
            # Pure-vector argreduce: eff_num_red=1 -> XB=32 fits s=2
            out_arg = h._apply_reduction_multibuffer_configs(
                [_cfg(16), _cfg(32), _cfg(64)], {"x": 65536, "r0_": 512}, tmeta_fp32,
                {"num_load": 1, "num_reduction": 3, "npu_vec_argreduce": True, "npu_backend_config": rep},
                default_rblock=512, is_persistent=True,
            )
            self.assertEqual(_stages(out_arg), [(16, 2), (32, 2), (64, 1)])
            out_plain = h._apply_reduction_multibuffer_configs(
                [_cfg(8), _cfg(32)], {"x": 8192, "r0_": 1024}, tmeta_bf16,
                {"num_load": 1, "num_reduction": 2, "npu_backend_config": rep}, default_rblock=1024,
            )
            self.assertEqual(_stages(out_plain), [(8, 2), (32, 1)])

    def test_pointwise_multibuffer_gates(self):
        tmeta = {"signature": {"in_ptr0": "*bf16", "in_ptr1": "*bf16", "out_ptr0": "*bf16"}}
        cfgs = [_cfg(16384), _cfg(21840)]
        meta = {
            "num_load": 2,
            "atomic_add_found": False,
            "npu_backend_config": {"pointwise_multibuffer_mode": "replace", "pointwise_coarsen_factor": 16},
        }
        with mock.patch.object(h, "_NPU_UB_CAPACITY_BYTES", 256 * 1024), mock.patch.object(
            h, "_npu_total_cores", return_value=64
        ):
            with mock.patch.object(device_props, "is_a5", return_value=True):
                res_big = h._apply_pointwise_multibuffer_configs(cfgs, {"x": 16 * 1024 * 1024}, tmeta, meta)
                res_small = h._apply_pointwise_multibuffer_configs(cfgs, {"x": 65536}, tmeta, meta)
                self.assertEqual(_stages(res_big), [(16384, 2), (21840, 1)])
                self.assertEqual(_stages(res_small), [(16384, 1), (21840, 1)])
            with mock.patch.object(device_props, "is_a5", return_value=False):
                res_non_a5 = h._apply_pointwise_multibuffer_configs(cfgs, {"x": 16 * 1024 * 1024}, tmeta, meta)
                self.assertEqual(_stages(res_non_a5), [(16384, 1), (21840, 1)])


class TestTileCoarseningContract(unittest.TestCase):
    @staticmethod
    def _kernel(*, inside_reduction, rsplit=False, free_blocks=("x0_blocks",)):
        x_tree = SimpleNamespace(is_reduction=False, is_loop=False)
        r_tree = SimpleNamespace(is_reduction=True, is_loop=inside_reduction)
        return SimpleNamespace(
            inside_reduction=inside_reduction, num_reduction=1 if inside_reduction else 0,
            range_trees=[x_tree, r_tree], npu_rsplit_partial=rsplit,
            is_combo_kernel=False, atomic_add_found=False,
            _npu_free_blocks_names=lambda: list(free_blocks),
        )

    def test_reduction_and_pointwise_tiers(self):
        k_red, k_rsplit = self._kernel(inside_reduction=True), self._kernel(inside_reduction=True, rsplit=True)
        k_pw1d = self._kernel(inside_reduction=False)
        k_pw2d = self._kernel(inside_reduction=False, free_blocks=("x0_blocks", "x1_blocks"))
        with mock.patch.object(device_props, "is_a5", return_value=True), mock.patch.object(
            device_props, "get_npu_vector_core_count", return_value=64
        ), mock.patch.object(ncfg, "reduction_coarsen_factor", 8), mock.patch.object(ncfg, "pointwise_coarsen_factor", 16):
            self.assertEqual(NPUTritonKernel._npu_tile_coarsen_tiers(k_red), [(8, 512)])
            self.assertEqual(NPUTritonKernel._npu_tile_coarsen_tiers(k_pw1d), [(16, 1024), (8, 512)])
            self.assertIsNone(NPUTritonKernel._npu_tile_coarsen_tiers(k_rsplit))
            self.assertIsNone(NPUTritonKernel._npu_tile_coarsen_tiers(k_pw2d))
        with mock.patch.object(device_props, "is_a5", return_value=True), mock.patch.object(
            device_props, "get_npu_vector_core_count", return_value=128
        ), mock.patch.object(ncfg, "reduction_coarsen_factor", 8):
            self.assertEqual(NPUTritonKernel._npu_tile_coarsen_tiers(k_red), [(8, 1024)])
        with mock.patch.object(device_props, "is_a5", return_value=False):
            self.assertIsNone(NPUTritonKernel._npu_tile_coarsen_tiers(k_red))

    def test_coarsen_tail_clamps_before_int32_cast(self):
        kernel = self._kernel(inside_reduction=False)
        kernel._npu_emit_total_blocks = NPUTritonKernel._npu_emit_total_blocks.__get__(kernel)
        tiers = [(16, 1024), (8, 512)]
        kernel._npu_tile_coarsen_tiers = lambda: tiers
        buf = IndentedBuffer()
        NPUTritonKernel._codegen_npu_dispatch_prologue(kernel, buf)

        # The remainder can be int64. Clamp before narrowing to match the int32 full group.
        code = buf.getvalue()
        self.assertIn("_coarsen_rem = x0_blocks - group_base", code)
        for k, _ in tiers:
            with self.subTest(k=k):
                self.assertIn(
                    f"group_size = tl.minimum(tl.maximum(_coarsen_rem, 0), {k}).to(tl.int32)",
                    code,
                )

    def test_coarsen_recipe_cpp_wrapper_compatible(self):
        recipe = {
            "lines": [
                "x0_blocks = (x0numel + XBLOCK - 1) // XBLOCK",
                "grid_blocks_0 = (x0_blocks + 7) // 8 if x0_blocks >= 512 else x0_blocks",
                "grid_blocks = (x0_blocks + 15) // 16 if x0_blocks >= 1024 else grid_blocks_0",
            ],
            "factors": ["grid_blocks"],
        }
        buf = IndentedBuffer()
        _emit_recipe(buf, recipe, {"x0numel", "XBLOCK"})
        cpp = buf.getvalue()
        for tok in ("grid_blocks_0", "grid_blocks", "grid_0", "?"):
            self.assertIn(tok, cpp)


class TestPersistentReductionAndXmask(unittest.TestCase):
    @staticmethod
    def _pers_stub(*, hint=ReductionHint.INNER, xnumel=8192, rnumel=1024, rtypes=("welford_reduce",), num_sched=2, r_sizes=None):
        r_dims = list(r_sizes) if r_sizes is not None else [rnumel]
        rnodes = [
            SimpleNamespace(
                node=SimpleNamespace(data=SimpleNamespace(reduction_type=rt, get_reduction_size=lambda _d=r_dims: _d)),
                get_ranges=lambda _d=r_dims: ([xnumel], _d),
            )
            for rt in rtypes
        ]
        features = SimpleNamespace(
            numel=sympy.Integer(xnumel) if isinstance(xnumel, int) else xnumel,
            reduction_nodes_numels=(rnumel,),
            reduction_numel=sympy.Integer(rnumel) if isinstance(rnumel, int) else rnumel,
            get_reduction_hint=lambda: hint, reduction_nodes=lambda: rnodes,
            scheduler_nodes=lambda: [object()] * num_sched,
        )
        return SimpleNamespace(
            inside_reduction=True, cooperative_reduction=False, mix_order_reduction=False,
            features=features, _get_persistent_RBLOCK=NPUTritonKernel._get_persistent_RBLOCK,
            _NPU_ARGREDUCE_TYPES=NPUTritonKernel._NPU_ARGREDUCE_TYPES,
        )

    def test_exact_persistent_rblock_and_gate(self):
        fake_v = SimpleNamespace(graph=SimpleNamespace(sizevars=SimpleNamespace(simplify=lambda x: x)))
        with mock.patch("torch_npu._inductor.triton_experimental.codegen.triton.V", fake_v), mock.patch.object(
            device_props, "is_a5", return_value=True
        ), mock.patch.object(device_props, "get_npu_ub_size_bytes", return_value=256 * 1024), mock.patch.object(
            ncfg, "enable_persistent_reduction", True
        ), mock.patch.object(ncfg, "persistent_reduction_max_rnumel", 2048):
            for inp, exp in [(768, 768), (1536, 1536), (1024, 1024), (37, 64), (5, 8)]:
                self.assertEqual(NPUTritonKernel._get_persistent_RBLOCK(inp), exp)
            for kw, exp in [
                (dict(rnumel=1024, rtypes=("welford_reduce",), num_sched=2), True),
                (dict(rnumel=768, rtypes=("welford_reduce",), num_sched=2), True),
                (dict(rnumel=512, rtypes=("argmax_with_value",), num_sched=1), True),
                (dict(rnumel=512, rtypes=("sum",), num_sched=1), False),
                (dict(rnumel=512, rtypes=("online_softmax_reduce",), num_sched=2), False),
                (dict(hint=ReductionHint.OUTER, rnumel=1024, rtypes=("welford_reduce",), num_sched=2), False),
                (dict(rnumel=4096, rtypes=("sum",), num_sched=2), False),
                (dict(rnumel=32, rtypes=("sum",), num_sched=2, r_sizes=[4, 8]), False),
                (dict(xnumel=1, rnumel=124, rtypes=("sum",), num_sched=2), False),
            ]:
                self.assertEqual(NPUTritonKernel.should_use_persistent_reduction(self._pers_stub(**kw)), exp, kw)

    @staticmethod
    def _emit_header(
        lengths, *, ndim=2, persistent=True, is_a5=True, elide=True, batch_invariant=False
    ):
        nodes = {
            f"x{i}": SimpleNamespace(name=f"x{i}", length=sympy.sympify(l), divisor=sympy.Integer(1))
            for i, l in enumerate(lengths)
        }
        tree = SimpleNamespace(
            prefix="x", numel=sympy.prod(n.length for n in nodes.values()), nodes=nodes, tree_node_mapping={},
            is_loop=False, is_reduction=False, grid_dim=0, tensor_dim=0,
            var_tensor_dims={name: idx for idx, name in enumerate(nodes)},
        )
        size_str = "" if ndim == 1 else "[:, None]"
        kernel = SimpleNamespace(
            index_dtype="tl.int32", inside_reduction=(ndim == 2), persistent_reduction=(ndim == 2 and persistent),
            range_trees=[tree],
            _npu_pre_loop_code=IndentedBuffer(), iteration_ranges_get_pid=lambda _t: "(group_base + i)",
            indexing_size_str=lambda _d: size_str, rename_indexing=lambda e: e,
        )
        code = IndentedBuffer()
        fake_v = SimpleNamespace(graph=SimpleNamespace(sizevars=SimpleNamespace(
            optimization_hint=lambda x: int(x) if isinstance(x, (int, sympy.Integer)) else 128
        )))
        with mock.patch.object(device_props, "is_a5", return_value=is_a5), mock.patch.object(
            ncfg, "elide_divisible_xmask", elide
        ), mock.patch.object(npu_header, "_is_batch_invariant", return_value=batch_invariant), mock.patch.object(
            npu_header, "V", fake_v
        ):
            npu_header._codegen_header_npu_for_tree(kernel, tree, code)
        return code.getvalue()

    def test_divisible_xmask_elision_and_guards(self):
        self.assertIn(
            "x0mask = tl.full([real_block_x0], True, tl.int1)[:, None] if (x0numel % real_block_x0 == 0) else (x0index < x0numel)",
            self._emit_header([8192], ndim=2, persistent=True),
        )
        self.assertIn(
            "x0mask = tl.full([real_block_x0], True, tl.int1) if (x0numel % real_block_x0 == 0) else (x0index < x0numel)",
            self._emit_header([16384], ndim=1),
        )
        for kw in [
            dict(lengths=[8192], is_a5=False),
            dict(lengths=[8192], elide=False),
            dict(lengths=[8192], ndim=2, persistent=False),  # non-persistent 2D reduction kept masked
            dict(lengths=[sympy.Symbol("s0")]),
            dict(lengths=[0]),
            dict(lengths=[2**31]),
            dict(lengths=[8192], batch_invariant=True),
            dict(lengths=[50, 4]),  # multi-axis free tree kept masked
        ]:
            out = self._emit_header(**kw)
            self.assertNotIn("x0numel % real_block_x0", out, kw)
            self.assertIn("x0mask = ", out, kw)

    def test_soc_version_threshold_and_force_override(self):
        # 220 (910B1) and 250..256 (Ascend910_93xx / A3) are < Ascend950 (260).
        try:
            for soc, expected_ge_950, expected_ub in [
                (220, False, 192 * 1024),
                (250, False, 192 * 1024),
                (256, False, 192 * 1024),
                (260, True, 256 * 1024),
                (270, True, 256 * 1024),
            ]:
                device_props.is_a5.cache_clear()
                with mock.patch.object(torch_npu._C, "_npu_get_soc_version", return_value=soc):
                    self.assertEqual(device_props.is_a5(), expected_ge_950, soc)
                    self.assertEqual(device_props.get_npu_ub_size_bytes(), expected_ub, soc)

            # force_is_a5 must take effect dynamically without clearing the soc cache.
            device_props.is_a5.cache_clear()
            with mock.patch.object(torch_npu._C, "_npu_get_soc_version", return_value=250) as mocked:
                self.assertFalse(device_props.is_a5())
                with ncfg.patch(force_is_a5=True):
                    self.assertTrue(device_props.is_a5())
                self.assertFalse(device_props.is_a5())
                with ncfg.patch(force_is_a5=False):
                    self.assertFalse(device_props.is_a5())
                self.assertEqual(mocked.call_count, 1)
        finally:
            device_props.is_a5.cache_clear()


if __name__ == "__main__":
    unittest.main()
