# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Regressions for unmasked constant-index 0-d scalar loads in reductions (#6293)."""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Must be set BEFORE importing torch / torch_npu so torch_npu._inductor never
# initializes the legacy "default" backend (patch_simplify / NumelList) first.
os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401


def _needs_clean_subprocess() -> bool:
    if os.environ.get("TORCHINDUCTOR_NPU_BACKEND") != "triton_experimental":
        return True
    from torch_npu.utils._dynamo import _InductorNpuRegistry

    loaded = getattr(_InductorNpuRegistry, "_loaded_backend", None)
    return loaded not in (None, "triton_experimental")


def _reenter(test_id: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), test_id],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )


class _DummyBuf:
    def __init__(self):
        self._lines = []

    def writeline(self, line):
        self._lines.append(str(line))


class TestScalarLoadReductionBroadcastContract(TestCase):
    """Pure-CPU structural contract tests for 0-d unmasked constant-index scalar loads."""

    def _make_kernel(self, range_numels=(512, 8), load_mask=None):
        from torch._inductor.codegen import common as cg_common
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.triton_experimental.codegen import (
            triton as npu_triton_codegen,
        )

        kernel = object.__new__(npu_triton_codegen.NPUTritonKernel)
        kernel._npu_linearize = True
        kernel._npu_in_scalar_load = False
        kernel.inside_reduction = len(range_numels) > 1
        kernel.persistent_reduction = False
        kernel.npu_rsplit_partial = False
        kernel.is_combo_kernel = False
        kernel._load_other = None
        kernel._load_mask = load_mask
        kernel.current_node = None
        kernel.loads = _DummyBuf()
        kernel.compute = _DummyBuf()
        kernel.body = _DummyBuf()
        kernel._npu_pre_group_loads = _DummyBuf()
        kernel._npu_hoisted_1d_load_names = []
        kernel.outside_loop_vars = OrderedSet()
        kernel.store_buffer_names = OrderedSet()
        kernel.args = SimpleNamespace(
            input=lambda name: name,
            output_buffers={},
            inplace_buffers={},
        )
        kernel.range_trees = [
            SimpleNamespace(
                numel=n,
                is_reduction=(idx > 0),
                is_loop=(idx > 0),
                nodes={},
                prefix=f"r{idx - 1}_" if idx > 0 else "x",
            )
            for idx, n in enumerate(range_numels)
        ]
        kernel.range_tree_nodes = {}
        kernel.cse = cg_common.CSE(name_prefix="tmp")

        def _create_cse_var(*a, **k):
            return npu_triton_codegen.NPUTritonCSEVariable(*a, **k)

        kernel.create_cse_var = _create_cse_var

        # Python 3.10 compatible context installation (avoid 3.11+ self.enterContext).
        ctx = cg_common.V.set_kernel_handler(kernel)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        return npu_triton_codegen, kernel

    def test_unmasked_scalar_load_emits_0d_and_resets_flag(self):
        if _needs_clean_subprocess():
            res = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            return
        import sympy
        from torch._inductor.codegen.triton import IndexingOptions, TritonKernel
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.triton_experimental import config as ncfg

        mod, kernel = self._make_kernel(range_numels=(512, 8), load_mask=None)
        upstream_opts = IndexingOptions(
            "tl.full([1, 1], 0, tl.int32)",
            OrderedSet(),
            "[1, 1]",
            False,
            sympy.Integer(0),
            expand_shape=(1, 1),
        )
        sizevars = SimpleNamespace(statically_known_equals=lambda expr, value: False)
        virtualized = SimpleNamespace(
            graph=SimpleNamespace(
                sizevars=sizevars,
                get_dtype=lambda _name: torch.float32,
            ),
            interpreter=SimpleNamespace(current_node=None),
            kernel=kernel,
        )
        observed_flags = []

        def fake_upstream_load(self_k, name, idx):
            observed_flags.append(self_k._npu_in_scalar_load)
            opts = self_k.indexing(idx, block_ptr=True)
            res = self_k.cse.generate(
                self_k.loads,
                f"tl.load({name} + ({idx}))",
                dtype=torch.float32,
                shape=(),
            )
            res.mask_vars = opts.mask_vars
            if opts.expand_str:
                res = self_k.cse.generate(
                    self_k.loads,
                    f"tl.broadcast_to({res}, {opts.expand_str})",
                    dtype=torch.float32,
                    shape=opts.expand_shape,
                )
            self_k.outside_loop_vars.add(res)
            return res

        with (
            mock.patch.object(TritonKernel, "indexing", return_value=upstream_opts),
            mock.patch.object(TritonKernel, "load", fake_upstream_load),
            mock.patch.object(kernel, "filter_masks"),
            mock.patch.object(mod, "V", virtualized),
            ncfg.patch(codegen_linearize=True),
        ):
            result_var = kernel.load("in_ptr0", sympy.Integer(0))

        self.assertEqual(observed_flags, [True])
        self.assertFalse(kernel._npu_in_scalar_load)
        self.assertEqual(result_var.shape, ())
        self.assertEqual(kernel.loads._lines, ["tmp0 = tl.load(in_ptr0 + (0))"])
        self.assertTrue(any(v is result_var for v in kernel.outside_loop_vars))

        # Derived cast / binary ops over 0-d scalar loads remain 0-d and feed
        # multi-dim reduction broadcast directly without any [1] intermediate.
        cast_var = kernel.cse.generate(
            kernel.compute,
            f"{result_var}.to(tl.float32)",
            dtype=torch.float32,
            shape=result_var.shape,
        )
        self.assertEqual(cast_var.shape, ())
        bcast_2d = kernel.cse.generate(
            kernel.compute,
            f"tl.broadcast_to({cast_var}, [XBLOCK, R0_BLOCK])",
            dtype=torch.float32,
            shape=("XBLOCK", "R0_BLOCK"),
        )
        self.assertIn(
            f"{bcast_2d} = tl.broadcast_to({cast_var}, [XBLOCK, R0_BLOCK])",
            kernel.compute._lines,
        )

        # Exception safety: _npu_in_scalar_load must reset in finally on error.
        def raising_upstream_load(_self_k, _name, _idx):
            raise RuntimeError("boom")

        with (
            mock.patch.object(TritonKernel, "load", raising_upstream_load),
            mock.patch.object(mod, "V", virtualized),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                kernel.load("in_ptr0", sympy.Integer(0))
        self.assertFalse(kernel._npu_in_scalar_load)

    def test_non_load_and_masked_or_copy_shape_keep_rank1_contract(self):
        if _needs_clean_subprocess():
            res = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            return
        import sympy
        from torch._inductor.codegen.triton import IndexingOptions, TritonKernel
        from torch.utils._ordered_set import OrderedSet
        from torch_npu._inductor.triton_experimental import config as ncfg

        # 1) Outside load() (_npu_in_scalar_load=False): direct indexing(0) keeps [1] / (1,).
        mod, kernel = self._make_kernel(range_numels=(512, 8), load_mask=None)
        upstream_opts = IndexingOptions(
            "tl.full([1, 1], 0, tl.int32)",
            OrderedSet(),
            "[1, 1]",
            False,
            sympy.Integer(0),
            expand_shape=(1, 1),
        )
        sizevars = SimpleNamespace(statically_known_equals=lambda expr, value: False)
        virtualized = SimpleNamespace(
            graph=SimpleNamespace(
                sizevars=sizevars,
                get_dtype=lambda _name: torch.float32,
            ),
            interpreter=SimpleNamespace(current_node=None),
            kernel=kernel,
        )
        with (
            mock.patch.object(TritonKernel, "indexing", return_value=upstream_opts),
            mock.patch.object(kernel, "filter_masks"),
            mock.patch.object(mod, "V", virtualized),
            ncfg.patch(codegen_linearize=True),
        ):
            direct_opts = kernel.indexing(sympy.Integer(0))
        self.assertEqual(direct_opts.expand_str, "[1]")
        self.assertEqual(direct_opts.expand_shape, (1,))
        self.assertEqual(direct_opts.index_str, "tl.full([1], 0, tl.int32)")

        # 2) Masked constant-index load (new_mask_vars non-empty after filter_masks)
        #    MUST preserve "[1]" / (1,) so upstream load() enters append_broadcast + tl.where.
        _, masked_kernel = self._make_kernel(
            range_numels=(512, 8), load_mask="tmp_mask"
        )
        masked_kernel._npu_in_scalar_load = True
        with (
            mock.patch.object(TritonKernel, "indexing", return_value=upstream_opts),
            mock.patch.object(masked_kernel, "filter_masks"),
            mock.patch.object(
                mod,
                "_masked_index_needs_nonnegative_clamp",
                lambda *_a, **_k: False,
            ),
            mock.patch.object(mod, "V", virtualized),
            ncfg.patch(codegen_linearize=True),
        ):
            masked_opts = masked_kernel.indexing(sympy.Integer(0), block_ptr=True)
        self.assertEqual(masked_opts.expand_str, "[1]")
        self.assertEqual(masked_opts.expand_shape, (1,))
        self.assertIn("tmp_mask", masked_opts.mask_vars)

        # 3) Explicit copy_shape inside load() must NOT be collapsed to 0-d.
        copy_upstream = IndexingOptions(
            "tl.full([XBLOCK, R0_BLOCK], 0, tl.int32)",
            OrderedSet(),
            "[XBLOCK, R0_BLOCK]",
            False,
            sympy.Integer(0),
            expand_shape=("XBLOCK", "R0_BLOCK"),
        )
        kernel._npu_in_scalar_load = True
        with (
            mock.patch.object(TritonKernel, "indexing", return_value=copy_upstream),
            mock.patch.object(kernel, "filter_masks"),
            mock.patch.object(mod, "V", virtualized),
            ncfg.patch(codegen_linearize=True),
        ):
            copy_opts = kernel.indexing(
                sympy.Integer(0), copy_shape=("XBLOCK", "R0_BLOCK")
            )
        self.assertEqual(copy_opts.expand_str, "[XBLOCK, R0_BLOCK]")
        self.assertEqual(copy_opts.expand_shape, ("XBLOCK", "R0_BLOCK"))


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(),
    "Requires NPU device for end-to-end Triton compilation",
)
class TestScalarLoadReductionBroadcastNPU(TestCase):
    """End-to-end NPU compile + runtime tests (upstream PyTorch unmodified)."""

    def _activate_backend(self):
        import torch_npu._inductor as npu_inductor
        from torch_npu.utils._dynamo import register_inductor_npu

        register_inductor_npu()
        self.assertEqual(npu_inductor._get_backend(), "triton_experimental")
        torch._dynamo.reset()

    def test_2d_reduction_and_runtime_shape_assert(self):
        if _needs_clean_subprocess():
            res = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            return
        from torch._inductor import config as inductor_config
        from torch._inductor.utils import run_and_get_code

        self._activate_backend()

        # 1) Forward 2D expand + sum reduction with runtime_triton_shape_assert=True
        def row_expand_sum(s, x):
            return s.expand(8, 512).sum(dim=1) + x.sum(dim=1)

        s = torch.tensor([2.25], device="npu", dtype=torch.float32)
        x = torch.randn(8, 512, device="npu", dtype=torch.float32)
        with inductor_config.patch({"test_configs.runtime_triton_shape_assert": True}):
            out, codes = run_and_get_code(
                torch.compile(row_expand_sum, fullgraph=True), s, x
            )
        torch.npu.synchronize()
        self.assertEqual(out, row_expand_sum(s, x), atol=1e-3, rtol=1e-3)
        joined = "\n".join(codes)
        self.assertIn("tl.broadcast_to(", joined)
        self.assertIsNone(
            re.search(
                r"(tmp\d+)\s*=\s*tl\.load\(in_ptr\d+\s*\+\s*\(0\)\)\s*\n"
                r"\s*tmp\d+\s*=\s*tl\.broadcast_to\(\1,\s*\[1\]\)",
                joined,
            )
        )

        # 2) Backward expand_sum (mirrors DDP bucket backward #6293)
        torch._dynamo.reset()

        def loss_fn(p, y):
            return (p * y).sum()

        p_ref = torch.tensor(
            [1.5], device="npu", dtype=torch.float32, requires_grad=True
        )
        y = torch.randn(512, 8, device="npu", dtype=torch.float32)
        loss_fn(p_ref, y).backward()

        p_act = p_ref.detach().clone().requires_grad_(True)
        loss = torch.compile(loss_fn, fullgraph=True)(p_act, y)
        loss.backward()
        torch.npu.synchronize()
        self.assertEqual(p_act.grad, p_ref.grad, atol=1e-3, rtol=1e-3)

        # 3) Non-contiguous strided view scalar load (stride=(2,))
        torch._dynamo.reset()
        base = torch.arange(8, device="npu", dtype=torch.float16) * 0.25 + 0.5
        v_ref = base[::2].detach().requires_grad_(True)
        self.assertEqual(v_ref.stride(), (2,))

        def noncontig_fn(v):
            return ((v[2:3].expand(8, 512)) * y.to(torch.float16).t()).sum()

        ref_loss = noncontig_fn(v_ref)
        ref_loss.backward()

        v_act = base[::2].detach().requires_grad_(True)
        self.assertEqual(v_act.stride(), (2,))
        act_loss = torch.compile(noncontig_fn, fullgraph=True)(v_act)
        act_loss.backward()
        torch.npu.synchronize()
        self.assertEqual(act_loss, ref_loss, atol=2e-3, rtol=2e-3)
        self.assertEqual(v_act.grad, v_ref.grad, atol=2e-3, rtol=2e-3)

    def test_derived_and_dtype_cast_multi_dim_reductions(self):
        if _needs_clean_subprocess():
            res = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
            return
        from torch._inductor import config as inductor_config

        self._activate_backend()

        # 1) int32 expand + sum(dim=1) (int32 -> int64 -> tl.int32 cast before broadcast)
        s_i32 = torch.tensor([3], device="npu", dtype=torch.int32)

        def fn_i32(t):
            return t.expand(8, 512).sum(dim=1)

        out_i32 = torch.compile(fn_i32, fullgraph=True)(s_i32)
        torch.npu.synchronize()
        self.assertEqual(out_i32, fn_i32(s_i32))

        # 2) bool expand + any(dim=1) (bool -> tl.int1 / tl.int32 cast before broadcast)
        def fn_bool(t):
            return t.expand(8, 512).any(dim=1)

        for val in (True, False):
            torch._dynamo.reset()
            s_bool = torch.tensor([val], device="npu", dtype=torch.bool)
            out_bool = torch.compile(fn_bool, fullgraph=True)(s_bool)
            torch.npu.synchronize()
            self.assertEqual(out_bool, fn_bool(s_bool))

        # 3) Derived scalar addition (s1 + s2).expand(8, 512).sum(dim=1) + x.sum(dim=1)
        for dt, tol in (
            (torch.float32, 1e-2),
            (torch.float16, 1e-1),
            (torch.bfloat16, 2e-1),
        ):
            torch._dynamo.reset()
            s1 = torch.tensor([1.25], device="npu", dtype=dt, requires_grad=True)
            s2 = torch.tensor([-0.5], device="npu", dtype=dt, requires_grad=True)
            x = torch.randn(8, 512, device="npu", dtype=dt)

            def add_expand_sum(a, b, mat):
                return (a + b).expand(8, 512).sum(dim=1) + mat.sum(dim=1)

            ref = add_expand_sum(s1, s2, x)
            ref_g1, ref_g2 = torch.autograd.grad(ref.sum(), (s1, s2))
            s1_c = s1.detach().clone().requires_grad_(True)
            s2_c = s2.detach().clone().requires_grad_(True)
            act = torch.compile(add_expand_sum, fullgraph=True)(s1_c, s2_c, x)
            act_g1, act_g2 = torch.autograd.grad(act.sum(), (s1_c, s2_c))
            torch.npu.synchronize()
            self.assertEqual(act, ref, atol=tol, rtol=tol)
            self.assertEqual(act_g1, ref_g1, atol=tol, rtol=tol)
            self.assertEqual(act_g2, ref_g2, atol=tol, rtol=tol)

        # 4) Explicit dtype cast fp16 -> fp32 before expand + 2D reduction
        torch._dynamo.reset()
        s_fp16 = torch.tensor([0.75], device="npu", dtype=torch.float16, requires_grad=True)
        x_fp32 = torch.randn(8, 512, device="npu", dtype=torch.float32)

        def cast_expand_sum(t, mat):
            return t.to(torch.float32).expand(8, 512).sum(dim=1) + mat.sum(dim=1)

        ref_cast = cast_expand_sum(s_fp16, x_fp32)
        (ref_cast_g,) = torch.autograd.grad(ref_cast.sum(), (s_fp16,))
        s_fp16_c = s_fp16.detach().clone().requires_grad_(True)
        act_cast = torch.compile(cast_expand_sum, fullgraph=True)(s_fp16_c, x_fp32)
        (act_cast_g,) = torch.autograd.grad(act_cast.sum(), (s_fp16_c,))
        torch.npu.synchronize()
        self.assertEqual(act_cast, ref_cast, atol=1e-2, rtol=1e-2)
        self.assertEqual(act_cast_g, ref_cast_g, atol=1e-2, rtol=1e-2)

        # 5) fp16 2D reduction under triton.codegen_upcast_to_fp32=False
        #    (exercises reduction-internal maybe_upcast before tl.broadcast_to)
        torch._dynamo.reset()
        s_no_up = torch.tensor([1.5], device="npu", dtype=torch.float16)

        def fn_no_up(t):
            return t.expand(8, 512).sum(dim=1)

        with inductor_config.patch({"triton.codegen_upcast_to_fp32": False}):
            out_no_up = torch.compile(fn_no_up, fullgraph=True)(s_no_up)
        torch.npu.synchronize()
        self.assertEqual(out_no_up, fn_no_up(s_no_up), atol=1e-1, rtol=1e-1)

        # 6) Direct store of expanded 1-element scalar tensor across 1D/2D/3D shapes
        for target_shape in ((1,), (512,), (8, 512), (4, 8, 512)):
            torch._dynamo.reset()
            s_st = torch.tensor([2.5], device="npu", dtype=torch.float32)

            def fn_st(t, shp=target_shape):
                return t.expand(shp).clone()

            out_st = torch.compile(fn_st, fullgraph=True)(s_st)
            torch.npu.synchronize()
            self.assertEqual(out_st, fn_st(s_st))


if __name__ == "__main__":
    run_tests()
