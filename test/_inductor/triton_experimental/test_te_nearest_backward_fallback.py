# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Owner(s): ["module: inductor"]
"""Scale-aware Triton lowering for nearest2d backward and explicit fallbacks for 1d/3d.

TE's ``disable_implicit_decomposition`` pops the forward nearest py_kernels, so
the grad graph carries the bare ``aten.upsample_nearest{1,2,3}d_backward`` op.

- 1d/3d have no upstream lowering, so they stay in ``EXPLICIT_FALLBACK_LIST``.
- 2d has a custom scale-aware Triton lowering (``npu_upsample_nearest2d_backward``)
  registered before ``_register_precision_fallbacks()`` so fp32/fp16/bf16 stay
  fusible in Triton while f64/i64/complex continue to route through the
  precision gate, and symbolic / oversized unroll windows delegate safely.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sympy
import torch
import torch.nn.functional as F
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental import config as te_config
from torch_npu._inductor.triton_experimental import (
    npu_triton_heuristics as te_heuristics,
)
from torch_npu._inductor.triton_experimental import lowering as te_lowering
from torch_npu._inductor.triton_experimental import lowering_fallback_list
from torch_npu._inductor.triton_experimental.codegen import triton as te_codegen
from torch_npu._inductor.triton_experimental.codegen import npu_header as te_npu_header
from torch_npu.utils import _dynamo as npu_dynamo

aten = torch.ops.aten

requires_npu = unittest.skipUnless(torch.npu.is_available(), "requires an NPU")


class TestTeNearestBackwardFallback(TestCase):
    def _compile_and_check_backward(
        self,
        fn,
        input_tensor,
        *extra_args,
        rtol=1e-2,
        atol=1e-3,
        expect_extern_2d=None,
    ):
        """Compile ``fn`` under triton_experimental strict mode, run backward with
        non-uniform grad_output, compare gradients with eager, and return
        generated code strings."""
        eager_input = input_tensor.detach().clone().requires_grad_(True)
        eager_out = fn(eager_input, *extra_args)
        grad_out = torch.randn_like(eager_out)
        eager_out.backward(grad_out)
        eager_grad = eager_input.grad.detach().clone()

        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            options={"npu_backend": "triton_experimental"},
        )
        compiled_input = input_tensor.detach().clone().requires_grad_(True)
        try:
            with (
                config.patch("force_disable_caches", True),
                config.patch("implicit_fallbacks", False),
            ):
                torch._dynamo.reset()

                def _run(x):
                    out = compiled(x, *extra_args)
                    out.backward(grad_out)
                    return x.grad

                _, codes = run_and_get_code(_run, compiled_input)
                loaded_backend = (
                    torch_npu.utils._dynamo._InductorNpuRegistry._loaded_backend
                )
                if loaded_backend != "triton_experimental":
                    raise AssertionError(
                        "triton_experimental backend did not take effect for this compile"
                    )
        finally:
            torch._dynamo.reset()

        torch.testing.assert_close(
            compiled_input.grad, eager_grad, rtol=rtol, atol=atol
        )
        self.assertEqual(compiled_input.grad.dtype, eager_grad.dtype)
        source = "\n".join(codes)
        non_comment_source = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("#")
        )
        if expect_extern_2d is False:
            self.assertNotIn(
                "aten.upsample_nearest2d_backward.default", non_comment_source
            )
            self.assertIn("triton_", non_comment_source)
        elif expect_extern_2d is True:
            self.assertIn(
                "aten.upsample_nearest2d_backward.default", non_comment_source
            )
        return source

    def test_nearest_backward_listed_for_explicit_fallback(self):
        for op in (
            aten.upsample_nearest1d_backward.default,
            aten.upsample_nearest3d_backward.default,
        ):
            self.assertIn(op, lowering_fallback_list.EXPLICIT_FALLBACK_LIST)
        self.assertNotIn(
            aten.upsample_nearest2d_backward.default,
            lowering_fallback_list.EXPLICIT_FALLBACK_LIST,
        )
        self.assertFalse(
            lowering_fallback_list.is_lowering_fallback(
                aten.upsample_nearest2d_backward.default
            )
        )

    def test_nearest2d_backward_precision_gate_and_lowering_contract(self):
        """2d is lowered in Triton for fp32/fp16/bf16 and precision-gated for f64/i64/complex."""
        op = aten.upsample_nearest2d_backward.default
        self.assertNotIn(op, lowering_fallback_list.EXPLICIT_FALLBACK_LIST)
        self.assertFalse(lowering_fallback_list.is_lowering_fallback(op))
        self.assertTrue(lowering_fallback_list.is_precision_fallback(op))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            self.assertNotIn(
                dtype, lowering_fallback_list.LOWERING_PRECISION_FALLBACK_DTYPES
            )
        for dtype in (torch.float64, torch.int64, torch.complex64):
            self.assertIn(
                dtype, lowering_fallback_list.LOWERING_PRECISION_FALLBACK_DTYPES
            )

    def test_nearest2d_backward_symbolic_and_large_window_delegate_safely(self):
        """Symbolic spatial sizes and oversized unroll windows delegate to fallback without guards."""
        sentinel = object()
        fake_fb = MagicMock(return_value=sentinel)

        # Case 1: symbolic spatial size (no guard_int crash on unbacked/symbolic dims)
        sym_h = sympy.Symbol("u0", integer=True, positive=True)
        x_sym = MagicMock()
        x_sym.get_size.return_value = [1, 3, sym_h, 8]
        x_sym.get_dtype.return_value = torch.float32
        with patch.object(te_lowering, "fallback_handler", return_value=fake_fb) as fh:
            rv = te_lowering.npu_upsample_nearest2d_backward(
                x_sym, [sym_h, 8], [1, 3, 4, 4], None, None
            )
        self.assertIs(rv, sentinel)
        fh.assert_called_once_with(
            aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
        )

        # Case 2: huge unroll window (9x9 = 81 > 64)
        fake_fb.reset_mock()
        x_big = MagicMock()
        x_big.get_size.return_value = [1, 3, 36, 36]
        x_big.get_dtype.return_value = torch.float32
        with patch.object(te_lowering, "fallback_handler", return_value=fake_fb) as fh:
            rv = te_lowering.npu_upsample_nearest2d_backward(
                x_big, [36, 36], [1, 3, 4, 4], 9.0, 9.0
            )
        self.assertIs(rv, sentinel)
        fh.assert_called_once_with(
            aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
        )

        # Case 3: exact float32 single-step domain boundary (<= 1 << 20 vs > 1 << 20)
        max_dim = te_lowering._NEAREST2D_BWD_MAX_F32_EXACT_DIM
        fake_fb.reset_mock()
        x_in_domain = MagicMock()
        x_in_domain.get_size.return_value = [1, 1, 1, max_dim]
        x_in_domain.get_dtype.return_value = torch.float32
        x_in_domain.get_device.return_value = torch.device("cpu")
        with (
            patch.object(te_lowering, "fallback_handler", return_value=fake_fb) as fh,
            patch.object(te_lowering.Pointwise, "create", return_value="pw_ok") as pw,
        ):
            rv = te_lowering.npu_upsample_nearest2d_backward(
                x_in_domain, [1, max_dim], [1, 1, 1, 616809], 1.0, 1.7
            )
        self.assertEqual(rv, "pw_ok")
        fh.assert_not_called()
        pw.assert_called_once()

        for gi_w, go_w in ((10_000_000, 17_000_000), (max_dim + 1, int((max_dim + 1) * 1.7))):
            fake_fb.reset_mock()
            x_ood = MagicMock()
            x_ood.get_size.return_value = [1, 1, 1, go_w]
            x_ood.get_dtype.return_value = torch.float32
            with patch.object(te_lowering, "fallback_handler", return_value=fake_fb) as fh:
                rv = te_lowering.npu_upsample_nearest2d_backward(
                    x_ood, [1, go_w], [1, 1, 1, gi_w], 1.0, 1.7
                )
            self.assertIs(rv, sentinel)
            fh.assert_called_once_with(
                aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
            )

    @requires_npu
    def test_upsample_nearest1d_backward_fallback(self):
        def fn(a):
            return F.interpolate(a, size=(16,), mode="nearest")

        self._compile_and_check_backward(fn, torch.randn(1, 3, 8, device="npu"))

    def test_upsample_nearest2d_backward_scale_explicit_axis_spec(self):
        """Explicit scale drives per-axis mapping; whole-size equality is identity."""
        spec = te_lowering._nearest2d_axis_spec
        self.assertEqual(spec(4, 8, 2.1)[0], "scale")
        self.assertEqual(spec(4, 8, 2.0)[0], "2x")
        self.assertEqual(spec(4, 8, None)[0], "2x")
        self.assertEqual(spec(4, 4, 1.24)[0], "scale")
        self.assertEqual(spec(4, 4, 1.24, all_axes_equal=True)[0], "id")
        self.assertEqual(spec(4, 4, 1.0)[0], "id")
        self.assertEqual(spec(4, 4, None)[0], "id")

    def test_explicit_power_of_two_scale_keeps_integer_fast_path(self):
        """An explicit scale that states exactly a power-of-2 size ratio maps
        identically to the derived ratio path, so it must reach the
        avg_pool2d fast path instead of the indirect gather kernel."""
        spec = te_lowering._nearest2d_axis_spec
        # fast_factor is spec[1]: taken for the explicit 4.0 on 32 -> 128,
        # exactly as for the same ratio with no explicit scale.
        self.assertEqual(spec(32, 128, 4.0)[1], 4)
        self.assertEqual(spec(32, 128, None)[1], 4)
        self.assertEqual(spec(8, 64, 8.0)[1], 8)
        # Mapping disagreements keep the general scale path: a non-integer
        # scale on an integral ratio, a scale that is not the ratio, and a
        # ratio that is not a power of two.
        self.assertIsNone(spec(4, 8, 2.1)[1])
        self.assertIsNone(spec(32, 128, 2.0)[1])
        self.assertIsNone(spec(32, 96, 3.0)[1])
        # Equal sizes with an explicit non-unit scale stay on the scale path
        # (ratio 1 is a power of two, but the mapping is not identity).
        self.assertIsNone(spec(4, 4, 1.24)[1])

    @requires_npu
    def test_upsample_nearest2d_backward_scale_factor_4_fast_path(self):
        """scale_factor=4.0 lowers through the integer fast path: correct
        gradients, no extern fallback, and no indirect-gather marker (the
        avg_pool2d kernel emits no indirect load)."""
        source = self._compile_and_check_backward(
            lambda x: F.interpolate(x, scale_factor=4.0, mode="nearest"),
            torch.randn(2, 64, 32, 32, device="npu"),
            expect_extern_2d=False,
        )
        self.assertNotIn("has_upsample_nearest2d_backward", source)

    @requires_npu
    def test_upsample_nearest2d_backward_half_scale_tile_align_boundary(self):
        """scale_factor=0.5 on (2, 3, 8, 8): x0 length equals ``tile_align``,
        the boundary where every aligned block width is the full axis. The
        alignment exemption must leave a narrower generated width so the kernel
        compiles at all (without it every candidate and the small-block sweep
        fail in TritonToLinalg)."""
        self._compile_and_check_backward(
            lambda x: F.interpolate(x, scale_factor=0.5, mode="nearest"),
            torch.randn(2, 3, 8, 8, device="npu"),
            expect_extern_2d=False,
        )

    @requires_npu
    def test_upsample_nearest2d_backward_scale_and_size_matrix(self):
        """Cover non-integer, asymmetric, downsampling, rounding, non-divisible, and 2x fast path."""
        cases = [
            ("scale_1.7_f32", torch.float32, (2, 3, 4, 4), {"scale_factor": 1.7}),
            ("scale_1.7_f16", torch.float16, (2, 3, 4, 4), {"scale_factor": 1.7}),
            ("scale_1.7_bf16", torch.bfloat16, (2, 3, 4, 4), {"scale_factor": 1.7}),
            ("scale_asym_f32", torch.float32, (2, 3, 4, 5), {"scale_factor": (1.7, 2.3)}),
            ("scale_0.6_f32", torch.float32, (2, 3, 7, 7), {"scale_factor": 0.6}),
            ("scale_1.2_f32", torch.float32, (2, 3, 5, 5), {"scale_factor": 1.2}),
            # Explicit non-integer scales whose size ratio hits the id/2x shape
            # (4->4, 4->8): eager maps with 1/scale, not the size-ratio fast path.
            ("scale_2.1_f32", torch.float32, (2, 8, 4, 4), {"scale_factor": 2.1}),
            ("scale_1.24_f32", torch.float32, (2, 8, 4, 4), {"scale_factor": 1.24}),
            ("scale_1.24_2.1_f32", torch.float32, (2, 8, 4, 4),
             {"scale_factor": (1.24, 2.1)}),
            ("size_7x7_f32", torch.float32, (2, 3, 4, 4), {"size": (7, 7)}),
            ("size_8x8_2x_f32", torch.float32, (2, 3, 4, 4), {"size": (8, 8)}),
            ("size_8x8_2x_bf16", torch.bfloat16, (2, 3, 4, 4), {"size": (8, 8)}),
        ]
        for name, dtype, shape, kwargs in cases:
            with self.subTest(case=name):
                def fn(a, _kw=kwargs):
                    return F.interpolate(a, mode="nearest", **_kw)

                rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (1e-2, 1e-2)
                self._compile_and_check_backward(
                    fn,
                    torch.randn(shape, dtype=dtype, device="npu"),
                    rtol=rtol,
                    atol=atol,
                    expect_extern_2d=False,
                )

    @requires_npu
    def test_upsample_nearest2d_backward_fuses_with_pointwise_mul(self):
        """Pointwise consumer mul + upsample_nearest2d_backward stays fused in Triton."""
        for name, dtype, kwargs, w_shape in (
            ("scale_1.7_f32", torch.float32, {"scale_factor": 1.7}, (2, 3, 6, 6)),
            ("scale_1.7_f16", torch.float16, {"scale_factor": 1.7}, (2, 3, 6, 6)),
            ("scale_1.7_bf16", torch.bfloat16, {"scale_factor": 1.7}, (2, 3, 6, 6)),
            ("size_2x_f32", torch.float32, {"size": (8, 8)}, (2, 3, 8, 8)),
            ("size_2x_bf16", torch.bfloat16, {"size": (8, 8)}, (2, 3, 8, 8)),
        ):
            with self.subTest(case=name):
                w = torch.randn(w_shape, dtype=dtype, device="npu")

                def fn(a, weight, _kw=kwargs):
                    return F.interpolate(a, mode="nearest", **_kw) * weight

                rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
                source = self._compile_and_check_backward(
                    fn,
                    torch.randn(2, 3, 4, 4, dtype=dtype, device="npu"),
                    w,
                    rtol=rtol,
                    atol=atol,
                    expect_extern_2d=False,
                )
                self.assertRegex(
                    source,
                    r"def triton_\w*fused\w*mul\w*upsample_nearest2d_backward\w*\(",
                )

    @requires_npu
    def test_upsample_nearest2d_backward_scale_1p7_64x64_fused_mul(self):
        """Large 4D non-integer scale fused with pointwise mul stays fused and accurate.

        Regression: all 9 indirect window loads must be reflected in num_load so
        the pointwise tiler accounts for live buffers (previously num_load=0
        left the UB estimate at one load and offered only oversized full-tile
        candidates, which hit the TritonToLinalg abort on Ascend950DT).
        """
        def fn(a):
            return F.interpolate(a, mode="nearest", scale_factor=1.7) * 1.5

        source = self._compile_and_check_backward(
            fn,
            torch.randn(2, 64, 64, 64, dtype=torch.float32, device="npu"),
            rtol=1e-5,
            atol=1e-5,
            expect_extern_2d=False,
        )
        self.assertRegex(
            source,
            r"def triton_\w*fused\w*mul\w*upsample_nearest2d_backward\w*\(",
        )
        meta_lines = [
            ln for ln in source.splitlines()
            if "'num_load'" in ln
            and "'has_upsample_nearest2d_backward': True" in ln
        ]
        self.assertTrue(meta_lines, "fused kernel inductor_meta not found in source")
        self.assertRegex(meta_lines[0], r"'num_load':\s*9\b")

    @requires_npu
    def test_upsample_nearest2d_backward_large_window_bounded(self):
        """Oversized scale window (>64) stays accurate via bounded fallback."""
        def fn(a):
            return F.interpolate(a, scale_factor=9.0, mode="nearest")

        self._compile_and_check_backward(
            fn,
            torch.randn(1, 2, 4, 4, dtype=torch.float32, device="npu"),
            rtol=1e-5,
            atol=1e-5,
            expect_extern_2d=True,
        )

    @requires_npu
    def test_upsample_nearest2d_backward_domain_boundary_nonuniform_grad(self):
        """Both sides of the float32 single-step exact domain (<= 1<<20 vs > 1<<20)
        match eager under non-uniform grad_output."""
        def fn(a):
            return F.interpolate(a, scale_factor=(1.0, 1.7), mode="nearest")

        # Inside exact domain (go_w = 111411 <= 1<<20): stays on fused Triton path.
        self._compile_and_check_backward(
            fn,
            torch.randn(1, 1, 1, 65536, dtype=torch.float32, device="npu"),
            rtol=1e-5,
            atol=1e-5,
            expect_extern_2d=False,
        )
        # Outside exact domain (go_w > 1<<20): delegates to exact native fallback.
        max_dim = te_lowering._NEAREST2D_BWD_MAX_F32_EXACT_DIM
        self._compile_and_check_backward(
            fn,
            torch.randn(1, 1, 1, max_dim + 1, dtype=torch.float32, device="npu"),
            rtol=1e-5,
            atol=1e-5,
            expect_extern_2d=True,
        )

    @requires_npu
    def test_upsample_nearest3d_backward_fallback(self):
        def fn(a):
            return F.interpolate(a, size=(4, 8, 8), mode="nearest")

        self._compile_and_check_backward(fn, torch.randn(1, 3, 2, 4, 4, device="npu"))


class _FulltileX0FilterHelpers:
    """Pure-logic fixture helpers shared by the fulltile-x0 admission tests.

    All checks here run without a device and without compile-time side
    effects; ``fulltile_x0_filter == True`` is pinned explicitly in every
    test so a future default flip cannot silently disable the coverage.
    Both Triton API generations (``IS_TRITON_36_PLUS`` False/True) run the
    same filter: the abort is present on 3.2.x and 3.6.0.post2 alike.
    """

    def _configs(self, *xblocks, num_stages=1, extra_options=None):
        out = []
        for xb in xblocks:
            cfg = te_heuristics.Config({"XBLOCK": xb}, num_warps=8, num_stages=num_stages)
            if extra_options is not None:
                cfg.extra_options = dict(extra_options)
            out.append(cfg)
        return out

    def _meta(self, x0_len, axis_count=2, **extra):
        axis_hints = [
            {
                "name": f"x{i}",
                "length": x0_len if i == 0 else 8,
                "divisor": 1,
                "seed": 1,
            }
            for i in range(axis_count)
        ]
        meta = {
            "axis_hints": axis_hints,
            "block_hints": {"XBLOCK_HINT": [x0_len, 8][:axis_count]},
        }
        meta.update(extra)
        return meta

    def _imeta(self, **extra):
        """inductor_meta with the TE-op marker on unless explicitly cleared."""
        im = {"has_upsample_nearest2d_backward": True}
        im.update(extra)
        return im

    def _default_gates(self):
        """Shared fixture gates: filter on; API generation pinned for determinism."""
        return (
            patch.object(te_heuristics, "IS_TRITON_36_PLUS", False),
            patch.object(te_config, "fulltile_x0_filter", True),
        )

    def _run_filter(self, configs, meta, inductor_meta=None, gates=None):
        if gates is None:
            gates = self._default_gates()
        with gates[0], gates[1]:
            return te_heuristics._drop_fulltile_x0_candidates(
                configs, meta, inductor_meta
            )


class TestFulltileX0CandidateFilter(_FulltileX0FilterHelpers, TestCase):
    """Pure-logic checks for the full-tile x0 candidate filter.

    The filter lives in ``cached_autotune`` (after tile-consistent
    replacement) and removes candidates that keep the whole innermost x axis
    resident in the block (``XBLOCK >=`` x0 length on a multi-node x chain)
    of kernels carrying the TE nearest2d-backward op. The codegen-stage
    ``has_upsample_nearest2d_backward`` marker gates the predicate: non-TE
    multi-node full-tile kernels compiled fine in the same probes, so the
    x-chain shape alone must not trigger a drop. Admission is contract-aware
    and shared by every compile entry point
    (:func:`te_heuristics._fulltile_x0_reject`): probed-dangerous candidates
    a caller contract pins (permute-gather, min_xblock floor, x0 length 1)
    are kept everywhere instead of being dropped.
    """

    def test_no_marker_keeps_ladder(self):
        # Evidence-backed scoping: a genuine non-TE two-node chain [16, 2]
        # compiled at full tile on triton-ascend 3.2.2 (candidates
        # [16, 24, 32], all >= x0 length 16). Without the TE-op marker the
        # filter must not drop anything, whatever the x-chain shape.
        cfgs = self._configs(16, 24, 32)
        self.assertEqual(
            self._run_filter(cfgs, self._meta(16), inductor_meta={}), cfgs
        )
        self.assertEqual(self._run_filter(cfgs, self._meta(16)), cfgs)

    def test_marker_false_keeps_ladder(self):
        cfgs = self._configs(4, 8)
        self.assertEqual(
            self._run_filter(
                cfgs, self._meta(4),
                inductor_meta={"has_upsample_nearest2d_backward": False},
            ),
            cfgs,
        )

    def test_filter_disabled_keeps_ladder(self):
        cfgs = self._configs(4, 8)
        gates = (
            patch.object(te_heuristics, "IS_TRITON_36_PLUS", False),
            patch.object(te_config, "fulltile_x0_filter", False),
        )
        self.assertEqual(
            self._run_filter(
                cfgs, self._meta(4), inductor_meta=self._imeta(), gates=gates
            ),
            cfgs,
        )

    def test_36plus_generation_also_filters_ladder(self):
        # Ascend950DT / triton-ascend 3.6.0.post2 still aborts in TritonToLinalg
        # on full-tile x0 for the TE 4D gather kernel, so the filter is not
        # exempted by API generation.
        cfgs = self._configs(4, 8)
        gates = (
            patch.object(te_heuristics, "IS_TRITON_36_PLUS", True),
            patch.object(te_config, "fulltile_x0_filter", True),
        )
        kept = self._run_filter(
            cfgs, self._meta(4), inductor_meta=self._imeta(), gates=gates
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [2])

    def test_combo_kernel_contract_keeps_ladder(self):
        # Combo dispatch derives tile offsets/counts from combo_xblock, so a
        # seed rebuild must never rewrite that config even when a combo member
        # carries the TE op.
        cfgs = self._configs(4, 8)
        self.assertEqual(
            self._run_filter(
                cfgs, self._meta(4), inductor_meta=self._imeta(te_combo_meta={})
            ),
            cfgs,
        )

    def test_default_gates_filter_applies(self):
        cfgs = self._configs(2, 4, 8)
        kept = self._run_filter(cfgs, self._meta(4), inductor_meta=self._imeta())
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [2])

    def test_single_node_chain_keeps_ladder(self):
        # Single-node TE kernels at full tile were not probed and stay
        # unfiltered.
        cfgs = self._configs(4, 8)
        self.assertEqual(
            self._run_filter(
                cfgs, self._meta(4, axis_count=1), inductor_meta=self._imeta()
            ),
            cfgs,
        )

    def test_undecidable_metadata_keeps_ladder(self):
        cfgs = self._configs(4, 8)
        self.assertEqual(
            self._run_filter(cfgs, {}, inductor_meta=self._imeta()), cfgs
        )
        self.assertEqual(
            self._run_filter(cfgs, self._meta(-1), inductor_meta=self._imeta()), cfgs
        )

    def test_empty_configs_untouched(self):
        self.assertEqual(
            self._run_filter([], self._meta(4), inductor_meta=self._imeta()), []
        )

    def test_permute_gather_contract_keeps_ladder(self):
        cfgs = self._configs(4, 8)
        meta = self._meta(4, npu_permute_gather=True)
        self.assertEqual(
            self._run_filter(cfgs, meta, inductor_meta=self._imeta()), cfgs
        )

    def test_min_xblock_conflict_keeps_ladder(self):
        # Seed (largest pow2 below x0=4 -> 2) would violate the pinned floor:
        # no legal intersection, so the caller's list must be kept as-is.
        cfgs = self._configs(4, 8)
        self.assertEqual(
            self._run_filter(
                cfgs, self._meta(4), inductor_meta=self._imeta(min_xblock=64)
            ),
            cfgs,
        )

    def test_min_xblock_satisfied_allows_seed(self):
        kept = self._run_filter(
            self._configs(4, 8),
            self._meta(4),
            inductor_meta=self._imeta(min_xblock=2),
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [2])

    def test_x0_len_one_keeps_ladder_no_seed(self):
        # XBLOCK=1 still satisfies the probed-danger predicate for a length-1
        # x0 axis, so no legal seed exists below the length; the caller's list
        # is kept rather than fixing an unproven-safe configuration here.
        cfgs = self._configs(1, 4)
        self.assertEqual(
            self._run_filter(cfgs, self._meta(1), inductor_meta=self._imeta()), cfgs
        )

    def test_partial_ladder_drops_fulltile_candidates(self):
        kept = self._run_filter(
            self._configs(2, 4, 8), self._meta(4), inductor_meta=self._imeta()
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [2])

    def test_seed_rebuilt_without_mutating_inputs(self):
        cfgs = self._configs(4, 8, num_stages=3, extra_options={"auto_blockify_size": 4})
        frozen = [dict(c.kwargs) for c in cfgs]
        kept = self._run_filter(cfgs, self._meta(4), inductor_meta=self._imeta())
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [2])
        self.assertEqual(len(kept), 1)
        seed = kept[0]
        # Not the input object, and the input objects are unmodified.
        self.assertIsNot(seed, cfgs[0])
        self.assertIsNot(seed, cfgs[1])
        for cfg, kw in zip(cfgs, frozen):
            self.assertEqual(cfg.kwargs, kw)
        # warps/stages/extra options ride along on the rebuilt seed.
        self.assertEqual(seed.num_warps, 8)
        self.assertEqual(seed.num_stages, 3)
        self.assertEqual(seed.extra_options, {"auto_blockify_size": 4})

    def test_safe_seed_is_largest_pow2_below_x0(self):
        kept = self._run_filter(
            self._configs(8, 16), self._meta(5), inductor_meta=self._imeta()
        )
        self.assertEqual(kept[0].kwargs["XBLOCK"], 4)

    def test_dangerous_predicate_single_point(self):
        with self._default_gates()[0], self._default_gates()[1]:
            dangerous = te_heuristics._fulltile_x0_dangerous
            self.assertTrue(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 4}), self._meta(4), self._imeta()
                )
            )
            self.assertTrue(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 1}), self._meta(1), self._imeta()
                )
            )
            self.assertFalse(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 2}), self._meta(4), self._imeta()
                )
            )
            self.assertFalse(
                dangerous(
                    te_heuristics.Config({"YBLOCK": 4}), self._meta(4), self._imeta()
                )
            )
            self.assertFalse(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 4}),
                    self._meta(4, axis_count=1),
                    self._imeta(),
                )
            )
            # Marker absent/false/combo: the x-chain shape alone never
            # reports danger.
            self.assertFalse(
                dangerous(te_heuristics.Config({"XBLOCK": 4}), self._meta(4), {})
            )
            self.assertFalse(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 4}),
                    self._meta(4),
                    {"has_upsample_nearest2d_backward": False},
                )
            )
            self.assertFalse(
                dangerous(
                    te_heuristics.Config({"XBLOCK": 4}),
                    self._meta(4),
                    self._imeta(te_combo_meta={}),
                )
            )
            # Gate off: nothing is reported dangerous.
            with patch.object(te_config, "fulltile_x0_filter", False):
                self.assertFalse(
                    dangerous(
                        te_heuristics.Config({"XBLOCK": 96}),
                        self._meta(4),
                        self._imeta(),
                    )
                )

    # ------------------------------------------------------------------
    # Shared contract-aware admission (unit level)
    # ------------------------------------------------------------------

    def test_admission_rejects_non_contract_dangerous(self):
        with self._default_gates()[0], self._default_gates()[1]:
            self.assertTrue(
                te_heuristics._fulltile_x0_reject(
                    te_heuristics.Config({"XBLOCK": 4}),
                    self._meta(4),
                    self._imeta(),
                    te_heuristics.HeuristicType.POINTWISE,
                )
            )

    def test_admission_host_gate_pointwise_only(self):
        # This XBLOCK filter applies to POINTWISE hosts only: a permute+sum
        # consumer keeps the TE op in its own pointwise kernel, while a
        # full-tensor sum fuses the new lowering into a REDUCTION kernel at
        # XBLOCK=1 where large R0_BLOCK candidates may fail to compile and
        # smaller R0_BLOCK candidates recover. Non-pointwise hosts therefore
        # keep their candidate sets untouched by this filter. The untagged
        # direct call (diagnostics / pure-logic tests) applies the predicate
        # regardless of host.
        with self._default_gates()[0], self._default_gates()[1]:
            reject = te_heuristics._fulltile_x0_reject
            cfg = te_heuristics.Config({"XBLOCK": 4})
            meta = self._meta(4)
            im = self._imeta()
            self.assertFalse(
                reject(cfg, meta, im, te_heuristics.HeuristicType.REDUCTION)
            )
            self.assertFalse(
                reject(cfg, meta, im, te_heuristics.HeuristicType.PERSISTENT_REDUCTION)
            )
            self.assertTrue(reject(cfg, meta, im, None))

    def test_admission_contract_permute_gather(self):
        with self._default_gates()[0], self._default_gates()[1]:
            cfg = te_heuristics.Config({"XBLOCK": 4})
            meta = self._meta(4, npu_permute_gather=True)
            im = self._imeta()
            self.assertTrue(te_heuristics._fulltile_x0_contract_keeps(cfg, meta, im))
            self.assertFalse(
                te_heuristics._fulltile_x0_reject(
                    cfg, meta, im, te_heuristics.HeuristicType.POINTWISE
                )
            )

    def test_admission_contract_x0_len_one(self):
        with self._default_gates()[0], self._default_gates()[1]:
            cfg = te_heuristics.Config({"XBLOCK": 1})
            meta = self._meta(1)
            im = self._imeta()
            self.assertTrue(te_heuristics._fulltile_x0_contract_keeps(cfg, meta, im))
            self.assertFalse(
                te_heuristics._fulltile_x0_reject(
                    cfg, meta, im, te_heuristics.HeuristicType.POINTWISE
                )
            )

    def test_admission_contract_min_xblock_floor(self):
        with self._default_gates()[0], self._default_gates()[1]:
            cfg = te_heuristics.Config({"XBLOCK": 4})
            meta = self._meta(4)
            # Seed (largest pow2 below x0=4 -> 2) violates the pinned floor:
            # no legal replacement exists, the contract wins over the filter.
            im_hi = self._imeta(min_xblock=64)
            self.assertTrue(te_heuristics._fulltile_x0_contract_keeps(cfg, meta, im_hi))
            self.assertFalse(
                te_heuristics._fulltile_x0_reject(
                    cfg, meta, im_hi, te_heuristics.HeuristicType.POINTWISE
                )
            )
            # Seed satisfies the floor: no contract, the candidate is rejected.
            im_lo = self._imeta(min_xblock=2)
            self.assertFalse(te_heuristics._fulltile_x0_contract_keeps(cfg, meta, im_lo))
            self.assertTrue(
                te_heuristics._fulltile_x0_reject(
                    cfg, meta, im_lo, te_heuristics.HeuristicType.POINTWISE
                )
            )

    def test_admission_accepts_safe_candidate(self):
        with self._default_gates()[0], self._default_gates()[1]:
            self.assertFalse(
                te_heuristics._fulltile_x0_reject(
                    te_heuristics.Config({"XBLOCK": 2}),
                    self._meta(4),
                    self._imeta(),
                    te_heuristics.HeuristicType.POINTWISE,
                )
            )


class TestFulltileX0AdmissionEntryPoints(_FulltileX0FilterHelpers, TestCase):
    """Entry-point wiring for the shared fulltile-x0 admission.

    The candidate-list filter is covered by TestFulltileX0CandidateFilter.
    These checks pin the same admission decision at the remaining compile
    entry points: the two autotune-cache winner read-backs (the
    ``cached_autotune`` snapshot restore and the ``recheck_autotune_cache``
    static restore), the compile-failure small-block sweep (which must also
    honor the codegen ``min_xblock`` floor -- it used to produce
    floor-violating tiles) and the ``_precompile_config`` choke point that
    coordinate-descent neighbours share with every other compile path. All
    stubs run without a device and never reach real compilation.
    """

    def _stub_tuner(self, **attrs):
        stub = object.__new__(te_heuristics.NPUCachingAutotuner)
        for name, value in attrs.items():
            setattr(stub, name, value)
        return stub

    # --- compile-failure small-block sweep -----------------------------

    def _run_sweep(self, stub):
        recorded = []

        def _fake_precompile(cfg):
            recorded.append(cfg)
            return MagicMock()

        stub._precompile_config = _fake_precompile
        with self._default_gates()[0], self._default_gates()[1]:
            return stub._compile_small_block_fallback(), recorded

    def _sweep_stub(self, meta, inductor_meta, size_hints=None):
        return self._stub_tuner(
            configs=[te_heuristics.Config({"XBLOCK": 64}, num_warps=8, num_stages=1)],
            triton_meta=meta,
            inductor_meta=inductor_meta,
            size_hints=size_hints,
            heuristic_type=te_heuristics.HeuristicType.POINTWISE,
        )

    def test_sweep_honors_min_xblock_floor(self):
        # Regression for the observed MIN_FLOOR_SWEEP state: with
        # min_xblock=64 and size_hints capping the sweep at [1, 2], every
        # swept tile violated the pinned floor while the initial list kept
        # XBLOCK=64. The sweep must not produce floor-violating configs; an
        # empty sweep keeps the original compile-failure semantics.
        stub = self._sweep_stub(
            self._meta(8), self._imeta(min_xblock=64), size_hints={"x": 2}
        )
        (results, last_exc), recorded = self._run_sweep(stub)
        self.assertEqual((results, last_exc, recorded), ([], None, []))

    def test_sweep_drops_dangerous_candidates(self):
        stub = self._sweep_stub(self._meta(4), self._imeta())
        (results, _), recorded = self._run_sweep(stub)
        self.assertEqual([c.kwargs["XBLOCK"] for c in recorded], [1, 2])
        self.assertEqual(len(results), 2)

    def test_sweep_contract_keeps_floor_honoring_candidates(self):
        # min_xblock=64 with x0 length 4: no legal replacement below the
        # floor exists, so the admission keeps the floor-honoring dangerous
        # candidates (the caller's contract wins over the filter) -- the
        # same decision the candidate list makes.
        stub = self._sweep_stub(self._meta(4), self._imeta(min_xblock=64))
        (results, _), recorded = self._run_sweep(stub)
        self.assertEqual(
            [c.kwargs["XBLOCK"] for c in recorded],
            [64, 128, 256, 512, 1024, 2048, 4096],
        )
        self.assertEqual(len(results), 7)

    def test_sweep_permute_gather_disabled(self):
        # The gather rewrite is validated against exactly one pinned tile;
        # sweeping around the pin must not start.
        stub = self._sweep_stub(self._meta(4, npu_permute_gather=True), self._imeta())
        (results, last_exc), recorded = self._run_sweep(stub)
        self.assertEqual((results, last_exc, recorded), ([], None, []))

    def test_sweep_non_te_negative_control(self):
        # Without the TE marker the sweep is untouched: nothing is dropped.
        stub = self._sweep_stub({}, {})
        (results, _), recorded = self._run_sweep(stub)
        self.assertEqual(
            [c.kwargs["XBLOCK"] for c in recorded],
            [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        )
        self.assertEqual(len(results), 13)

    # --- _precompile_config choke point (coordinate-descent neighbours) -

    def test_precompile_config_choke_point_refuses_non_contract(self):
        # Coordinate-descent neighbours (seed 2 -> neighbours 4 and 1) reach
        # _precompile_config without passing the candidate-list filters. The
        # choke point must refuse a probed-dangerous non-contract candidate
        # before any compile work; upstream's coordesc benchmark wrapper
        # catches the exception and skips the neighbour.
        stub = self._sweep_stub(self._meta(4), self._imeta())
        with self._default_gates()[0], self._default_gates()[1]:
            with self.assertRaises(te_heuristics._FulltileX0CandidateRejected):
                stub._precompile_config(te_heuristics.Config({"XBLOCK": 4}))

    # --- autotune-cache winner read-back (cached_autotune) --------------

    def _run_cached_autotune_readback(self, meta, inductor_meta, winner):
        """Drive cached_autotune to the winner read-back with the tuner
        constructor stubbed out; return the config list it was built with."""
        recorded = {}

        class _CtorCalled(Exception):
            pass

        def _fake_ctor(fn, **kwargs):
            recorded["configs"] = kwargs["configs"]
            raise _CtorCalled

        def _fake_kernel(XBLOCK=1):
            pass

        fake_fn = MagicMock(fn=_fake_kernel)
        gates = self._default_gates()
        with gates[0], gates[1], patch.object(
            te_heuristics, "_add_tile_consistent_config",
            lambda sh, cs, fn_, ht, im: list(cs),
        ), patch.object(
            te_heuristics, "_create_npu_autotune_cache",
            lambda cs, fn_, im, ht: MagicMock(),
        ), patch.object(
            te_heuristics, "_read_npu_autotune_cache",
            lambda cache, im, cs: winner,
        ), patch.object(
            te_heuristics, "NPUCachingAutotuner", _fake_ctor
        ):
            with self.assertRaises(_CtorCalled):
                te_heuristics.cached_autotune(
                    {"x": 4},
                    [te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1)],
                    triton_meta=meta,
                    heuristic_type=te_heuristics.HeuristicType.POINTWISE,
                    filename="fake.json",
                    inductor_meta=dict(inductor_meta),
                )(fake_fn)
        return recorded["configs"]

    def test_cached_autotune_readback_drops_non_contract_winner(self):
        # A cached winner outside the admitted set (e.g. a dynamic
        # small-block fallback winner from an earlier run) is dropped and
        # normal tuning proceeds over the filtered list.
        winner = te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)
        configs = self._run_cached_autotune_readback(self._meta(4), self._imeta(), winner)
        self.assertEqual([c.kwargs["XBLOCK"] for c in configs], [2])

    def test_cached_autotune_readback_admitted_winner_narrows(self):
        # Positive control: an admitted winner still narrows the list.
        winner = te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1)
        configs = self._run_cached_autotune_readback(self._meta(4), self._imeta(), winner)
        self.assertIs(configs[0], winner)
        self.assertEqual(len(configs), 1)

    def test_cached_autotune_readback_permute_gather_winner_kept(self):
        winner = te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)
        configs = self._run_cached_autotune_readback(
            self._meta(4, npu_permute_gather=True), self._imeta(), winner
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in configs], [4])

    # --- autotune-cache winner read-back (recheck_autotune_cache) -------

    def _run_recheck(self, meta, inductor_meta, winner, include_triton_meta=True):
        attrs = dict(
            _npu_autotune_configs=[
                te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1),
                te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1),
            ],
            inductor_meta=dict(inductor_meta),
            heuristic_type=te_heuristics.HeuristicType.POINTWISE,
            _npu_cache_relative_filename="fake.json",
            save_cache_hook=None,
            autotune_cache_info={"autotune_cache_state": "miss"},
            compile_results=[
                MagicMock(
                    config=te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1)
                ),
                MagicMock(
                    config=te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)
                ),
            ],
        )
        if include_triton_meta:
            attrs["triton_meta"] = meta
        stub = self._stub_tuner(**attrs)
        stub.is_statically_launchable = lambda: True
        gates = self._default_gates()
        with gates[0], gates[1], patch.object(
            te_heuristics, "_npu_autotune_cache_enabled", lambda im, ht: True
        ), patch.object(
            te_heuristics, "_create_npu_autotune_cache",
            lambda cs, fn_, im, ht: MagicMock(),
        ), patch.object(
            te_heuristics, "_read_npu_autotune_cache", lambda cache, im, cs: winner
        ):
            stub.recheck_autotune_cache(lambda: MagicMock(filename="fake.json"))
        return stub

    def test_recheck_drops_non_contract_dangerous_winner(self):
        winner = te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)
        stub = self._run_recheck(self._meta(4), self._imeta(), winner)
        # Winner dropped: no narrowing, state stays on the initial "miss".
        self.assertEqual(stub.autotune_cache_info["autotune_cache_state"], "miss")
        self.assertEqual(len(stub.compile_results), 2)

    def test_recheck_admitted_winner_narrows(self):
        winner = te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1)
        stub = self._run_recheck(self._meta(4), self._imeta(), winner)
        self.assertEqual(stub.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertEqual(
            [r.config.kwargs["XBLOCK"] for r in stub.compile_results], [2]
        )

    def test_recheck_permute_gather_winner_kept(self):
        # The permute-gather pin must get the same keep decision at the
        # single-point read-back that the list guard gives the pinned config.
        winner = te_heuristics.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)
        stub = self._run_recheck(
            self._meta(4, npu_permute_gather=True), self._imeta(), winner
        )
        self.assertEqual(stub.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertEqual(
            [r.config.kwargs["XBLOCK"] for r in stub.compile_results], [4]
        )

    def test_recheck_without_triton_meta_treats_metadata_as_undecidable(self):
        # Fixtures that bypass __init__ may lack triton_meta; the read-back
        # must not raise AttributeError and must conservatively admit the
        # cached winner (undecidable metadata is not dangerous).
        winner = te_heuristics.Config({"XBLOCK": 2}, num_warps=8, num_stages=1)
        stub = self._run_recheck(
            None, self._imeta(), winner, include_triton_meta=False
        )
        self.assertEqual(stub.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertEqual(
            [r.config.kwargs["XBLOCK"] for r in stub.compile_results], [2]
        )


def _schedule_with_origin(target):
    """Minimal scheduler-node schedule whose single output buffer carries one
    FX origin with ``target`` (the shape both the marker scan and the codegen
    alignment exemption read)."""
    ir_buf = MagicMock()
    ir_buf.get_origins.return_value = (SimpleNamespace(target=target),)
    entry = MagicMock()
    entry.get_outputs.return_value = [SimpleNamespace(node=ir_buf)]
    return [entry]


class TestUpsample2dBackwardMarker(TestCase):
    """The fulltile-x0 marker needs both the schedule origin and an emitted
    indirect load.

    The exact-ratio backward path lowers to ``avg_pool2d``: its kernel keeps
    the ``aten.upsample_nearest2d_backward.default`` FX origin but emits no
    indirect load, while every probed compiler abort carried gather
    addressing. Marking such a kernel clamped its candidate ladder (measured
    2.68x device regression on the 2x bf16 fused upsample path).
    """

    def _schedule(self, target):
        return _schedule_with_origin(target)

    def test_marker_requires_both_origin_and_indirect_load(self):
        marker = te_codegen._npu_upsample_nearest2d_backward_marker
        schedule = self._schedule(aten.upsample_nearest2d_backward.default)
        self.assertTrue(marker(1, schedule))
        # Same schedule, no indirect load emitted (avg_pool2d fast path).
        self.assertFalse(marker(0, schedule))
        # Indirect loads on a kernel without the op are not marked either.
        self.assertFalse(marker(4, self._schedule(aten.index.Tensor)))
        # Unreadable / absent schedule stays unmarked.
        self.assertFalse(marker(4, None))

    def test_schedule_scan_is_the_op_half_only(self):
        scan = te_codegen._npu_schedule_has_upsample_nearest2d_backward
        self.assertTrue(scan(self._schedule(aten.upsample_nearest2d_backward.default)))
        self.assertFalse(scan(self._schedule(aten.upsample_nearest1d_backward.default)))


class TestFulltileX0TileAlignment(_FulltileX0FilterHelpers, TestCase):
    """The admission predicate reads the tile width the kernel is generated
    with, i.e. after ``tile_align`` rounding of the innermost stride-1 axis.

    Device evidence for the gap this covers: ``scale_factor=0.5`` on
    ``(2, 3, 8, 8)`` has ``x0_len == 8`` with ``tile_align == 8``, so the
    candidates 4/2/1 all generate ``real_block_x0 == 8`` -- the raw
    ``XBLOCK < x0_len`` test called them safe and the synthesized seed was
    full-tile all the same.
    """

    def _dangerous(self, xblock, meta, imeta):
        with self._default_gates()[0], self._default_gates()[1]:
            return te_heuristics._fulltile_x0_dangerous(
                te_heuristics.Config({"XBLOCK": xblock}), meta, imeta
            )

    def test_alignment_rounds_small_block_back_to_full_tile(self):
        meta, imeta = self._meta(8), self._imeta()
        for xblock in (1, 2, 4, 8, 144):
            self.assertTrue(self._dangerous(xblock, meta, imeta), xblock)
        with self._default_gates()[0], self._default_gates()[1]:
            # No legal replacement exists, so the contract keeps the list and
            # no seed below the aligned full tile is synthesized.
            self.assertTrue(
                te_heuristics._fulltile_x0_contract_keeps(
                    te_heuristics.Config({"XBLOCK": 4}), meta, imeta
                )
            )
        cfgs = self._configs(144, 288, 384)
        self.assertEqual(self._run_filter(cfgs, meta, inductor_meta=imeta), cfgs)

    def test_sub_block_axis_is_not_aligned(self):
        # codegen skips alignment for an axis shorter than one aligned block,
        # so the raw comparison is the generated width there.
        meta, imeta = self._meta(4), self._imeta()
        self.assertFalse(self._dangerous(2, meta, imeta))
        self.assertTrue(self._dangerous(4, meta, imeta))

    def test_alignment_disabled_by_backend_config(self):
        meta = self._meta(8)
        imeta = self._imeta(npu_backend_config={"tile_align": 1})
        self.assertFalse(self._dangerous(4, meta, imeta))
        kept = self._run_filter(
            self._configs(144, 288), meta, inductor_meta=imeta
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [4])

    def test_strided_x0_axis_is_not_aligned(self):
        # Alignment applies to the innermost stride-1 axis only.
        meta = self._meta(8)
        meta["axis_hints"][0]["divisor"] = 2
        self.assertFalse(self._dangerous(4, meta, self._imeta()))

    def test_aligned_seed_stays_below_x0_length(self):
        # x0_len 64 with tile_align 8: the seed must be an aligned width
        # strictly below 64.
        kept = self._run_filter(
            self._configs(64, 128), self._meta(64), inductor_meta=self._imeta()
        )
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [32])

    def test_recorded_alignment_overrides_the_derivation(self):
        # codegen publishes the alignment it actually applied; the predicate
        # consumes that fact instead of re-deriving the header's rules.
        meta = self._meta(8)
        meta["axis_hints"][0]["align"] = 1
        imeta = self._imeta()
        self.assertFalse(self._dangerous(4, meta, imeta))
        self.assertTrue(self._dangerous(8, meta, imeta))
        kept = self._run_filter(self._configs(8, 16), meta, inductor_meta=imeta)
        self.assertEqual([c.kwargs["XBLOCK"] for c in kept], [4])

    def test_recorded_alignment_wins_over_the_runtime_config(self):
        # An exempt kernel records align 1 while config.tile_align stays 8, and
        # a non-exempt kernel records 8 while a probe lowers the config: the
        # generated width is what codegen recorded, either way.
        meta_exempt = self._meta(8)
        meta_exempt["axis_hints"][0]["align"] = 1
        self.assertFalse(self._dangerous(4, meta_exempt, self._imeta()))

        meta_aligned = self._meta(8)
        meta_aligned["axis_hints"][0]["align"] = 8
        imeta = self._imeta(npu_backend_config={"tile_align": 1})
        self.assertTrue(self._dangerous(4, meta_aligned, imeta))

    def test_invalid_recorded_alignment_falls_back_to_the_derivation(self):
        # Older metadata (an AutotuneCache entry from a build without the fact)
        # and malformed values keep the conservative derivation in charge.
        for bad in (-1, 0, None, True, "8", 8.0):
            meta = self._meta(8)
            meta["axis_hints"][0]["align"] = bad
            self.assertTrue(self._dangerous(4, meta, self._imeta()), bad)


class TestAxisAlignExemption(TestCase):
    """codegen side of the same boundary: which axis keeps its tile alignment.

    ``_npu_skip_axis_align`` is the only place that decides it, and the value it
    yields is published per axis so the autotune predicate above reads a fact.
    """

    def test_sub_block_axis_is_always_skipped(self):
        self.assertTrue(te_npu_header._npu_skip_axis_align(4, 8, False))
        self.assertTrue(te_npu_header._npu_skip_axis_align(4, 8, True))

    def test_boundary_length_is_skipped_only_when_exempt(self):
        self.assertFalse(te_npu_header._npu_skip_axis_align(8, 8, False))
        self.assertTrue(te_npu_header._npu_skip_axis_align(8, 8, True))

    def test_axis_above_the_boundary_keeps_alignment(self):
        # A width below the axis exists there, so the filter needs no exemption.
        self.assertFalse(te_npu_header._npu_skip_axis_align(16, 8, True))
        self.assertFalse(te_npu_header._npu_skip_axis_align(64, 8, True))

    def test_dynamic_length_keeps_alignment(self):
        length = sympy.Symbol("s0", positive=True, integer=True)
        self.assertFalse(te_npu_header._npu_skip_axis_align(length, 8, True))
        self.assertFalse(te_npu_header._npu_skip_axis_align(length, 8, False))

    def test_exemption_follows_the_schedule_origin(self):
        op = aten.upsample_nearest2d_backward.default
        marked = SimpleNamespace(
            features=SimpleNamespace(node_schedule=_schedule_with_origin(op))
        )
        plain = SimpleNamespace(
            features=SimpleNamespace(
                node_schedule=_schedule_with_origin(aten.mul.Tensor)
            )
        )
        self.assertTrue(te_npu_header._npu_axis_align_exempt(marked))
        self.assertFalse(te_npu_header._npu_axis_align_exempt(plain))
        self.assertFalse(te_npu_header._npu_axis_align_exempt(SimpleNamespace()))


class TestTeRegistrationArming(TestCase):
    """TE activation is armed at the first use of a wrapper, not in its
    constructor: constructing an unused wrapper must not switch the global
    backend or pop the forward nearest ``py_kernels``."""

    def test_pending_wrapper_is_armed_once(self):
        wrapper = SimpleNamespace(_npu_te_registration_pending=True)
        calls = []
        with patch.object(
            npu_dynamo, "register_inductor_npu", lambda: calls.append(1)
        ):
            npu_dynamo._npu_arm_te_registration(wrapper)
            npu_dynamo._npu_arm_te_registration(wrapper)
        self.assertEqual(len(calls), 1)
        self.assertFalse(wrapper._npu_te_registration_pending)

    def test_wrapper_without_pending_flag_is_not_armed(self):
        calls = []
        with patch.object(
            npu_dynamo, "register_inductor_npu", lambda: calls.append(1)
        ):
            npu_dynamo._npu_arm_te_registration(SimpleNamespace())
            npu_dynamo._npu_arm_te_registration(
                SimpleNamespace(_npu_te_registration_pending=False)
            )
        self.assertEqual(calls, [])

    def test_callback_chain_resolves_the_compile_wrapper(self):
        from torch import _TorchCompileInductorWrapper

        wrapper = _TorchCompileInductorWrapper.__new__(_TorchCompileInductorWrapper)
        callback = SimpleNamespace(
            _torchdynamo_orig_backend=SimpleNamespace(
                _torchdynamo_orig_backend=SimpleNamespace(
                    _torchdynamo_orig_backend=wrapper
                )
            )
        )
        self.assertIs(npu_dynamo._npu_resolve_compile_wrapper(callback), wrapper)
        # A chain that does not end in an inductor wrapper (eager / custom
        # backend) resolves to None instead of arming anything.
        self.assertIsNone(
            npu_dynamo._npu_resolve_compile_wrapper(
                SimpleNamespace(_torchdynamo_orig_backend=SimpleNamespace())
            )
        )

    def test_constructed_wrapper_defers_its_own_registration(self):
        """The TE branch of the wrapper constructor marks the wrapper pending
        instead of registering.

        Scope, measured on A5 (torch 2.16): this does NOT keep the process
        free of TE registration at construction time. Upstream's
        ``_TorchCompileInductorWrapper.__init__`` calls ``apply_options`` ->
        ``init_backend_registration()``, which invokes torch_npu's
        ``_inductor_backend_init`` hook under the wrapper's backend env scope
        and loads the backend there -- on upstream/master and on the
        installed wheel alike, i.e. independently of this lowering work.
        What this branch guarantees is only that the TE path adds no second,
        earlier registration of its own, and that the registrar is armed
        before the first trace on torch lines without that upstream hook.
        """
        wrapper = SimpleNamespace()
        calls = []
        with patch.object(
            npu_dynamo, "register_inductor_npu", lambda: calls.append(1)
        ):
            npu_dynamo._npu_mark_te_registration_pending(wrapper)
            self.assertTrue(wrapper._npu_te_registration_pending)
            self.assertEqual(calls, [])
            # Marking twice stays one pending registration.
            npu_dynamo._npu_mark_te_registration_pending(wrapper)
            npu_dynamo._npu_arm_te_registration(wrapper)
            npu_dynamo._npu_arm_te_registration(wrapper)
        self.assertEqual(len(calls), 1)
        self.assertFalse(wrapper._npu_te_registration_pending)


if __name__ == "__main__":
    run_tests()
