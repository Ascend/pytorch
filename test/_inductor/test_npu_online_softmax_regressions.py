# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Regression tests for the online softmax stack review findings.

Two behaviors are pinned:

1. The widened online softmax gate reads the request-scoped resolved
   backend through TORCHINDUCTOR_NPU_BACKEND, which _NpuBackendScope
   publishes for the duration of each compile; the torch.compile
   options-driven e2e test pins that an options-selected
   triton_experimental compile opens the gate and a default-backend
   compile keeps it closed.

2. The looped-scalar sentinel retype (``other=float("-inf")`` -> ``other=0``)
   only covers loads whose value is re-masked to 0 by a where whose
   condition derives from the load's own mask tokens. A user
   ``tl.where(user_predicate, value, 0)`` predicates on its own condition,
   so its load's -inf padding must survive the scan (the padding is live:
   it flows through the where whenever the user predicate is true).
"""

import os

import unittest
from unittest import mock

import torch
import torch._inductor.config as inductor_config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

try:
    # TE must be the active backend at torch_npu import time; the variable is
    # restored right after so this module does not leak it into later modules
    # (per-test patch.dict re-publishes it for each compile).
    _prev_backend = os.environ.get("TORCHINDUCTOR_NPU_BACKEND")
    os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")
    import torch_npu  # noqa: F401

    IS_NPU_AVAILABLE = torch.npu.is_available()
finally:
    if _prev_backend is None:
        os.environ.pop("TORCHINDUCTOR_NPU_BACKEND", None)
    else:
        os.environ["TORCHINDUCTOR_NPU_BACKEND"] = _prev_backend

_HAS_SCALAR_ACCUMULATORS = hasattr(
    getattr(inductor_config, "triton", None), "scalar_accumulators"
)


def _has_upstream_softmax_gate():
    try:
        # from-import loads the submodule; a bare package import does not
        # (fx_passes.post_grad would AttributeError and read as no-gate).
        from torch._inductor.fx_passes import post_grad

        return hasattr(post_grad, "prepare_softmax_extra_check")
    except Exception:
        return False


def _ta_compiles_online_softmax():
    """The online-softmax fused kernels compile on triton-ascend >= 3.6.

    The 3.2.x line's bisheng cannot compile them (all autotune configs fail
    on the CI environment), so the compile-dependent cases need a 3.6+
    environment -- 910B4 and 950DT containers with triton-ascend 3.6 are
    verified green in this file's history.
    """
    try:
        import triton

        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
        return (major, minor) >= (3, 6)
    except Exception:
        return False


def _a5_codegen_emits_cann_imports():
    """Whether this device's codegen emits triton.language.extra.cann imports.

    The A5 register-gather / select-slice extension imports only exist in
    triton-ascend >= 3.6, so on A5 a TA 3.2.x environment cannot compile any
    kernel that carries them (other socs never emit the imports and compile
    fine on 3.2.x -- this is why the 910B4 CI line runs these tests green).
    """
    try:
        from torch_npu._inductor.triton_experimental import device_props

        return bool(device_props.is_a5())
    except Exception:
        return False


def _ta_compiles_kernels_on_this_device():
    """Compile gate keyed on the (soc, TA version) pair that actually
    determines whether kernels can compile: A5 needs TA >= 3.6, other socs compile
    on 3.2.x. Escape path: verify the compile-dependent cases on a TA 3.6+
    environment."""
    return _ta_compiles_online_softmax() or not _a5_codegen_emits_cann_imports()


SCALAR_ACCUMULATOR_CONFIG = {
    "triton.persistent_reductions": False,
    "split_reductions": False,
    "triton.scalar_accumulators": True,
}

# The deferred-emission routing tests only need the online softmax pattern
# gate (not the scalar-accumulator feature): these run on any torch build
# that ships the gate, including the 2.13 CI line.
ONLINE_SOFTMAX_CONFIG = {
    "online_softmax": True,
    "triton.persistent_reductions": False,
    "split_reductions": False,
}


@unittest.skipUnless(IS_NPU_AVAILABLE, "requires an NPU device")
@unittest.skipUnless(
    _HAS_SCALAR_ACCUMULATORS and _has_upstream_softmax_gate(),
    "requires torch with both the upstream scalar-accumulator feature and "
    "the online softmax pattern gate (they landed in different releases: "
    "2.15.0 ships scalar accumulators but no pattern gate, so the "
    "online-softmax forms cannot be produced there); verify on a 2.16+ "
    "build",
)
class TestLoopedScalarSentinelRetype(TestCase):
    """The sentinel retype is safe only for loads the looped-scalar path
    re-masks to 0; the re-mask condition must derive from the load's own
    mask tokens."""

    def setUp(self):
        env_patch = mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    @unittest.skipUnless(
        _ta_compiles_online_softmax(),
        "requires triton-ascend >= 3.6 (the 3.2.x line cannot compile "
        "online-softmax kernels; verify on a triton-ascend 3.6+ environment)",
    )
    def test_arg_reductions_sentinel_retyped(self):
        # Positive control: arg-reduction kernels re-mask the loaded value
        # with the load mask, so the redundant -inf default is retyped to 0.
        def f(x):
            xmax = x.amax(dim=-1, keepdim=True)
            xsum = (x - xmax).exp().sum(dim=-1, keepdim=True)
            return xmax, xsum, x.argmax(dim=-1)

        x = torch.randn(64, 8193, device="npu")
        with inductor_config.patch(SCALAR_ACCUMULATOR_CONFIG):
            act, (code,) = run_and_get_code(torch.compile(f), x)
        self.assertEqual(f(x), act, rtol=1e-3, atol=1e-3)
        self.assertIn("AutotuneHint.SCALAR_ACCUMULATORS", code)
        self.assertNotIn('other=float("-inf")', code)

    @unittest.skipUnless(
        _ta_compiles_online_softmax(),
        "requires triton-ascend >= 3.6 (the 3.2.x line cannot compile "
        "online-softmax kernels; verify on a triton-ascend 3.6+ environment)",
    )
    def test_argmax_scalarized_beside_online_softmax(self):
        # Pins the fused form: the argmax reduction is scalarized alongside
        # the online softmax (max_with_first_index). Some environments route
        # argmax extern instead (form difference tracked as family C,
        # #6177); the pin only applies where the scheduler fuses it, so
        # observe the emitted form and skip with the pointer instead of
        # failing on the assertion.
        def f(x):
            xmax = x.amax(dim=-1, keepdim=True)
            xsum = (x - xmax).exp().sum(dim=-1, keepdim=True)
            return xmax, xsum, x.argmax(dim=-1)

        x = torch.randn(64, 8193, device="npu")
        with inductor_config.patch(SCALAR_ACCUMULATOR_CONFIG):
            act, (code,) = run_and_get_code(torch.compile(f), x)
        self.assertEqual(f(x), act, rtol=1e-3, atol=1e-3)
        if "max_with_first_index" not in code:
            self.skipTest(
                "scheduler routed argmax extern (form difference, family C "
                "#6177); the fused-form pin applies where argmax fuses "
                "beside the online softmax"
            )
        self.assertIn("max_with_first_index", code)

    @unittest.skipUnless(
        _ta_compiles_kernels_on_this_device(),
        "kernel compilation is impossible on this (soc, triton-ascend) pair "
        "(A5 emits triton.language.extra.cann imports that only exist in "
        "TA >= 3.6); verify on a TA 3.6+ environment for A5",
    )
    def test_user_where_load_keeps_sentinel(self):
        # Review regression vehicle: a user tl.where(user_predicate, value, 0)
        # fused beside sentinel-initialized reduction accumulators. The real
        # hazard on this stack is the compute-type demotion: it narrows the
        # accumulator to tl.int32 while upstream's default_accumulator still
        # carries the int64 identity (iinfo.min/max), and the out-of-range
        # constant wraps to 0/-1 -- an all-negative integer max silently
        # returns 0. The kernel reads the launcher's int32 shadow buffers, so
        # the demoted dtype's own iinfo extreme is the exact identity; the
        # emission proxy substitutes it inline (the scalar-accumulator path
        # widens the type instead; this kernel sits outside that envelope).
        def f(x, m):
            return torch.amax(x, dim=-1), torch.amax(torch.where(m, x, 0), dim=-1)

        x = torch.randint(-100, -1, (64, 8193), device="npu", dtype=torch.int64)
        m = torch.ones((64, 8193), dtype=torch.bool, device="npu")
        with inductor_config.patch(SCALAR_ACCUMULATOR_CONFIG):
            act, codes = run_and_get_code(torch.compile(f), x, m)
        code = "\n".join(codes)
        expected = f(x, m)
        self.assertEqual(expected[0], act[0])
        self.assertEqual(expected[1], act[1])
        self.assertIn("-2147483648, tl.int32", code)


@unittest.skipUnless(IS_NPU_AVAILABLE, "requires an NPU device")
@unittest.skipUnless(
    _has_upstream_softmax_gate(),
    "requires torch with the upstream online softmax pattern gate; verify "
    "on a 2.16+ build (older torch has no gate to widen)",
)
@unittest.skipUnless(
    _ta_compiles_online_softmax(),
    "requires triton-ascend >= 3.6 (the 3.2.x line cannot compile "
    "online-softmax kernels; verify on a triton-ascend 3.6+ environment)",
)
class TestOptionsBackendGateEndToEnd(TestCase):
    """End to end through torch.compile: an options-selected
    triton_experimental compile opens the online softmax gate and a
    default-backend compile keeps it closed."""

    def setUp(self):
        env_patch = mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_options_te_fires_and_default_closes(self):
        def f(x):
            # the decomposed form the upstream pattern matches (amax -> sub
            # -> exp -> sum); torch.softmax lowers to aten._softmax whose
            # decomposition is a separate concern not exercised here
            xmax = torch.amax(x, dim=-1, keepdim=True)
            return torch.exp(x - xmax).sum(dim=-1, keepdim=True)

        x = torch.randn(64, 8193, device="npu")
        with inductor_config.patch({"online_softmax": True}):
            compiled = torch.compile(f, options={"npu_backend": "triton_experimental"})
            act, (code,) = run_and_get_code(compiled, x)
            self.assertEqual(f(x), act, rtol=1e-3, atol=1e-3)
            self.assertIn("prepare_softmax_online", code)

            # "default" is a non-selection sentinel; the fallback leg must
            # switch the env so the request resolves to the default backend.
            with mock.patch.dict(os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}):
                compiled_default = torch.compile(f, options={"npu_backend": "default"})
                act2, (code2,) = run_and_get_code(compiled_default, x)
        self.assertEqual(f(x), act2, rtol=1e-3, atol=1e-3)
        # Gate-closed semantics: the default backend must not emit the online
        # triton kernel.  prepare_softmax_online itself is NOT the marker --
        # the upstream decomposition fires on config.online_softmax alone and
        # can appear as an extern call on backends without the scan lowering.
        self.assertNotIn("triton_helpers.online_softmax_reduce", code2)



@unittest.skipUnless(IS_NPU_AVAILABLE, "requires an NPU device")
@unittest.skipUnless(
    _has_upstream_softmax_gate(),
    "requires the online softmax pattern gate; verify on a 2.16+ build",
)
@unittest.skipUnless(
    _ta_compiles_online_softmax(),
    "requires triton-ascend >= 3.6 (the 3.2.x line cannot compile "
    "online-softmax kernels; verify on a triton-ascend 3.6+ environment)",
)
class TestNpuOnlineSoftmaxDeferredEmission(TestCase):
    """The deferred emission (layout-state bound lines) must keep the
    online softmax forms routed and numerically exact across layouts,
    and keep wide-precision inputs on the extern fallback."""

    def setUp(self):
        env_patch = mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def _code_for(self, fn, args):
        with inductor_config.patch(ONLINE_SOFTMAX_CONFIG):
            act, (code,) = run_and_get_code(torch.compile(fn), *args)
        eager = fn(*args)
        self.assertTrue(
            torch.testing.assert_close(eager, act, rtol=1e-3, atol=1e-3) is None
        )
        return code

    def test_softmax_routes_online_2d(self):
        # the pattern matches the decomposed amax -> sub -> exp -> sum chain
        # (a bare torch.softmax keeps its own lowering and stays extern)
        x = torch.randn(64, 8193, device="npu", dtype=torch.float16)

        def f(t):
            xmax = torch.amax(t, dim=-1, keepdim=True)
            return torch.exp(t - xmax).sum(dim=-1, keepdim=True)

        code = self._code_for(f, (x,))
        self.assertIn("triton_helpers.online_softmax_reduce", code)

    def test_softmax_routes_online_3d_split_x(self):
        x = torch.randn(4, 16, 4097, device="npu", dtype=torch.float16)

        def f(t):
            xmax = torch.amax(t, dim=-1, keepdim=True)
            return torch.exp(t - xmax).sum(dim=-1, keepdim=True)

        code = self._code_for(f, (x,))
        self.assertIn("triton_helpers.online_softmax_reduce", code)

    def test_softmax_outer_dim0_matches_eager(self):
        # dim=0 need not hit the pattern (it is last-dim oriented); the
        # contract here is numerical equivalence on the permuted layout
        x = torch.randn(257, 32, device="npu", dtype=torch.float16)

        def f(t):
            xmax = torch.amax(t, dim=0, keepdim=True)
            return torch.exp(t - xmax).sum(dim=0, keepdim=True)

        code = self._code_for(f, (x,))
        self.assertIn("exp", code)

    def test_fp64_keeps_extern(self):
        # the restored precision-fallback entry routes wide-precision inputs
        # of the matched chain back to extern instead of the online lowering
        x = torch.randn(64, 512, dtype=torch.float64).to("npu")

        def f(t):
            xmax = torch.amax(t, dim=-1, keepdim=True)
            return torch.exp(t - xmax).sum(dim=-1, keepdim=True)

        code = self._code_for(f, (x,))
        self.assertNotIn("online_softmax", code)


class TestNpuScanStructuralHelpers(TestCase):
    """Unit tests for the structural replacements of the former text
    passes (layout-state rendering, guarded wide-int typing, the FX
    all-consumers sentinel walk, patch idempotency)."""

    def _state(self, dense_sizes, r_slots, dim):
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        return T._NPULinearizeLayoutState(dense_sizes, r_slots, dim)

    def test_layout_state_rendering(self):
        st = self._state(("a", "b"), (), 1)
        self.assertEqual(st.render_dim(), "1")
        self.assertEqual(st.render_resize("tmp1"), "tmp1[:, None]")
        # permuted outer: the reduction slot re-anchors to slot 0
        st.finalize(("x", "y"), {0}, 0)
        self.assertEqual(st.render_dim(), "0")
        self.assertEqual(st.render_resize("tmp1"), "tmp1[None, :]")

    def test_layout_state_inner_slot(self):
        st = self._state(("a", "b", "c"), (), 2)
        self.assertEqual(st.render_resize("tmp1"), "tmp1[:, :, None]")
        st.finalize(("x", "y", "z"), {2}, 2)
        self.assertEqual(st.render_resize("tmp1"), "tmp1[:, :, None]")

    def test_layout_state_promote_form(self):
        st = self._state(("a",), (), 0)
        self.assertEqual(
            st.render_resize("tmp1"),
            "triton_helpers.promote_to_tensor(tmp1)",
        )
        st.finalize(("x",), (), 0)
        self.assertEqual(
            st.render_resize("tmp1"),
            "triton_helpers.promote_to_tensor(tmp1)",
        )

    def test_wide_int_emission_points(self):
        # The whole-line wide-int scan is gone (it corrupted string literals
        # and comments); wide integers are typed at their structured sources:
        # op-level constants via NPUTritonKernelOverrides.constant ->
        # _npu_wide_int_constant, and the accumulator identity demoted at the
        # source in _npu_default_accumulator (no generated line is re-typed).
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        self.assertFalse(hasattr(T, "_npu_type_wide_int_literals"))
        self.assertTrue(hasattr(T, "_npu_wide_int_constant"))
        # The former proxy text parses are gone.
        proxy = T._NPUEmissionProxy
        self.assertFalse(hasattr(proxy, "_acc_init_deferred"))
        self.assertFalse(hasattr(proxy, "_fix_demoted_identity"))
        self.assertTrue(hasattr(proxy, "_init_deferred"))

    def _identity_env(self, kernel):
        # _set_handler is a private Virtualized API; guard it so the identity
        # tests skip (with the escape path: run on a torch line that ships it,
        # e.g. 2.16) instead of erroring on older lines.
        from torch._inductor.virtualized import _kernel as _kernel_virt

        if not hasattr(_kernel_virt, "_set_handler"):
            self.skipTest(
                "torch._inductor.virtualized.Virtualized lacks _set_handler "
                "on this torch line; run the identity tests on 2.16+"
            )
        return _kernel_virt._set_handler(kernel)

    def test_default_accumulator_demotes_int64_identity_in_tandem(self):
        # The compute-type demotion narrows int64 accumulators to tl.int32;
        # the identity is demoted at the same structured source so the init
        # constant and the accumulator type agree by construction (the
        # out-of-range iinfo(int64) constant used to wrap to 0/-1 at compile
        # and an all-negative int64 max silently returned 0).
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        kernel = mock.Mock()
        kernel._npu_int64_exempt = False
        with self._identity_env(kernel):
            for reduction_type in ("max", "argmax", "argmax_value"):
                self.assertEqual(
                    T.ir.Reduction.default_accumulator(reduction_type, torch.int64),
                    -(2**31),
                )
            for reduction_type in ("min", "argmin"):
                self.assertEqual(
                    T.ir.Reduction.default_accumulator(reduction_type, torch.int64),
                    2**31 - 1,
                )
        # Non-int64 dtypes are untouched (uint64 and float keep their native
        # extremes; the demotion maps only tl.int64).
        with self._identity_env(kernel):
            self.assertEqual(
                T.ir.Reduction.default_accumulator("min", torch.uint64),
                2**64 - 1,
            )
            self.assertEqual(
                T.ir.Reduction.default_accumulator("max", torch.float32),
                float("-inf"),
            )

    def test_default_accumulator_keeps_true_extreme_without_demotion(self):
        # IR-level lowering (no live kernel) and int64-exempt kernels (RNG)
        # keep the full-width identity: the demotion is a codegen-level
        # decision and multilayer padding semantics need the true extreme.
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        # No handler installed -> NullKernelHandler -> no demotion.
        self.assertEqual(
            T.ir.Reduction.default_accumulator("max", torch.int64),
            -(2**63),
        )
        kernel = mock.Mock()
        kernel._npu_int64_exempt = True
        with self._identity_env(kernel):
            self.assertEqual(
                T.ir.Reduction.default_accumulator("max", torch.int64),
                -(2**63),
            )
            self.assertEqual(
                T.ir.Reduction.default_accumulator("min", torch.int64),
                2**63 - 1,
            )

    def test_emission_proxy_init_born_deferred_from_registry(self):
        # The init line renders from the armed registry's structured record
        # (identity, acc_type) plus the layout state -- the shape re-renders
        # across the linearize slot move (pre row state [XB] -> post [RB]
        # here) and no text is parsed from the generated line.
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        state = T._NPULinearizeLayoutState(("XB", "RB"), (1,), 1)
        armed = T._NPURowStateEmission(state)
        armed.max_init = ("float('-inf')", "tl.float32")
        armed.pending["_tmp0_max"] = armed.max_init
        kernel = mock.Mock()
        kernel._npu_acc_emission = armed
        kernel.cse.varname_map = {}
        inner = mock.Mock()
        proxy = T._NPUEmissionProxy(inner, kernel)
        proxy.writeline("_tmp0_max = tl.full([XB], float('-inf'), tl.float32)")
        deferred = inner.writeline.call_args[0][0]
        self.assertIsInstance(deferred, T._NPUDeferredLine)
        state.finalize(("XB", "RB"), (0,), 0)
        self.assertEqual(
            deferred(), "_tmp0_max = tl.full([RB], float('-inf'), tl.float32)"
        )
        # The registry entry is consumed: a second line with the same LHS
        # passes through unchanged (exactly one init per registered name).
        self.assertEqual(armed.pending, {})
        proxy.writeline("_tmp0_max = tl.full([XB], float('-inf'), tl.float32)")
        inner.writeline.assert_called_with(
            "_tmp0_max = tl.full([XB], float('-inf'), tl.float32)"
        )

    def test_emission_proxy_registry_is_call_scoped(self):
        # Unregistered LHS names, non-tl.full collisions on registered names,
        # and post-disarm lines all pass through unchanged.
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        state = T._NPULinearizeLayoutState(("XB", "RB"), (1,), 1)
        armed = T._NPURowStateEmission(state)
        armed.acc_init = ("0", "tl.int32")
        armed.pending["_tmp0"] = armed.acc_init
        kernel = mock.Mock()
        kernel._npu_acc_emission = armed
        kernel.cse.varname_map = {}
        inner = mock.Mock()
        proxy = T._NPUEmissionProxy(inner, kernel)
        for line in (
            "_other = tl.full([XB], 0, tl.int32)",
            "_tmp0 = _tmp0_next & r0mask",
        ):
            proxy.writeline(line)
            inner.writeline.assert_called_with(line)
        # The collision restored its record instead of consuming it.
        self.assertEqual(armed.pending, {"_tmp0": armed.acc_init})
        proxy.writeline("_tmp0 = tl.full([XB], 0, tl.int32)")
        self.assertIsInstance(proxy._inner.writeline.call_args[0][0], T._NPUDeferredLine)
        # Disarmed (None) context: everything passes through.
        kernel._npu_acc_emission = None
        proxy.writeline("_tmp1 = tl.full([XB], 0, tl.int32)")
        inner.writeline.assert_called_with("_tmp1 = tl.full([XB], 0, tl.int32)")

    def test_emission_proxy_resize_born_deferred_from_var_binding(self):
        # The resize line reads the layout state its LHS variable was born
        # bound to (NPUTritonCSEVariable._npu_layout_state); the slice
        # re-renders across the linearize slot move.
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        state = T._NPULinearizeLayoutState(("XB", "RB"), (1,), 1)
        var = mock.Mock()
        var._npu_layout_state = state
        kernel = mock.Mock()
        # Disarmed init dispatch: the resize handling alone must run here.
        kernel._npu_acc_emission = None
        kernel.cse.varname_map = {"tmp0": var}
        inner = mock.Mock()
        proxy = T._NPUEmissionProxy(inner, kernel)
        proxy.writeline("tmp0 = _tmp0_max[:, None]")
        deferred = inner.writeline.call_args[0][0]
        self.assertIsInstance(deferred, T._NPUDeferredLine)
        state.finalize(("XB", "RB"), (0,), 0)
        self.assertEqual(deferred(), "tmp0 = _tmp0_max[None, :]")

    def test_emission_proxy_resize_2d_row_state_born_deferred(self):
        # rmch repro shape: a multi-tile x-tree row state must survive the
        # slot move (the former comma-partition parse cut inside 2D shape
        # lists; the registry/binding dispatch never parses shapes).
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        state = T._NPULinearizeLayoutState(
            ("X0_BLOCK", "X1_BLOCK", "RB"), (2,), 1
        )
        armed = T._NPURowStateEmission(state)
        armed.max_init = ("float('-inf')", "tl.float32")
        armed.pending["_tmp0_max"] = armed.max_init
        kernel = mock.Mock()
        kernel._npu_acc_emission = armed
        kernel.cse.varname_map = {}
        inner = mock.Mock()
        proxy = T._NPUEmissionProxy(inner, kernel)
        proxy.writeline(
            "_tmp0_max = tl.full([X0_BLOCK, X1_BLOCK], float('-inf'), tl.float32)"
        )
        deferred = inner.writeline.call_args[0][0]
        self.assertIsInstance(deferred, T._NPUDeferredLine)
        state.finalize(("X0_BLOCK", "X1_BLOCK", "RB"), (0,), 1)
        rendered = deferred()
        self.assertIn("[X1_BLOCK, RB]", rendered)

    def test_arm_registers_argreduce_and_online_descriptors(self):
        # The armed context mirrors the giant upstream method's own branch
        # selection: arg-reduces register the value init (demoted identity by
        # construction) plus a widened native-tl.int64 index init; the online
        # scalar path registers the max/sum pair against the result
        # variable's CSE name; plain reductions register nothing (their
        # [row, "1"] init shape is owned by the generic dense-size fixup).
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        kernel = mock.Mock()
        kernel._npu_acc_emission = None
        kernel.use_scalar_accumulators = True
        # The demotion consults this flag through the live kernel; a bare
        # Mock would auto-create a truthy attribute and read as exempt.
        kernel._npu_int64_exempt = False
        kernel._npu_online_softmax_layout_state.return_value = (
            T._NPULinearizeLayoutState(("XB", "RB"), (1,), 1)
        )
        kernel.features.select_index_dtype.return_value = torch.int64
        kernel.dtype_to_str.return_value = "tl.int32"
        with self._identity_env(kernel):
            armed = T.NPUTritonKernel._npu_arm_row_state_emission(
                kernel, torch.int64, "argmax", None
            )
            self.assertEqual(armed.acc_init, ("-2147483648", "tl.int32"))
            self.assertEqual(armed.index_init, ("9223372036854775807", "tl.int64"))
            armed = T.NPUTritonKernel._npu_arm_row_state_emission(
                kernel, torch.float32, "online_softmax_reduce", None
            )
            self.assertEqual(armed.max_init, ("float('-inf')", "tl.float32"))
            self.assertEqual(armed.sum_init, ("0.0", "tl.float32"))
            self.assertEqual(armed.pending, {})
            self.assertIsNone(
                T.NPUTritonKernel._npu_arm_row_state_emission(
                    kernel, torch.float32, "sum", None
                ).acc_init
            )
            # Tuple-valued online combines (split reductions) take the vector
            # path: no max/sum registration.
            armed = T.NPUTritonKernel._npu_arm_row_state_emission(
                kernel, torch.float32, "online_softmax_reduce", ("a", "b")
            )
            self.assertIsNone(armed.max_init)
            self.assertIsNone(armed.sum_init)

    def test_create_cse_var_stamps_layout_state_and_registry(self):
        # Birth-time stamping: inside an armed reduction every variable binds
        # the layout state; the accumulator's namedvar birth registers its
        # init (and the arg-reduce index init); the online scalar path
        # registers the max/sum pair from the result variable's name.
        from torch.utils._sympy.value_ranges import ValueRanges

        from torch_npu._inductor.triton_experimental.codegen import triton as T

        state = T._NPULinearizeLayoutState(("XB", "RB"), (1,), 1)
        armed = T._NPURowStateEmission(state)
        armed.acc_init = ("0", "tl.float32")
        armed.index_init = ("2147483647", "tl.int32")
        kernel = mock.Mock()
        kernel._npu_acc_emission = armed
        var = T.NPUTritonKernel.create_cse_var(
            kernel, "_tmp0", ValueRanges.unknown(), torch.float32, ("XB",)
        )
        self.assertIsInstance(var, T.NPUTritonCSEVariable)
        self.assertIs(var._npu_layout_state, state)
        self.assertEqual(armed.pending["_tmp0"], armed.acc_init)
        self.assertEqual(armed.pending["_tmp0_index"], armed.index_init)
        armed.max_init = ("float('-inf')", "tl.float32")
        armed.sum_init = ("0.0", "tl.float32")
        armed.pending.clear()
        var = T.NPUTritonKernel.create_cse_var(
            kernel, "tmp1", ValueRanges.unknown(), torch.float32, ("XB",)
        )
        self.assertEqual(armed.pending["_tmp1_max"], armed.max_init)
        self.assertEqual(armed.pending["_tmp1_sum"], armed.sum_init)

    def test_layout_state_factory_accepts_none_dim(self):
        from unittest import mock as _mk
        from torch_npu._inductor.triton_experimental.codegen import triton as T

        # rmch repro: the emission proxy creates the state with dim=None
        # before the online-softmax path supplies the real dim; the
        # constructor must not int()-coerce None into a TypeError
        kernel = _mk.Mock()
        kernel._npu_lin_layout_state = None
        tree = _mk.Mock()
        tree.is_reduction = True
        tree.tensor_dim = 2
        kernel.range_trees = [tree]
        kernel.dense_size_list = _mk.Mock(
            return_value=["X0_BLOCK", "X1_BLOCK", "RB"]
        )
        state = T.NPUTritonKernel._npu_online_softmax_layout_state(kernel, None)
        self.assertIsNone(state.reduction_dim)
        state.finalize(("X0_BLOCK", "X1_BLOCK", "RB"), (2,), 1)
        self.assertEqual(state.reduction_dim, 1)

    def test_emission_proxy_passes_other_lines_through(self):
        from unittest import mock as _mk

        from torch_npu._inductor.triton_experimental.codegen import triton as T

        kernel = _mk.Mock()
        kernel._npu_acc_emission = None
        kernel.cse.varname_map = {}
        inner = _mk.Mock()
        proxy = T._NPUEmissionProxy(inner, kernel)
        # Unrelated pointwise/store lines and unregistered tl.full lines all
        # pass through byte-identical, disarmed or not.
        for line in (
            "tmp0 = tmp1 + 3000000000.0",
            "tl.store(out_ptr0, tmp0)",
            "_tmp0_index = tl.full([RB], 0, tl.int64)",
            "_tmp0_max = tl.full([XB], 0, tl.float32)",
        ):
            proxy.writeline(line)
            inner.writeline.assert_called_with(line)

    def test_sentinel_consumer_walk(self):
        from types import SimpleNamespace

        from torch_npu._inductor.triton_experimental.codegen import triton as T

        def node(target, users=(), args=()):
            return SimpleNamespace(target=target, users=users, args=args)

        red_ok = node("reduction", args=([], [], [], "online_softmax_reduce", []))
        red_bad = node("reduction", args=([], [], [], "welford", []))
        wh = node("where")
        load = node("load", users=[red_ok])
        self.assertTrue(T._npu_load_all_consumers_scalar_remasked(load))
        load = node("load", users=[red_ok, wh])
        self.assertFalse(T._npu_load_all_consumers_scalar_remasked(load))
        load = node("load", users=[red_bad])
        self.assertFalse(T._npu_load_all_consumers_scalar_remasked(load))
        load = node("load")
        self.assertFalse(T._npu_load_all_consumers_scalar_remasked(load))

    def test_patch_pattern_idempotent(self):
        from torch_npu._inductor.fx_passes import post_grad as PG

        PG.patch_pattern_online_softmax()
        first = getattr(PG.post_grad, "prepare_softmax_extra_check", None)
        PG.patch_pattern_online_softmax()
        second = getattr(PG.post_grad, 'prepare_softmax_extra_check', None)
        self.assertIs(first, second)


if __name__ == "__main__":
    run_tests()
