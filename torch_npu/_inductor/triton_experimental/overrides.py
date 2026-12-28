# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Backend-activation orchestrator for the triton_experimental NPU backend.

``apply_npu_overrides`` is the single entry point called by ``__init__._activate``. It
sequences every NPU override, but the overrides themselves now live next to the
layer they patch:

* decomposition / dispatcher overrides -> ``.._inductor.decomposition``
  (``_register_triton_experimental_decompositions``, called directly by the
  loader ``_load_triton_experimental_backend`` -- NOT from here)
* FX graph passes (loop-merge fold, int->float->int elision, addmm fusion) ->
  ``fx_passes.py``
* Triton codegen / scheduler patches (block hints, 0-dim CPU, int64->int32,
  check_config) -> ``codegen/triton.py``

What remains here is what doesn't belong to any single layer: plain inductor /
dynamo ``config`` flag flips, backend-specific IR adjustments, and the pointwise
autotuning gate that rebinds our own heuristics module. Importing this module
still has the config side effect of turning ``size_asserts`` off.
"""
import contextvars
import functools
import inspect
import logging

import torch

from . import config as ncfg
from .fx_passes import (
    _disable_addmm_fusion_pass,
    _install_elide_int_float_int_pass,
    _install_fold_max1_in_loop_merge,
)
from ..codegen._sizevars import patch_simplify
from .codegen.triton import apply_npu_codegen_patches

import torch._inductor.config as inductor_config
inductor_config.size_asserts = False

log = logging.getLogger("torch._inductor")

# Operand device of the pad_mm pass currently being decided. Upstream gained
# an explicit ``device`` argument in pytorch#196260; builds before that only
# expose the older signatures, so the wrappers for them read the device from
# this context instead of the process-wide ``torch.npu.is_available()`` -- the
# latter would route CUDA/XPU operands to the NPU in a mixed-device process.
_PAD_MM_DEVICE = contextvars.ContextVar("npu_pad_mm_device", default=None)


def _pad_mm_has_param(fn, name: str) -> bool:
    """Whether ``fn`` exposes ``name``; tells pre-/post-#196260 layouts apart."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _pad_mm_device_is_npu(device=None) -> bool:
    """Whether the pad_mm decision targets an NPU device.

    Explicit device wins (post-#196260). Legacy signatures pass nothing, so
    use the device bound by the ``should_pad`` wrapper, and only for direct
    calls outside the pass fall back to global NPU availability.
    """
    if device is None:
        device = _PAD_MM_DEVICE.get()
    if device is not None:
        return torch.device(device).type == "npu"
    return getattr(torch, "npu", None) is not None and torch.npu.is_available()


# disable_pointwise_autotuning gates all three NPU autotune entry points. It
# returns True whenever torch.use_deterministic_algorithms is on (set by
# torchbench), silently locking every kernel to its default tile — far slower on
# NPU (e.g. a 6.3M-elem gelu_backward runs ~154 inner iters/core). Autotune here
# is timing-only (numerics unaffected), so ignore the deterministic flag. 2.13
# inlined the upstream helper; npu_triton_heuristics reintroduces a local gate —
# rebind that module attribute so all three entry points see the NPU version.
def _override_disable_pointwise_autotuning():
    def _npu_disable_pointwise_autotuning(inductor_meta):
        return not inductor_meta.get("autotune_pointwise", True)

    import sys
    npu_th = sys.modules.get("torch_npu._inductor.triton_experimental.npu_triton_heuristics")
    if npu_th is not None:
        npu_th.disable_pointwise_autotuning = _npu_disable_pointwise_autotuning


# torch._dynamo use_recursive_dict_tags_for_guards (new in 2.13, default True) is
# a guard fast-path that recursively checks nested-module __dict__ version tags.
# On speech_transformer (deep encoder/decoder ModuleLists, --train) the recursive
# C++ guard walk does THPVariable_Check on a borrowed None and over-decrefs the
# Py_None singleton -> none_dealloc -> abort("deallocating None") the first time
# the compiled backward's guards run. Disabling drops to the plain recursive check
# (identical guards, only slightly slower) — no correctness cost.
def _disable_recursive_dict_tag_guards():
    if not ncfg.disable_recursive_dict_tag_guards:
        return
    try:
        from torch._dynamo import config as _dynamo_config
    except Exception:
        return
    if hasattr(_dynamo_config, "use_recursive_dict_tags_for_guards"):
        _dynamo_config.use_recursive_dict_tags_for_guards = False


def _disable_pad_mm_pass():
    # Shape padding (pad_mm.py) stays OFF for NPU. config.shape_padding is the
    # first conjunct of should_pad_common(), so the whole pad family (M/N/K pad
    # + addmm -> padded-matmul + slice) is skipped and every other FX pass
    # (incl add+mm->addmm) stays on.
    #
    # The NPU gates for mm, addmm and bmm live in _install_pad_mm_npu_support()
    # and are only bound when disable_pad_mm is False, so re-enabling the pass
    # is a one-line change of disable_pad_mm. It is kept off until the
    # compile-side failure seen on large models (padded shapes that the NPU
    # Triton compiler cannot lower) is resolved; #4956 tracks flipping
    # disable_pad_mm to False.
    if not ncfg.disable_pad_mm:
        return
    from torch._inductor import config as inductor_config

    inductor_config.shape_padding = False


def _configure_pad_mm_npu():
    # Keep the pad_mm hooks on the same lifecycle as config.disable_pad_mm:
    # in the default configuration (disable_pad_mm=True) upstream pad_mm is
    # left completely untouched -- no module-level rebinds, no extra wrapper
    # around every mm/addmm decision, and no process-wide ContextVar around
    # should_pad -- and only shape_padding is turned off.
    if ncfg.disable_pad_mm:
        _disable_pad_mm_pass()
    else:
        _install_pad_mm_npu_support()


def _install_pad_mm_npu_support():
    # NPU-side gates for the pad_mm shape-padding family (used only when the
    # pass is opted in with disable_pad_mm=False). The capability declaration
    # (NpuInterface.supports_pad_mm) lives in torch_npu/utils/_dynamo_device.py
    # and is only True while triton_experimental is the loaded backend and
    # this opt-in is on; the hooks below cover both upstream layouts:
    #  - pre-#196260 (2.13, early 2.16 nightlies): check_device() only accepts
    #    cuda/xpu, is_mm_compute_bound() / should_pad_mm_bf16() query
    #    torch.cuda.get_device_capability() on the bf16 large-K path (raises
    #    AssertionError without CUDA) and get_do_bench() takes no device type
    #    (the benchmarker defaults to CUDA);
    #  - post-#196260 (2.16.0-rc4+): those helpers have an explicit ``device``
    #    argument and get_do_bench(device_type) already forwards it, so the
    #    wrappers either take the device or leave the helper untouched. Legacy
    #    signatures read the operand device from the context bound by the
    #    should_pad wrapper -- never the process-wide is_available() -- so
    #    CUDA/XPU operands keep upstream behaviour in a mixed-device process;
    #  - the addmm benchmark branch only materializes a bias for cuda/xpu on
    #    pre-#196260 builds (``input.is_cuda or input.is_xpu``), so on NPU it
    #    benchmarks pad_addmm(None, ...). The pad_addmm wrapper below fills
    #    that None with a zero bias of the output shape.
    from torch._inductor.fx_passes import pad_mm as _pad_mm

    if getattr(_pad_mm.check_device, "_npu_pad_mm_support", False):
        return

    # Record the pristine upstream hooks before replacing them, so a backend
    # switch back to default can always restore them (even when another
    # backend was loaded first and the baseline snapshot predates opt-in).
    from ..lowering_patch import note_pad_mm_baseline

    note_pad_mm_baseline()

    _orig_should_pad = _pad_mm.should_pad

    def _should_pad_npu(match, mat1, mat2, *args, **kwargs):
        token = _PAD_MM_DEVICE.set(mat1.device)
        try:
            return _orig_should_pad(match, mat1, mat2, *args, **kwargs)
        finally:
            _PAD_MM_DEVICE.reset(token)

    _orig_check_device = _pad_mm.check_device

    def _check_device_npu(a, b, *args, **kwargs):
        # is_npu is not defined on FakeTensor, so use device.type; the pass
        # must also fire during fake-tensor tracing. Forward any trailing
        # arguments so a future upstream signature change (as #196260 did for
        # the other helpers) cannot turn this wrapper into a TypeError.
        if a.device.type == "npu" and b.device.type == "npu":
            return True
        return _orig_check_device(a, b, *args, **kwargs)

    _orig_get_do_bench = _pad_mm.get_do_bench
    _legacy_get_do_bench = not _pad_mm_has_param(_orig_get_do_bench, "device_type")

    if _legacy_get_do_bench:
        def _get_do_bench_npu():
            # benchmark_gpu() defaults to CUDA when no device type is given,
            # which raises "Torch not compiled with CUDA enabled" on NPU-only
            # builds. Pass device_type="npu" for NPU operands; everything else
            # keeps the original helper.
            if not _pad_mm_device_is_npu():
                return _orig_get_do_bench()
            from torch._inductor.runtime.benchmarking import benchmarker

            return functools.partial(
                benchmarker.benchmark_gpu, warmup=5, device_type="npu"
            )

    _orig_is_mm_compute_bound = _pad_mm.is_mm_compute_bound

    if _pad_mm_has_param(_orig_is_mm_compute_bound, "device"):
        def _is_mm_compute_bound_npu(M, K, N, dtype, device=None):
            if _pad_mm_device_is_npu(device):
                # torch has no NPU roofline entry: upstream looks up
                # get_device_tflops/get_device_dram_gbps for the NPU device
                # and ends in ``dram_gbps is None -> return True``. Return
                # that verdict directly for non-empty shapes.
                return bool(M and K and N)
            return _orig_is_mm_compute_bound(M, K, N, dtype, device)
    else:
        def _is_mm_compute_bound_npu(M, K, N, dtype):
            if (
                dtype is torch.bfloat16
                and K > M
                and K > N
                and _pad_mm_device_is_npu()
            ):
                # torch has no NPU roofline entry, and the large-K bf16 branch
                # would query torch.cuda.get_device_capability(); return the
                # equivalent "benchmark decides" verdict directly.
                return bool(M and K and N)
            return _orig_is_mm_compute_bound(M, K, N, dtype)

    if hasattr(_pad_mm, "pad_addmm"):
        _orig_pad_addmm = _pad_mm.pad_addmm

        def _pad_addmm_npu(
            input,
            mat1,
            mat2,
            m_padded_length,
            k_padded_length,
            n_padded_length,
            beta=1.0,
            alpha=1.0,
            mat1_pre_padded=False,
            mat2_pre_padded=False,
        ):
            # Upstream only realizes a bias for cuda/xpu tensors; on NPU its
            # benchmark calls pad_addmm(None, ...), which aten.addmm rejects
            # ("Expected a proper Tensor but got None"). With no bias the
            # result is just alpha * mat1 @ mat2, so materialize a zero bias
            # and reuse the original padding/slicing logic. The bias must use
            # the unpadded output shape: when mat1/mat2 are pre-padded, the
            # original pad_addmm pads the bias by m/n_padded_length again.
            if (
                input is None
                and mat1.device.type == "npu"
                and mat1.dim() == 2
                and mat2.dim() == 2
            ):
                m = mat1.shape[0] - (m_padded_length if mat1_pre_padded else 0)
                n = mat2.shape[1] - (n_padded_length if mat2_pre_padded else 0)
                input = torch.zeros(
                    (m, n),
                    dtype=mat1.dtype,
                    device=mat1.device,
                )
            return _orig_pad_addmm(
                input,
                mat1,
                mat2,
                m_padded_length,
                k_padded_length,
                n_padded_length,
                beta=beta,
                alpha=alpha,
                mat1_pre_padded=mat1_pre_padded,
                mat2_pre_padded=mat2_pre_padded,
            )

    if hasattr(_pad_mm, "should_pad_mm_bf16"):
        _orig_should_pad_mm_bf16 = _pad_mm.should_pad_mm_bf16

        if _pad_mm_has_param(_orig_should_pad_mm_bf16, "device"):
            def _should_pad_mm_bf16_npu(dtype, M, N, K, device=None):
                # Upstream force-pads large-K bf16 only on XPU and pre-Hopper
                # CUDA (_bf16_large_k_needs_pad(device)); NPU takes the
                # "don't force a pad" branch, leaving the decision to
                # is_mm_compute_bound() + benchmark.
                if _pad_mm_device_is_npu(device):
                    return False
                return _orig_should_pad_mm_bf16(dtype, M, N, K, device)
        else:
            def _should_pad_mm_bf16_npu(dtype, M, N, K):
                # Pre-#196260: the CUDA capability query raises on NPU-only
                # builds; treat NPU like the >= 9.0 branch.
                if _pad_mm_device_is_npu():
                    return False
                return _orig_should_pad_mm_bf16(dtype, M, N, K)

        _pad_mm.should_pad_mm_bf16 = _should_pad_mm_bf16_npu

    _check_device_npu._npu_pad_mm_support = True
    _pad_mm.check_device = _check_device_npu
    _pad_mm.should_pad = _should_pad_npu
    _pad_mm.is_mm_compute_bound = _is_mm_compute_bound_npu
    if _legacy_get_do_bench:
        _pad_mm.get_do_bench = _get_do_bench_npu
    if hasattr(_pad_mm, "pad_addmm"):
        _pad_mm.pad_addmm = _pad_addmm_npu


def apply_npu_overrides():
    # config-flag flips + FX passes that don't touch the decomposition table.
    _override_disable_pointwise_autotuning()
    _disable_recursive_dict_tag_guards()
    _configure_pad_mm_npu()
    _disable_addmm_fusion_pass()
    patch_simplify()
    _install_fold_max1_in_loop_merge()
    _install_elide_int_float_int_pass()

    # NOTE: decomposition-table + dispatcher overrides are no longer applied
    # here. They live in torch_npu._inductor.decomposition
    # (_register_triton_experimental_decompositions) and are invoked directly by the
    # loader _load_triton_experimental_backend before _activate(), mirroring the
    # other backends' _register_*_decompositions entry points.

    # Triton codegen / scheduler monkeypatches (codegen/triton.py).
    apply_npu_codegen_patches()
