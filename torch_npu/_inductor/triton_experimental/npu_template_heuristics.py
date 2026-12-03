# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""NPU GEMM template heuristics + benchmarker dispatch for Inductor autotune.

Importing this module performs two registrations (invoked once from
``__init__._activate``; re-import is a no-op via sys.modules):

1. ``triton::mm`` / ``triton::bmm`` template heuristics for device_type "npu".
   Without a device-specific registration,
   ``heuristics.registry.get_template_heuristic`` falls back to the empty base
   heuristic (logging "No template heuristic found ... device_type=npu"), so
   ``tuned_mm``/``tuned_bmm`` only ever produce the ATen extern choice.
   ``select_algorithm`` then has a single candidate and never benchmarks,
   which leaves ``counters["inductor"]["select_algorithm_autotune"]`` at 0
   (fails test_max_autotune) and silently skips GEMM autotuning on NPU.

   The upstream ``triton_mm.py.jinja`` / ``triton_bmm.py.jinja`` templates are
   plain ``tl.dot`` kernels with no CUDA-only deps, and triton-ascend compiles
   and runs them correctly, so we register an NPU config heuristic mirroring
   the XPU registration pattern (heuristics/template/triton.py::XPUMM...).

   Gating: ``MMTemplateConfigMixin`` -> ``GemmMaxAutotuneTemplateConfigHeuristics``
   -> ``should_run`` only yields configs when ``max_autotune`` or
   ``max_autotune_gemm`` is enabled, so default-mode compiles keep the
   extern-only behavior; nothing changes unless autotuning was requested.

2. An "npu" entry in the benchmarker dispatch registry
   (``torch._inductor.runtime.benchmarking.register_benchmarker`` -- the
   public out-of-tree hook). Without it, ``Benchmarker.benchmark(fn,
   device="npu")`` (ExternKernelGPUBenchmarkRequest.do_bench) falls through to
   ``benchmark_gpu`` with ``device_type=None``; the None default normalizes to
   "cuda" on NPU-only builds and dies with "Torch not compiled with CUDA
   enabled" while benchmarking the ATen extern choice under max_autotune.
   The shim mirrors the built-in ``_default_cuda_bench`` / ``_default_xpu_bench``.

3. An ``addmm``/``baddbmm`` (op_name-scoped) registration of an
   ``AddMMConfigMixin`` subclass, mirroring the XPU precedent
   (``XPUAddmmTemplateConfigHeuristic``). The addmm lookup passes
   op_name="addmm" to the registry, so the plain mm/bmm registration above
   is invisible to it: the fallback base heuristic's identity input
   adjustment drops the bias epilogue (prefix_args / epilogue_fn) and trips
   def_kernel's assert (2, 3, 0, 3).

4. Overrides for the upstream TMA capability gates + a persistent TMA MM
   template registration. Upstream gates TMA descriptors to a
   cuda/xpu/triton-cpu device whitelist, sizes persistent TMA grids via
   ``get_max_num_sms`` (xpu/cuda only) and gates triton GEMM candidates on
   a CUDA-centric SM count (``is_big_gpu``) -- NPU trips all three even
   though triton-ascend provides ``tl.make_tensor_descriptor`` end-to-end.
   The overrides probe the triton API surface, route ``get_max_num_sms``
   to the cube core count, exempt NPU from the SM gate, and register
   ``persistent_tma_mm_template`` for "npu", including the op_name="addmm"
   scoped variant (mirroring CUDA). Both
   template configs stay gated by ``triton.enable_persistent_tma_matmul``
   / ``triton.enable_template_tma_store`` (default False), so default-mode
   compiles are unchanged.
"""

try:
    from torch._inductor.heuristics.registry import register_template_heuristic
    from torch._inductor.heuristics.template.triton import (
        AddMMConfigMixin,
        BaseConfigHeuristic,
        GemmConfig,
        MMTemplateConfigMixin,
        TMATemplateConfigMixin,
    )
except ModuleNotFoundError:
    # master maintains torch 2.13+, where AddMMConfigMixin is re-exported by
    # template_heuristics.triton (from triton_addmm) and the registry accepts
    # op_name.
    from torch._inductor.template_heuristics.registry import register_template_heuristic
    from torch._inductor.template_heuristics.triton import (
        AddMMConfigMixin,
        BaseConfigHeuristic,
        GemmConfig,
        MMTemplateConfigMixin,
        TMATemplateConfigMixin,
    )
import logging
import sys
import torch

from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template, persistent_tma_mm_template
from torch._inductor.runtime.benchmarking import register_benchmarker
import torch._inductor.utils as _inductor_utils
import torch.utils._triton as _torch_triton

log = logging.getLogger(__name__)


class NPUConfigHeuristic(BaseConfigHeuristic):
    """BaseConfigHeuristic with an Ascend-friendly GEMM config pool.

    The stock (CUDA-oriented) mm_configs go up to 128x256x64 tiles with 4-5
    pipeline stages; on Ascend the A/B stage buffers multiply against the
    ~192KB UB budget, so the larger tiles only waste autotune compile time.
    Keep a small conservative pool: tile area <= 128x128, BLOCK_K <= 64,
    <= 2 stages, 4 warps. ATen (aclnnMatmul on the cube unit) wins virtually
    every NPU GEMM today (~0.3ms vs ~56ms for a 2048^3 fp32 mm), so these
    choices exist to give autotuning real triton candidates to benchmark and
    a place to tune once triton-ascend GEMM codegen improves.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = [
            GemmConfig(32, 32, 32, 1, 4),
            GemmConfig(64, 64, 32, 2, 4),
            GemmConfig(64, 64, 64, 2, 4),
            GemmConfig(128, 64, 32, 2, 4),
            GemmConfig(64, 128, 32, 2, 4),
            GemmConfig(128, 128, 32, 2, 4),
        ]
        # TODO(npux): design an NPU-specific exhaustive search space; reuse the
        # default pool until then.
        self.exhaustive_configs = self.mm_configs


@register_template_heuristic(mm_template.uid, "npu")
@register_template_heuristic(bmm_template.uid, "npu")
class NPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, NPUConfigHeuristic):
    """Standard MM/BMM template heuristic for NPU."""


@register_template_heuristic(mm_template.uid, "npu", op_name="addmm")
@register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")
class NPUAddMMTemplateConfigHeuristic(AddMMConfigMixin, NPUMMTemplateConfigHeuristic):
    """Addmm/baddbmm specific mixin for NPU (mirrors CUDAAddMMTemplateConfigHeuristic)."""


def _default_npu_bench(self, f, *, warmup, rep, **kw):
    # Mirrors _default_cuda_bench/_default_xpu_bench: route
    # Benchmarker.benchmark(fn, device="npu") to benchmark_gpu with an explicit
    # device_type instead of the None -> "cuda" fallback.
    kw.setdefault("device_type", "npu")
    return self.benchmark_gpu(f, warmup=warmup, rep=rep, **kw)


register_benchmarker("npu", _default_npu_bench, override=True)


_tma_compile_probe_result = None

# The allocator helpers live in the shared runtime package (side-effect-free):
# the autotuner execution entries import them from there, and re-importing
# the TE heuristics module from that hot path would cross the backend
# boundary and leak the overrides below into the default backend. Re-exported
# here for the probe below and the allocator-isolation tests.
from torch_npu._inductor.runtime.npu_tma_allocator import (  # noqa: E402, F401
    _install_npu_tma_runtime_allocator,
    _npu_tma_workspace_alloc,  # re-export for tests/probe
)


def _tma_probe_once() -> bool:
    """One probe attempt; runs inside an isolated contextvars copy (see
    _tma_descriptor_compile_probe) so the throwaway probe allocator cannot
    leak into the caller's context.
    """
    import torch
    import triton
    import triton.language as tl

    def _probe_alloc(size, align, stream=None):
        return torch.empty(size, dtype=torch.int8, device="npu")

    triton.set_allocator(_probe_alloc)

    @triton.jit
    def _probe(in_ptr, out_ptr):
        in_desc = tl.make_tensor_descriptor(
            in_ptr, shape=[64], strides=[1], block_shape=[64]
        )
        out_desc = tl.make_tensor_descriptor(
            out_ptr, shape=[64], strides=[1], block_shape=[64]
        )
        out_desc.store([0], in_desc.load([0]))

    x = torch.arange(64, device="npu", dtype=torch.float32)
    y = torch.zeros_like(x)
    _probe[(1,)](x, y)
    torch.npu.synchronize()
    return bool(torch.equal(x, y))


def _tma_descriptor_compile_probe() -> bool:
    """Compile and run a minimal descriptor kernel once (cached).

    The language import alone is insufficient: triton-ascend 3.2.x exposes
    make_tensor_descriptor but its backend cannot compile descriptor kernels
    (every swept mm candidate fails precompile there too), so the probe
    compiles the exact API forms the persistent TMA template renders.

    The probe runs inside an isolated contextvars copy: set_allocator writes
    a ContextVar, and the throwaway probe allocator (ignores align/stream)
    must not leak into the caller's context on either the success or the
    failure path. Once the capability is confirmed, the runtime workspace
    allocator is registered separately.

    A first call under FakeTensorMode (lowering-time capability queries run
    there) would build fake tensors, fail on data_ptr and get permanently
    cached as False, so the real device probe runs outside any ambient fake
    mode.
    """
    global _tma_compile_probe_result
    if _tma_compile_probe_result is None:
        try:
            import contextvars

            import torch
            try:
                from torch._subclasses.fake_tensor import (
                    unset_fake_temporarily,
                )
            except ImportError:
                # older torch lines without the helper keep the previous
                # behavior instead of failing the probe outright
                import contextlib

                unset_fake_temporarily = contextlib.nullcontext

            with unset_fake_temporarily():
                result = (
                    bool(contextvars.copy_context().run(_tma_probe_once))
                    if torch.npu.is_available()
                    else False
                )
        except Exception:
            log.debug("NPU TMA descriptor probe failed", exc_info=True)
            result = False
        _tma_compile_probe_result = result
    if _tma_compile_probe_result:
        # per-context install: a cache hit in a fresh context (new thread)
        # must still get the runtime allocator there
        _install_npu_tma_runtime_allocator()
    return _tma_compile_probe_result


def _npu_triton_descriptor_api_available() -> bool:
    # Upstream whitelists TMA descriptors to cuda/xpu/triton-cpu without
    # probing triton; on NPU capability is a property of the triton backend,
    # so probe with a minimal descriptor compile instead: the language import
    # alone is insufficient (triton-ascend 3.2.x exposes the symbol but
    # cannot compile descriptor kernels).
    try:
        from triton.language import make_tensor_descriptor  # noqa: F401
    except ImportError:
        return False
    return _tma_descriptor_compile_probe()


def _clear_tma_probe_cache() -> None:
    # Upstream's has_triton_tma_device / has_triton_stable_tma_api are
    # functools.cache'd and callers may invoke .cache_clear() on them; keep
    # that interface alive on the overrides (a real reset here: the probe
    # result global is this function's memo).
    global _tma_compile_probe_result
    _tma_compile_probe_result = None


_npu_triton_descriptor_api_available.cache_clear = _clear_tma_probe_cache

_torch_triton.has_triton_tma_device = _npu_triton_descriptor_api_available
_torch_triton.has_triton_stable_tma_api = _npu_triton_descriptor_api_available

# These modules may already be imported (our own header imports can pull them
# in) and their ``from torch.utils._triton import has_triton_*`` bindings
# snapshot the pre-override functions; rebind the attributes they actually
# carry (version-dependent: 2.16 imports only has_triton_stable_tma_api here)
# instead of injecting attributes no caller reads.
for _mod_name in (
    "torch._inductor.heuristics.template.triton",
    "torch._inductor.template_heuristics.triton",
    "torch._inductor.codegen.triton",
    "torch._inductor.runtime.triton_heuristics",
):
    _mod = sys.modules.get(_mod_name)
    if _mod is None:
        continue
    if hasattr(_mod, "has_triton_tma_device"):
        _mod.has_triton_tma_device = _npu_triton_descriptor_api_available
    if hasattr(_mod, "has_triton_stable_tma_api"):
        _mod.has_triton_stable_tma_api = _npu_triton_descriptor_api_available


_upstream_get_max_num_sms = _inductor_utils.get_max_num_sms


def _npu_get_max_num_sms(*args) -> int:
    # Persistent TMA kernels tile their grid over SMs; the NPU analog is the
    # cube (matrix) core count. Read at call time via the config module
    # __getattr__ (forked compile-worker safe, honors NPU_DEVICE_LIMIT).
    # Non-NPU devices keep the upstream behavior (same dispatch shape as
    # _npu_is_big_gpu below).
    device_type = (
        args[0].type
        if args and isinstance(args[0], torch.device)
        else _inductor_utils.get_gpu_type()
    )
    if device_type != "npu":
        return int(_upstream_get_max_num_sms(*args))
    from torch_npu._inductor import config as npu_config

    return int(npu_config.num_cube_core)


# Upstream get_max_num_sms only handles xpu/cuda (torch.cuda.get_device_
# properties("cuda") raises on NPU-only builds); the module attribute rebind
# covers callers resolving the name as a module global (external from-import
# bindings keep their snapshot, same limitation as the has_triton_* rebind
# loop above). The overrides keep the .cache_clear interface the cached
# upstream functions expose; this one is uncached so clearing is a no-op.
def _clear_sms_override() -> None:
    pass


_npu_get_max_num_sms.cache_clear = _clear_sms_override
_inductor_utils.get_max_num_sms = _npu_get_max_num_sms


_upstream_is_big_gpu = _inductor_utils.is_big_gpu


def _npu_is_big_gpu(index_or_device=0) -> bool:
    # is_big_gpu gates triton GEMM template candidates on
    # multi_processor_count >= 68 (a 3080 reference); NPU reports its vector
    # core count there (40 on 910B4) while GEMM parallelism is the cube core
    # count (20) -- exempt NPU and let autotune decide. Other device types
    # keep the upstream gate (and its min_sms config) untouched.
    device_type = (
        index_or_device.type
        if isinstance(index_or_device, torch.device)
        else _inductor_utils.get_gpu_type()
    )
    if device_type != "npu":
        return bool(_upstream_is_big_gpu(index_or_device))
    return True


# The only call site in 2.13 and 2.16 is _use_template_for_gpu (module-global
# lookup), so the attribute rebind covers both; the kernel.mm rebind is purely
# defensive (neither version binds is_big_gpu there). The overrides keep the
# .cache_clear interface the cached upstream functions expose; this one is
# uncached so clearing is a no-op.
def _clear_big_gpu_override() -> None:
    pass


_npu_is_big_gpu.cache_clear = _clear_big_gpu_override
_inductor_utils.is_big_gpu = _npu_is_big_gpu
_mm_mod = sys.modules.get("torch._inductor.kernel.mm")
if _mm_mod is not None and hasattr(_mm_mod, "is_big_gpu"):
    _mm_mod.is_big_gpu = _npu_is_big_gpu


@register_template_heuristic(persistent_tma_mm_template.uid, "npu")
class NPUTMATemplateConfigHeuristic(TMATemplateConfigMixin, NPUConfigHeuristic):
    """Persistent TMA MM template heuristic for NPU (mirrors the CUDA
    registration in heuristics/template/triton.py)."""


@register_template_heuristic(persistent_tma_mm_template.uid, "npu", op_name="addmm")
class NPUAddmmPersistentTMATemplateConfigHeuristic(
    AddMMConfigMixin, NPUTMATemplateConfigHeuristic
):
    """Addmm-scoped persistent TMA heuristic for NPU (mirrors
    CUDAAddmmPersistentTMATemplateConfigHeuristic)."""
