# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Copyright (c) 2013 the respective contributors
#
# Licensed under the Apache-2.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/pytorch/pytorch/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Based on triton_heuristics with NPU-specific heuristics. 2.7.1 migration: imports moved to
# torch._inductor.runtime.triton_heuristics; CachingAutotuner.__init__ gains optimize_mem/
# filename/reset_to_zero_arg_names; _precompile_config returns TritonCompileResult (NPU
# launcher subclassed); cached_autotune uses AutotuneCache; autotune_hints_to_configs &
# disable_pointwise_autotuning need new params; GPUTarget takes 3 args; device is DeviceProperties.

import copy
import contextvars
import functools
import hashlib
import logging
import math
import operator
import os
import time
from . import config as ncfg
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, List, Optional, Tuple

import torch
import torch_npu  # noqa: F401

from torch._inductor import config
from torch_npu._compat.inductor import pop_compiled_triton_kernel_loader

from torch._inductor.runtime.hints import (
    DeviceProperties,
    HeuristicType,
    ReductionHint,
    TileHint,
)
from .device_props import get_npu_vector_core_count, get_npu_ub_size_bytes
from . import device_props
from .compat import IS_TRITON_36_PLUS
from .launcher_codegen import _gen_grid_code, _gen_launcher_code
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    TritonCompileResult,
    autotune_hints_to_configs,
    filter_reduction_configs_for_determinism,
    triton_config_reduction,
    get_first_attr,
)
from torch._inductor.runtime.autotune_cache import AutotuneCache
from torch._inductor.runtime.triton_compat import (
    ASTSource,
    Config,
    GPUTarget,
    knobs,
)
from torch._inductor.triton_bundler import TritonBundler
# 2.13.0: upstream triton_compat removed cc_warp_size; warp_size now uses the
# DeviceProperties.warp_size field (None on NPU -> falls back to 32), matching the
# upstream triton_heuristics GPUTarget construction.
from torch._inductor.runtime.runtime_utils import ceildiv, get_max_y_grid, next_power_of_2, triton_hash_to_path_key

import triton

from .static_launcher import NPUStaticTritonCompileResult
from .persistent_reduction_limits import persistent_reduction_rblock

log = logging.getLogger(__name__)

# UB footprint per mix-order tile element (fp32 accumulator, accumulator of
# squares and the staged rowsums). 192 KiB / 24 B = 8192 elements, the tile the
# 910B4 probe validated; the budget is derived from the real device UB size so
# a 256 KiB UB (Ascend950) simply allows a larger XBLOCK.
_MIX_ORDER_UB_BYTES_PER_ELEM = 24


# mspti device-time autotune benchmark. The default event bench (_do_bench_npu) times
# back-to-back host launches; for small kernels host dispatch (~90-220us) exceeds device time
# (~20-40us), so elapsed_time measures HOST rate → rankings meaningless (a 19.9us kernel
# reported as 223us). mspti's KernelMonitor reads true on-device duration via hardware callback
# (19.88us). Needs libmspti.so in LD_PRELOAD + the mspti package, else keeps the event path.
try:
    from mspti import KernelMonitor as _MsptiKernelMonitor
except Exception:
    _MsptiKernelMonitor = None


def _runtime_config(inductor_meta, name):
    saved = (inductor_meta or {}).get("npu_backend_config", {})
    return saved[name] if name in saved else getattr(ncfg, name)


def _mspti_autotune_enabled():
    """mspti device-time bench is usable iff the package imports AND
    libmspti.so is preloaded (the monitor is a silent no-op otherwise, which
    would yield zero records and a false fallback)."""
    if not ncfg.autotune_mspti:
        return False
    if _MsptiKernelMonitor is None:
        return False
    return "libmspti.so" in os.environ.get("LD_PRELOAD", "")


# Warn-once guard for the event-autotune fallback. The event path times host launches, so
# for small kernels its rankings are unreliable and autotune may pick a slower config. Surface
# that ONCE per process (not per kernel, to avoid flooding) and only when the fallback fires.
_warned_event_fallback = False


def _reason_no_mspti():
    """Why the mspti device-time path is unavailable, for the fallback warning."""
    if not ncfg.autotune_mspti:
        return "NPU_AUTOTUNE_MSPTI=0"
    if _MsptiKernelMonitor is None:
        return "mspti python package not importable"
    if "libmspti.so" not in os.environ.get("LD_PRELOAD", ""):
        return "libmspti.so not in LD_PRELOAD"
    return "mspti device-time bench failed at runtime"


def enable_mspti_autotune():
    """Make torch_npu's mspti autotune-benchmark path usable with no shell setup.

    The mspti path gives per-kernel device time during autotuning (far more
    accurate than wall-clock on tiny NPU kernels) but requires libmspti.so resident
    before KernelMonitor.start(), and torch_npu guards on the LD_PRELOAD string.
    LD_PRELOAD can't be set post-loader, so: ctypes dlopen the lib RTLD_GLOBAL (what
    actually makes the callbacks fire), then append its path to LD_PRELOAD to pass
    the string guard. Path follows the active CANN. Loading is cheap and dormant.
    Best-effort: any failure falls back to the PTA profiler.
    """
    if not ncfg.enable_mspti:
        return
    if "libmspti.so" in os.getenv("LD_PRELOAD", ""):
        return  # already preloaded; nothing to do
    ascend_home = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
    if not ascend_home:
        return
    lib_path = os.path.join(ascend_home, "tools", "mspti", "lib64", "libmspti.so")
    if not os.path.exists(lib_path):
        return
    try:
        import ctypes
        # Keep a ref alive for the process lifetime so it is never unloaded.
        global _NPU_LIBMSPTI_HANDLE
        _NPU_LIBMSPTI_HANDLE = ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return
    _pre = os.environ.get("LD_PRELOAD", "")
    os.environ["LD_PRELOAD"] = f"{lib_path}:{_pre}" if _pre else lib_path


def _mspti_bench_calls(calls, run_one, warmup, active, device_interface,
                       filter_prefix="triton"):
    """Time each launcher's device kernel via one mspti monitor session.

    ``calls`` is the list of runnable launchers; ``run_one(launcher)`` performs
    exactly one measured launch (clone already bound). Launches run in order and
    the per-stream FIFO guarantees records arrive in launch order, so the flat
    duration list slices cleanly into ``(warmup+active)`` chunks per launcher.
    Only kernels whose name starts with ``filter_prefix`` are counted, dropping
    the ``reset_to_zero`` / ``zero_()`` memset kernels that fire between launches.

    Returns a list of median device-us per launcher, or None if the record
    count does not match expectation (caller then falls back to event timing).
    """
    durations_ns = []

    def callback(data):
        name = getattr(data, "name", None)
        if name and name.startswith(filter_prefix):
            durations_ns.append(data.end - data.start)

    monitor = _MsptiKernelMonitor()
    device_interface.synchronize()
    monitor.start(callback)
    try:
        for launcher in calls:
            for _ in range(warmup + active):
                run_one(launcher)
        device_interface.synchronize()
    finally:
        monitor.stop()

    expected = len(calls) * (warmup + active)
    if len(durations_ns) != expected:
        log.debug("[AUTOTUNE][mspti] record count %s != expected %s; falling back to event timing.",
                  len(durations_ns), expected)
        return None

    per_launcher = []
    for i in range(len(calls)):
        chunk = durations_ns[i * (warmup + active):(i + 1) * (warmup + active)]
        active_chunk = sorted(chunk[warmup:])  # drop warmup, use median
        med_ns = active_chunk[len(active_chunk) // 2] if active_chunk else float("inf")
        # Timings dict is in MILLISECONDS (matches _do_bench_npu / event path).
        per_launcher.append(med_ns / 1e6)
    return per_launcher


# 2.13: upstream removed the module-level `disable_pointwise_autotuning` helper and inlined
# `not inductor_meta.get("autotune_pointwise", True)` at every call site. The fork keeps a
# single overridable gate (__init__ rebinds this name so use_deterministic_algorithms doesn't
# lock every autotuned kernel to its default tile — autotune nondeterminism is timing-only).
# Keep the same name/semantics so the override point survives.
def disable_pointwise_autotuning(inductor_meta):
    return not inductor_meta.get("autotune_pointwise", True)


def _is_constexpr_signature_error(e: BaseException) -> bool:
    """The ONE ValueError that is a skippable autotune candidate: triton's
    ASTSource validates every Config constexpr against the kernel signature
    and raises "'<name>' is not in list" for fold candidates whose kernel
    body folds inline (no declared constexpr). A blanket ValueError catch
    would swallow real codegen bugs, so only this exact shape is
    candidate-level; both the serial and the parallel precompile paths must
    discriminate identically."""
    return isinstance(e, ValueError) and "is not in list" in str(e)


def _fmt_config(cfg):
    try:
        return (f"kwargs={dict(cfg.kwargs)} warps={getattr(cfg, 'num_warps', None)} "
                f"stages={getattr(cfg, 'num_stages', None)}")
    except Exception:
        return str(cfg)


class NPUTritonCompileResult(TritonCompileResult):
    """
    Subclass TritonCompileResult to inject the NPU-specific launcher.
    Uses the standard runner() dispatch path (same as torch_npu) so that
    profilers (e.g. msprof) can capture kernel execution records via launch
    hooks.
    """

    def make_launcher(self):
        from torch._inductor.runtime.triton_heuristics import (
            config_to_dict,
        )

        cfg = self.config
        compile_meta = self.compile_meta
        binary = self.kernel
        fn = binary.src.fn

        binary._init_handles()

        known_constants = {
            arg for i, arg in enumerate(fn.arg_names) if i in fn.constexprs
        }
        none_args = {
            k
            for k, v in compile_meta["constants"].items()
            if v is None and k not in known_constants
        }
        none_args -= set(compile_meta["signature"].keys())

        if IS_TRITON_36_PLUS:
            call_args = list(fn.arg_names)
            def_args = list(fn.arg_names)
            # Config constants (the constexprs in fn.constexprs -- XBLOCK/YBLOCK/
            # ZBLOCK/R0_BLOCK -- plus the implicit num_warps/num_stages) are baked
            # into the compiled kernel from the chosen Config, NOT passed by the
            # launcher caller: the generated wrapper calls kernel.run(ptrs, xnumel,
            # stream=...) with no block sizes. Exclude them from def_args and splice
            # their literal value into call_args. Mirrors upstream triton_heuristics
            # _get_arg_lists implicit_constants; without it the launcher signature
            # requires e.g. XBLOCK that the caller never passes ("launcher() missing
            # 1 required positional argument: 'XBLOCK'").
            implicit_constants = {"num_warps", "num_stages"} | set(known_constants)
            implicit_constants &= set(compile_meta["constants"].keys())
            if implicit_constants:
                # Both def_args (launcher Python signature) and call_args (passed to
                # the ascend C runner and to bin.launch_metadata) must drop the config
                # constants: the caller never passes them (def_args), and the ascend C
                # launch wrapper takes only runtime args, not constexprs -- including
                # them raises "function takes exactly N arguments (N+1 given)". Mirrors
                # the non-attrs_dict branch's `i not in fn.constexprs` filter.
                def_args = [
                    arg for arg in def_args if arg not in implicit_constants
                ]
                call_args = [
                    arg for arg in call_args if arg not in implicit_constants
                ]
        else:
            call_args = [
                arg
                for i, arg in enumerate(fn.arg_names)
                if i not in fn.constexprs and arg not in none_args
            ]
            cfg_dict = config_to_dict(cfg)
            def_args = [
                name
                for name in fn.arg_names
                if name not in cfg_dict and name not in none_args
            ]

        binary_shared = (
            binary.shared if hasattr(binary, "shared") else binary.metadata.shared
        )

        # Keep a single normalization implementation for both launcher entry
        # points. The shared helper's namedtuple check is the guard the
        # launcher contract above is stated against, so this site must not
        # carry a second, looser duck-typed guard of its own.
        from torch_npu._inductor.runtime.triton_heuristics import (
            _normalize_npu_packed_metadata,
        )

        _normalize_npu_packed_metadata(binary)

        # triton-ascend >= 3.6 (vendored core >= 3.5.0) moved launch hooks off the
        # CompiledKernel class attribute onto knobs.runtime.* (HookChain). IS_TRITON_36_PLUS's
        # probe includes the knobs import, so knobs is not None in that branch.
        if IS_TRITON_36_PLUS:
            launch_enter = knobs.runtime.launch_enter_hook
            launch_exit = knobs.runtime.launch_exit_hook
        else:
            # legacy (triton-ascend 3.2.x): hooks are CompiledKernel class attributes
            launch_enter = binary.__class__.launch_enter_hook
            launch_exit = binary.__class__.launch_exit_hook

        scope = {
            "grid_meta": cfg.kwargs,
            "bin": binary,
            "launch_enter_hook": launch_enter,
            "launch_exit_hook": launch_exit,
            "metadata": (
                binary.packed_metadata
                if hasattr(binary, "packed_metadata")
                else binary.metadata
            ),
            "shared": binary_shared,
            "num_warps": (
                binary.num_warps
                if hasattr(binary, "num_warps")
                else binary.metadata.num_warps
            ),
            "cta_args": (
                (
                    binary.num_ctas,
                    *get_first_attr(binary, "cluster_dims", "clusterDims"),
                )
                if hasattr(binary, "num_ctas")
                else (
                    (binary.metadata.num_ctas, *binary.metadata.cluster_dims)
                    if hasattr(binary, "metadata")
                    else ()
                )
            ),
            "function": get_first_attr(binary, "function", "cu_function"),
            "runner": get_first_attr(binary, "run", "c_wrapper"),
        }

        # Per-launch host path selection. binary.run is Triton-Ascend's NPULauncher wrapper
        # (its __call__ adds a frame + profiler-flag store per launch, ~1.4us). Two bare C
        # entries from the .so: fast_launch (METH_FASTCALL, no tuple parse/frame, still takes
        # tensors so msprof shape works, declines with -1 under a launch hook → fall back) and
        # launch (METH_VARARGS fallback). TRITON_REGISTER_TENSOR_MSPROF keeps the full wrapper.
        _runner = scope["runner"]
        _msprof_tensor = os.getenv(
            "TRITON_REGISTER_TENSOR_MSPROF", "false"
        ).lower() in ("true", "1")
        _fast = None if _msprof_tensor else getattr(_runner, "fast_launch", None)
        _slow = getattr(_runner, "launch", None)
        if _fast is not None and _slow is not None:
            scope["runner"] = _fast
            scope["slow_runner"] = _slow
            use_fast = True
        elif (not _msprof_tensor) and _slow is not None:
            scope["runner"] = _slow
            use_fast = False
        else:
            use_fast = False  # keep the NPULauncher wrapper (msprof-tensor path)

        # Pointer args: fast-ptr passes the raw int device pointer (arg.data_ptr()) so C
        # getPointer hits its PyLong_Check fast branch, not a tensor.data_ptr() call per tensor
        # per launch (~0.5us/tensor). None-guarded (int 0 == nullptr).
        #
        # NOT safe under msprof profiling: when __MsprofFlagL1 is set the C launch() calls
        # _get_tensor_shape(arg) -> arg.size() on every pointer arg to report shapes. On an int
        # that raises AttributeError, which _get_tensor_shape leaves pending and launch()'s
        # trailing PyErr_Occurred() turns into a hard launch abort ('int' object has no
        # attribute 'size'). The launcher body is generated statically at precompile time, but
        # profiling is toggled at runtime, so a statically-baked int cannot coexist with a
        # runtime-enabled shape report. Default OFF so the launcher always passes tensor objects
        # (the original, profiling-safe path). Set TRITON_FAST_PTR=1 only when you know profiling
        # is disabled for the whole run and want the per-launch attribute-walk saving.
        _fast_ptr = os.getenv("TRITON_FAST_PTR", "false").lower() in ("true", "1")
        if _fast_ptr:
            signature = compile_meta.get("signature", {}) or {}

            def _to_ptr(arg):
                ty = signature.get(arg)
                if isinstance(ty, str) and ty.startswith("*"):
                    return f"({arg}.data_ptr() if {arg} is not None else 0)"
                return arg

            launch_call_args = [_to_ptr(a) for a in call_args]
        else:
            launch_call_args = call_args

        # fast_launch (FASTCALL) expects the launch_metadata-style fixed-arg order (grid_0/1/2,
        # stream, function, metadata, launch_metadata, enter/exit hooks, *kernel_args) —
        # identical to runner_args in the hasattr(binary,"launch_metadata") branch below, so
        # there fast_args is just runner_args. The legacy branch uses a different layout
        # fast_launch rejects, so disable the fast path there and use the slow runner.
        fast_args = None
        if not hasattr(binary, "launch_metadata"):
            if use_fast:
                # Fast entry can't accept this layout; revert to the slow runner.
                use_fast = False
                scope["runner"] = _slow
            runner_args = [
                "grid_0",
                "grid_1",
                "grid_2",
                "num_warps",
                "*cta_args",
                "shared",
                "stream",
                "function",
                "launch_enter_hook",
                "launch_exit_hook",
                "metadata",
                *launch_call_args,
            ]
        else:
            launch_metadata = (
                f"bin.launch_metadata((grid_0, 1, 1), stream, {', '.join(call_args)})"
                if launch_enter else "None"
            )
            runner_args = [
                "grid_0",
                "grid_1",
                "grid_2",
                "stream",
                "function",
                "metadata",
                launch_metadata,
                "launch_enter_hook",
                "launch_exit_hook",
                *launch_call_args,
            ]
            # fast_launch takes the same fixed-arg order; reuse it verbatim.
            if use_fast:
                fast_args = list(runner_args)

        if "extra_launcher_args" in self.inductor_meta:
            def_args = [*def_args, *self.inductor_meta["extra_launcher_args"]]

        grid_lines = _gen_grid_code(
            scope, def_args, fn.arg_names, cfg, self.inductor_meta,
            num_cores=get_npu_vector_core_count(),
            is_a5=bool(self.inductor_meta.get("npu_dispatch_recipe")) and device_props.is_a5(),
        )

        # Per-launch host cost reduction: the launcher body runs on every enqueue, and
        # CPython resolves every free name in runner_args / grid_0_expr via LOAD_GLOBAL. All
        # of them (runner, function, metadata, hooks, num_warps, shared, cta_args, bin, and
        # the max/min builtins) are loop-invariant, so bind them as keyword-default params to
        # compile as LOAD_FAST. Defaults captured once at def time — a pure bytecode win.
        invariant_names = [
            "runner", "slow_runner", "function", "metadata",
            "launch_enter_hook", "launch_exit_hook",
            "num_warps", "shared", "cta_args", "bin",
            "max", "min", "_grid_cache",
        ]
        if use_fast and fast_args is not None:
            # Hot path: call the FASTCALL ``fast_launch``. It returns None on a
            # real launch and a non-None sentinel (-1) only when it declined
            # because a launch hook is present — then route through the slow
            # ``launch`` (bound as ``slow_runner``), which runs the hooks.
            call_lines = [
                f"    if runner({', '.join(fast_args)}) is not None:",
                f"        slow_runner({', '.join(runner_args)})",
            ]
        else:
            call_lines = [
                f"    runner({', '.join(runner_args)})",
            ]
        launcher = _gen_launcher_code(
            scope, def_args, runner_args, grid_lines,
            bound_names=invariant_names, call_lines=call_lines,
        )
        launcher.config = cfg
        launcher.runnable = True
        launcher.n_regs = getattr(binary, "n_regs", None)
        launcher.n_spills = getattr(binary, "n_spills", None)
        launcher.shared = binary_shared
        binary_hash = getattr(binary, "hash", None)
        launcher.cache_hash = (
            triton_hash_to_path_key(binary_hash) if binary_hash is not None else None
        )
        launcher.store_cubin = self.inductor_meta.get("store_cubin", False)
        if launcher.store_cubin:
            launcher.fn = fn
            launcher.bin = binary
            if IS_TRITON_36_PLUS:
                cfg_dict = config_to_dict(cfg)
                def_args = [x for x in def_args if x not in cfg_dict]
                call_args = [
                    x
                    for x in call_args
                    if compile_meta["signature"].get(x, "constexpr") != "constexpr"
                    and x not in none_args
                ]
            launcher.def_args = def_args
            launcher.call_args = call_args
        return launcher


class NPUConfig(Config):
    """Preserve backend compile options across deepcopy and static snapshots."""

    def __setstate__(self, state):
        restore = getattr(super(), "__setstate__", None)
        if restore is None:
            self.__dict__.update(state)
        else:
            restore(state)
        self.extra_options = state.get("extra_options")

    @classmethod
    def from_config(cls, cfg):
        if isinstance(cfg, cls):
            return cfg
        result = cls.__new__(cls)
        result.__dict__.update(copy.deepcopy(vars(cfg)))
        return result


class NPUCachingAutotuner(CachingAutotuner):
    def __init__(
        self,
        fn,
        triton_meta,
        configs,
        save_cache_hook,
        mutated_arg_names,
        optimize_mem,
        heuristic_type,
        size_hints=None,
        inductor_meta=None,
        custom_kernel=False,
        filename=None,
        reset_to_zero_arg_names=None,
    ):
        super().__init__(
            fn,
            triton_meta,
            [NPUConfig.from_config(cfg) for cfg in configs],
            save_cache_hook,
            mutated_arg_names,
            optimize_mem,
            heuristic_type,
            size_hints=size_hints,
            inductor_meta=inductor_meta,
            custom_kernel=custom_kernel,
            filename=filename,
            reset_to_zero_arg_names=reset_to_zero_arg_names,
        )

    def recheck_autotune_cache(self, reload_kernel_from_src):
        """Select a saved NPU winner before upstream materializes launchers."""
        from torch._inductor.runtime.cache_dir_utils import cache_dir

        if not self.is_statically_launchable():
            raise AssertionError("Expected statically launchable kernel")
        self.save_cache_hook = None
        self.autotune_cache_info = {"autotune_cache_state": "miss"}
        original = getattr(self, "_npu_autotune_configs", None)
        # Old static snapshots cannot recover the original candidate identity
        # from the successful subset. They may execute/retune that subset, but
        # must not read or overwrite a cache using an invented identity.
        if original is None:
            return
        if (
            (len(original) <= 1 and not self.inductor_meta.get("coordinate_descent_tuning"))
            or not _npu_autotune_cache_enabled(self.inductor_meta, self.heuristic_type)
        ):
            self.autotune_cache_info["autotune_cache_state"] = "disabled"
            return
        relative = getattr(self, "_npu_cache_relative_filename", None)
        if relative is None:
            # Hand-written kernels can live outside Inductor's cache tree.
            # Use the source loader's current filename rather than guessing it.
            filename = reload_kernel_from_src().filename
        else:
            filename = os.path.join(cache_dir(), relative)
        self.filename = filename
        cache = _create_npu_autotune_cache(
            original, filename, self.inductor_meta, self.heuristic_type
        )
        if cache is None:
            self.autotune_cache_info["autotune_cache_state"] = "disabled"
            return
        self.save_cache_hook = cache.save
        best = _read_npu_autotune_cache(cache, self.inductor_meta, original)
        if best is not None and _fulltile_x0_reject(
            best, getattr(self, "triton_meta", None), self.inductor_meta, self.heuristic_type
        ):
            # Cached winner outside the admitted set: fall back to normal
            # tuning instead of narrowing to a reviving candidate. A
            # contract-pinned winner (permute-gather pin, min_xblock floor
            # with no legal replacement) is kept -- dropping it would break
            # the caller's contract, see _fulltile_x0_contract_keeps.
            best = None
        if best is None:
            return
        key = _npu_config_key(best)
        for result in self.compile_results:
            if _npu_config_key(result.config) == key:
                result.config.found_by_coordesc = getattr(best, "found_by_coordesc", False)
                self.compile_results = [result]
                self.autotune_cache_info = {
                    "autotune_cache_state": "hit",
                    "best_config": key,
                }
                return
        # A valid cached winner may be absent from this snapshot. Keep the
        # available candidates for normal tuning; don't claim a binary hit.
        self.autotune_cache_info["autotune_cache_state"] = "winner_missing"

    def _npu_arg_names(self):
        """Positional argument names for the compiled kernel.

        The base ``CachingAutotuner`` does not expose an ``arg_names``
        attribute; the canonical source is the ordered keys of the triton
        signature (the same source upstream uses for its debug-mode kernel
        kwargs). Fall back to the JITFunction's ``arg_names`` and finally to an
        empty list so the NaN scan degrades to positional labels rather than
        raising.
        """
        names = list(self.triton_meta.get("signature", {}).keys())
        if names:
            return names
        return list(getattr(self.fn, "arg_names", ()) or ())

    def save_gpu_kernel(self, stream, launcher):
        """Use the default NPU autotuner's existing NPUBIN cache format."""
        from torch_npu._inductor.runtime.triton_heuristics import (
            NPUCachingAutotuner as DefaultNPUCachingAutotuner,
        )

        if not hasattr(self, "runtime_block_arg_names"):
            self.runtime_block_arg_names = ()
            self.best_runtime_blocks = ()
        if not hasattr(self, "compiled_candidate_entries"):
            self.compiled_candidate_entries = ()
        DefaultNPUCachingAutotuner.save_npu_kernel(self, stream, launcher)

    def run(self, *args, stream, benchmark_run=False, **kwargs):
        # First call: precompile + autotune
        if len(self.launchers) != 1:
            if len(self.launchers) == 0:
                self.precompile()
            if len(self.launchers) > 1:
                self.autotune_to_one_config(*args, **kwargs)

        # Run coordinate descent after regular autotune, following upstream.
        if not getattr(
            self.launchers[0].config, "found_by_coordesc", False
        ) and self.inductor_meta.get("coordinate_descent_tuning", False):
            # Reapply boundary casts to the coordinate descent winner.
            self.launchers = [
                self._wrap_downcast(
                    self.coordinate_descent_tuning(self.launchers[0], *args, **kwargs)
                )
            ]

        (launcher,) = self.launchers
        # Replace any benchmark kernel with the final winner on the first real run.
        if launcher.store_cubin and (not benchmark_run or not self.cuda_kernel_saved):
            self.save_gpu_kernel(stream, launcher)
        # Register reused and single-config kernels in each active bundle.
        if TritonBundler._entries is not None:
            TritonBundler.put(launcher.cache_hash, int(self.triton_meta.get("device") or 0))
            if hasattr(TritonBundler, "put_winner"):
                TritonBundler.put_winner(launcher.cache_hash)
        result = launcher(*args, **kwargs, stream=stream)
        if not benchmark_run and not launcher.store_cubin:
            cached = self._build_fast_launcher(launcher)
            self._cached_launcher = cached if cached is not None else launcher
            self.run = self._make_fast_run(launcher, self._cached_launcher)
        return result

    def _make_fast_run(self, launcher, cached):
        """Bind steady-state dispatch to the selected launcher."""
        launchers = self.launchers

        def fast_run(*args, stream, benchmark_run=False, **kwargs):
            # Rebuilt launchers need a new fast entry point.
            if self.launchers is not launchers:
                del self.run
                self._cached_launcher = None
                return self.run(
                    *args, stream=stream, benchmark_run=benchmark_run, **kwargs
                )
            if TritonBundler._entries is not None:
                TritonBundler.put(launcher.cache_hash, int(self.triton_meta.get("device") or 0))
                if hasattr(TritonBundler, "put_winner"):
                    TritonBundler.put_winner(launcher.cache_hash)
            if benchmark_run or kwargs:
                return launcher(*args, **kwargs, stream=stream)
            return cached(*args, stream=stream)

        return fast_run

    def prepare_for_pickle(self):
        # The instance-bound closure is local and retains its loaded kernel.
        self.__dict__.pop("run", None)
        return super().prepare_for_pickle()

    def release_benchmark_artifacts(self):
        self.__dict__.pop("run", None)
        return super().release_benchmark_artifacts()

    def _wrap_downcast(self, launcher):
        """Apply the i64/fp64 -> i32/fp32 boundary casts to one launcher.

        Idempotent: a launcher that already carries the wrapper is returned as
        is, so callers can pass either a raw launcher or a wrapped one.
        """
        if getattr(launcher, "_npu_original_launcher", None) is not None:
            return launcher
        downcast_args = self.triton_meta.get("downcast_args")
        if not downcast_args:
            return launcher
        mutated = set(self.mutated_arg_names or ())
        return _wrap_launcher_with_downcast(
            launcher, downcast_args=downcast_args, mutated_arg_names=mutated
        )

    def _make_launchers(self):
        # Upstream's early return: launchers already built for these compile
        # results, so do not rebuild or double-wrap them.
        if len(self.launchers) == len(self.compile_results):
            return
        super()._make_launchers()
        self.launchers = [self._wrap_downcast(launcher) for launcher in self.launchers]

    def _build_fast_launcher(self, launcher):
        if not self.inductor_meta.get("use_fast_triton_launcher", config.use_fast_triton_launcher):
            return None
        from .static_launcher.fast_launcher import build_fast_launcher

        original = getattr(launcher, "_npu_original_launcher", launcher)
        if original is not launcher and not getattr(launcher, "_npu_downcast_wrapper", False):
            return None
        optimized = build_fast_launcher(original)
        if optimized is not None and original is not launcher:
            optimized = _wrap_launcher_with_downcast(
                optimized,
                downcast_args=self.triton_meta.get("downcast_args", {}),
                mutated_arg_names=set(self.mutated_arg_names or ()),
            )
        return optimized

    @staticmethod
    def _close_static_launcher(launcher) -> None:
        original = getattr(launcher, "_npu_original_launcher", launcher)
        CachingAutotuner._close_static_launcher(original)

    def is_statically_launchable(self):
        return bool(self.compile_results) and all(
            isinstance(result, NPUStaticTritonCompileResult)
            for result in self.compile_results
        )

    def prepare_for_caching(self) -> None:
        # TritonBundler stores the npubin as a separate cache artifact. Match
        # the community static launcher and avoid duplicating large binaries in
        # the pickled autotuner unless the shared fallback switch is enabled.
        if config.keep_static_cubin_raw:
            return
        for result in self.compile_results:
            if isinstance(result, NPUStaticTritonCompileResult):
                result.kernel.npubin_raw = None

    def _release_static_launchers_except(self, keep_launcher) -> None:
        for launcher in self.launchers:
            if launcher is not keep_launcher:
                self._close_static_launcher(launcher)
        if not getattr(keep_launcher, "_is_static", False):
            return
        keep_hash = getattr(keep_launcher, "cache_hash", None)
        if keep_hash is None:
            return
        keep_results = [
            result
            for result in self.compile_results
            if isinstance(result, NPUStaticTritonCompileResult)
            and triton_hash_to_path_key(result.kernel.hash) == keep_hash
        ]
        if len(keep_results) != 1:
            return
        for result in self.compile_results:
            if result is not keep_results[0] and isinstance(
                result, NPUStaticTritonCompileResult
            ):
                result.kernel.close()
        self.compile_results = keep_results

    def _partition_configs_by_tier(self, configs):
        """Split configs into (primary, fallback) tiers by tile size.

        Primary: large tile (product of all BLOCK kwargs >= PRIMARY_TILE_MIN)
        with reasonable num_warps (>= PRIMARY_WARPS_MIN). These are the
        configs that have a real chance of winning autotune — they cover
        enough work per launch to amortize per-launch overhead and use
        enough warps to keep the vector unit busy.

        Fallback: anything below the threshold (tiny tiles, low num_warps).
        These exist as a defensive safety net but cost compile + bench time
        without ever winning when primary configs are usable. Only compile
        them when every primary config fails (typically UB overflow on
        giant fused kernels).

        TE combo kernels are exempt. Their candidate set is already narrow and
        hand-picked around the codegen-time default (three values, one step
        either side), so the 512 cut would drop 128 and 256 into the fallback
        tier and leave a single primary — the switch would then compile only
        512 and never benchmark the alternatives it exists to compare. Combo
        candidates are all primary.
        """
        inductor_meta = getattr(self, "inductor_meta", {}) or {}
        if inductor_meta.get("te_combo_meta") is not None:
            return list(configs), []
        PRIMARY_TILE_MIN = 512
        PRIMARY_WARPS_MIN = 4
        primary, fallback = [], []
        for cfg in configs:
            tile = 1
            for k, v in cfg.kwargs.items():
                if k.endswith("BLOCK") and isinstance(v, int) and v > 0:
                    tile *= v
            nwarps = getattr(cfg, "num_warps", 8) or 0
            if tile >= PRIMARY_TILE_MIN and nwarps >= PRIMARY_WARPS_MIN:
                primary.append(cfg)
            else:
                fallback.append(cfg)
        return primary, fallback

    def _compile_configs_batch(self, configs):
        """Compile a batch of configs (parallel where possible).

        Returns (compile_results, compile_failed, last_exc). Compile errors
        are caught per-config so a partial success still produces a usable
        list.
        """
        from triton.compiler.errors import MLIRCompilationError, CompilationError
        from triton.runtime.errors import OutOfResources
        from torch._inductor.async_compile import get_compile_threads

        compile_results = []
        compile_failed: List[Tuple[Config, Exception]] = []
        last_exc = None

        if not configs:
            return compile_results, compile_failed, last_exc

        kernel_name = self.inductor_meta.get("kernel_name", getattr(self.fn, "__name__", "triton_"))
        log.debug("[AUTOTUNE] %s: compiling %s config(s)", kernel_name, len(configs))
        for i, cfg in enumerate(configs):
            log.debug("  [COMPILE CANDIDATE %s] %s", i, _fmt_config(cfg))

        compile_threads = max(1, int(get_compile_threads()))

        if compile_threads <= 1 or len(configs) <= 1:
            for c in configs:
                try:
                    result = self._precompile_config(c)
                    compile_results.append(result)
                    log.debug("  [COMPILE OK] %s", _fmt_config(c))
                except _FulltileX0CandidateRejected as e:
                    log.debug("  [COMPILE FAIL] %s -> %s", _fmt_config(c), e)  # noqa: G200
                    compile_failed.append((c, e))
                    last_exc = e
                except (MLIRCompilationError, CompilationError) as e:
                    log.debug("  [COMPILE FAIL] %s -> %s: %s", _fmt_config(c), type(e).__name__, e)  # noqa: G200
                    log.debug("Skipping config %s due to compilation error: %s", c, e)  # noqa: G200
                    compile_failed.append((c, e))
                    last_exc = e
                except Exception as e:
                    # ValueError with the constexpr-signature shape ("'X' is
                    # not in list"): fold candidates whose kernel body folds
                    # inline must be skipped, not fail the whole compile. Any
                    # OTHER ValueError is a real codegen bug and must raise.
                    if isinstance(e, OutOfResources) or _is_constexpr_signature_error(e):
                        log.debug("  [COMPILE FAIL] %s -> %s: %s", _fmt_config(c), type(e).__name__, e)  # noqa: G200
                        compile_failed.append((c, e))
                        last_exc = e
                    else:
                        raise
            return compile_results, compile_failed, last_exc

        def _compile_one(cfg: Config):
            try:
                return self._precompile_config(cfg), None
            except _FulltileX0CandidateRejected as e:
                return None, e
            except (MLIRCompilationError, CompilationError, OutOfResources) as e:
                return None, e
            except ValueError as e:
                # Same discrimination as the serial loop: only the
                # constexpr-signature shape is candidate-level, every other
                # ValueError is a real codegen bug and propagates.
                if _is_constexpr_signature_error(e):
                    return None, e
                raise

        max_workers = min(compile_threads, len(configs))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Each candidate needs its own copy of the caller's config context.
            future_to_cfg = {
                executor.submit(contextvars.copy_context().run, _compile_one, c): c
                for c in configs
            }
            for future in as_completed(future_to_cfg):
                cfg = future_to_cfg[future]
                try:
                    result, exc = future.result()
                except Exception:
                    raise
                if result is not None:
                    compile_results.append(result)
                    log.debug("  [COMPILE OK] %s", _fmt_config(cfg))
                elif exc is not None:
                    log.debug("  [COMPILE FAIL] %s -> %s: %s", _fmt_config(cfg), type(exc).__name__, exc)
                    log.debug("Skipping config %s due to compilation error: %s", cfg, exc)
                    compile_failed.append((cfg, exc))
                    last_exc = exc
        return compile_results, compile_failed, last_exc

    def _precompile_worker(self):
        """Override to tolerate MLIRCompilationError / CompilationError (e.g. UB overflow).

        Upstream only catches OutOfResources / PTXASError.  On NPU, compilation
        failures such as UB overflow surface as MLIRCompilationError.  We skip
        those configs and only raise if *all* configs fail.
        """
        from torch._inductor.runtime.triton_heuristics import NoTritonConfigsError

        if self.compile_results:
            # Worker results must be registered in the main process's bundle.
            for result in self.compile_results:
                TritonBundler.put(
                    triton_hash_to_path_key(result.kernel.hash),
                    int(self.triton_meta.get("device") or 0),
                )
            return

        if self.launchers:
            raise RuntimeError("[triton_experimental] launchers must be empty before precompile")
        if not self.configs:
            raise NoTritonConfigsError("No triton configs are available")

        # Tier 1: compile + bench only the primary (large/reasonable) configs.
        # Small configs are deferred until every primary one fails, so we
        # don't burn compile/bench wall-clock on tiles that have no chance
        # of winning.
        primary, fallback = self._partition_configs_by_tier(self.configs)
        if log.isEnabledFor(logging.DEBUG):
            kernel_name = self.inductor_meta.get("kernel_name", "triton_")
            log.debug("[AUTOTUNE] %s: generated %s config(s), primary=%s, fallback=%s",
                      kernel_name, len(self.configs), len(primary), len(fallback))
            for i, cfg in enumerate(self.configs):
                tier = "primary" if cfg in primary else "fallback"
                log.debug("  [CONFIG %s %s] %s", i, tier, _fmt_config(cfg))
        if not primary:
            # No config met the primary threshold (e.g. tiny size_hints).
            # Treat the whole list as primary so we don't accidentally skip
            # everything.
            primary, fallback = list(self.configs), []

        compile_results, compile_failed, last_exc = self._compile_configs_batch(primary)

        # Tier 2: every primary config failed to compile (typical signature
        # of UB overflow on giant fused kernels). Now allow the small/low-
        # warps configs to compete.
        if not compile_results and fallback:
            log.warning(
                "All %d primary configs failed compile for kernel %s; "
                "trying %d small-tile fallback configs",
                len(primary),
                self.inductor_meta.get("kernel_name", "triton_"),
                len(fallback),
            )
            fb_results, fb_failed, fb_last_exc = self._compile_configs_batch(fallback)
            compile_results = fb_results
            compile_failed.extend(fb_failed)
            last_exc = fb_last_exc or last_exc

        if len(compile_results) == 0:
            fb_results, fb_last_exc = self._compile_small_block_fallback()
            if fb_results:
                log.warning(
                    "All initial configs failed; recovered %d small-block fallback "
                    "config(s) for kernel %s",
                    len(fb_results),
                    self.inductor_meta.get("kernel_name", "triton_"),
                )
                compile_results = fb_results
                last_exc = fb_last_exc or last_exc
            else:
                raise NoTritonConfigsError(
                    f"No valid triton configs. All configs failed compilation "
                    f"(including small-block fallback). "
                    f"Last error: {type(last_exc).__name__}: {last_exc}"
                )
        self.compile_results = compile_results
        self.configs = None

    def _compile_small_block_fallback(self):
        """Try a sweep of small XBLOCK/YBLOCK/ZBLOCK configs when every primary
        config fails to compile (typically UB overflow on giant fused kernels).

        We rebuild Configs from one of the failed configs as a template — that
        preserves backend compile options riding the Config.extra_options slot
        (``auto_blockify_size``) — but override the *_BLOCK kwargs with powers
        of two in [1, 4096]: mid-range tiles rescue kernels whose
        candidate budget was sized by pointer width (fp16 buffers, fp32
        compute), where every primary candidate exceeds UB and only small
        tiles used to survive.
        Reduction R*_BLOCK kwargs are left untouched (UB overflow is dominated
        by the pointwise tile; reduction tiles are sized differently).
        """
        from triton.compiler.errors import MLIRCompilationError, CompilationError
        from triton.runtime.errors import OutOfResources

        if not self.configs:
            return [], None

        triton_meta = getattr(self, "triton_meta", None)
        if (triton_meta or {}).get("npu_permute_gather"):
            # The gather rewrite is validated against exactly one pinned
            # (XBLOCK, R0_BLOCK) pair; arbitrary sweep tiles have
            # real_block_row != 1 and would silently miscompile the gather.
            # Keep the original compile failure instead of sweeping around
            # the pin.
            return [], None

        template = self.configs[0]
        block_keys = [k for k in template.kwargs if k.endswith("BLOCK")
                      and not k.startswith("R")]
        if not block_keys:
            return [], None

        size_hint_for_key = {}
        if self.size_hints:
            for k in block_keys:
                axis = k[:-len("BLOCK")].lower()
                hint = self.size_hints.get(axis)
                if isinstance(hint, int) and hint > 0:
                    size_hint_for_key[k] = hint

        sweep_ceiling = 4096 if len(block_keys) == 1 else 256
        # rmch 12-25: applying the same ceiling to every axis of a multi-axis
        # kernel builds (512,512)..(4096,4096) tiles that are guaranteed
        # UB-overflow candidates and only burn failed compiles. The mid-range
        # rescue targets 1D pointwise tiles; multi-axis fallbacks keep the
        # 256 per-axis ceiling (block product still reaches 65536).
        small_blocks = [b for b in
                        (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
                        if b <= sweep_ceiling]

        def _cap(key, val):
            hint = size_hint_for_key.get(key)
            if hint is None:
                return val
            return min(val, max(1, hint))

        seen = set()
        candidates = []
        for primary in small_blocks:
            cfg_kwargs = dict(template.kwargs)
            cfg_kwargs[block_keys[0]] = _cap(block_keys[0], primary)
            for k in block_keys[1:]:
                cfg_kwargs[k] = _cap(k, primary)
            key = tuple(sorted((k, cfg_kwargs[k]) for k in block_keys))
            if key in seen:
                continue
            seen.add(key)
            fallback_cfg = Config(
                cfg_kwargs,
                num_warps=getattr(template, "num_warps", 8),
                num_stages=getattr(template, "num_stages", 1),
            )
            template_extra = getattr(template, "extra_options", None)
            if template_extra:
                fallback_cfg.extra_options = template_extra
            candidates.append(fallback_cfg)

        # The small-block sweep rebuilds from arbitrary powers of two; drop
        # candidates via the shared contract-aware admission (TE-op kernels,
        # see _fulltile_x0_dangerous) so the failure path cannot reintroduce
        # a full-tile x0 candidate, and drop candidates that violate the
        # codegen-pinned min_xblock floor (the sweep must not produce configs
        # the pin forbids -- previously it silently did, leaving only
        # floor-violating tiles after the danger filter). No seed synthesis
        # here: this sweep is already the last-resort path, and an empty
        # result keeps the original compile failure semantics.
        inductor_meta = getattr(self, "inductor_meta", None)
        heuristic_type = getattr(self, "heuristic_type", None)
        min_xblock = (inductor_meta or {}).get("min_xblock")

        def _floor_violation(cfg):
            if not isinstance(min_xblock, int):
                return False
            xb = cfg.kwargs.get("XBLOCK") if isinstance(cfg.kwargs, dict) else None
            return isinstance(xb, int) and xb < min_xblock

        candidates = [
            cfg for cfg in candidates
            if not _fulltile_x0_reject(
                cfg, triton_meta, inductor_meta, heuristic_type
            )
            and not _floor_violation(cfg)
        ]
        if not candidates:
            return [], None

        results = []
        last_exc = None
        for cfg in candidates:
            try:
                results.append(self._precompile_config(cfg))
            except _FulltileX0CandidateRejected as e:
                last_exc = e
                log.debug("Fallback config rejected by the fulltile-x0 admission: %s", e)  # noqa: G200
            except (MLIRCompilationError, CompilationError, OutOfResources) as e:
                last_exc = e
                log.debug("Fallback config %s also failed: %s", cfg, e)  # noqa: G200
        return results, last_exc

    def _precompile_config(self, cfg: Config):
        # Choke point shared by the regular candidate compile, the small-block
        # sweep and coordinate descent: coordinate-descent neighbours are
        # generated upstream (e.g. seed XBLOCK=2 -> neighbours 4 and 1) and
        # never pass through the candidate-list filters, so a dangerous
        # non-contract candidate must be refused here rather than compiled.
        # Upstream's coordesc benchmark wrapper catches every Exception and
        # skips the neighbour; the compile loops below treat it as a
        # candidate-level failure.
        if _fulltile_x0_reject(
            cfg, self.triton_meta, self.inductor_meta, self.heuristic_type
        ):
            raise _FulltileX0CandidateRejected(
                "candidate trips the probed fulltile-x0 compiler abort "
                f"and is not contract-protected: {_fmt_config(cfg)}"
            )
        cfg = NPUConfig.from_config(cfg)
        compile_meta = copy.deepcopy(self.triton_meta)

        cfg_kwargs = cfg.kwargs
        # Only kernel-declared constexprs may enter ASTSource constants. A
        # cache-loaded Config (read_best -> _load_cached_autotuning) can carry
        # foreign bookkeeping keys inside kwargs; triton's ast_to_ttir validates
        # every constants key against the kernel signature and rejects the rest
        # ("'X' is not in list"), killing every config at once. Filter at the
        # boundary so a dirty Config degrades to its constexpr payload only.
        constexpr_names = {self.fn.arg_names[i] for i in self.fn.constexprs}
        compile_meta["constants"].update(
            {k: v for k, v in cfg_kwargs.items() if k in constexpr_names}
        )
        for i in self.fn.constexprs:
            arg_name = self.fn.arg_names[i]
            if arg_name not in compile_meta["constants"] and arg_name in (
                "num_warps",
                "num_stages",
            ):
                compile_meta["constants"][arg_name] = getattr(cfg, arg_name)
        compile_meta["num_warps"] = cfg.num_warps
        compile_meta["num_stages"] = cfg.num_stages
        # triton's opt.debug is used by the ascend backend ONLY to emit dump
        # spew (Dumping intermediate results / precompiled.h / launcher.cxx /
        # [DEBUG] cmd_list); the indirect-indexing assert it normally gates is a
        # CUDA-side injection that NPU's aiv vector kernels don't use. So default
        # it off to keep compiles quiet, and reopen with NPU_TRITON_DEBUG=1.
        compile_meta["debug"] = (
            self.inductor_meta.get("assert_indirect_indexing", True)
            and not self.inductor_meta.get("is_hip", False)
            and _runtime_config(self.inductor_meta, "triton_debug")
        )

        # 2.7.1: device_type/cc come from device_props
        compile_meta["device_type"] = self.device_props.type
        compile_meta["cc"] = self.device_props.cc

        from torch._inductor.runtime import triton_helpers
        triton_helpers.set_driver_to_gpu()

        if not ASTSource:
            raise RuntimeError("Installed triton version too old, please upgrade")

        compile_args = (
            ASTSource(
                self.fn,
                compile_meta["signature"],
                compile_meta["constants"],
                compile_meta["configs"][0],
            ),
        )

        # 2.7.1: GPUTarget takes 3 args; force NPU vector kernel generation
        # 2.13.0: warp_size = device_props.warp_size or 32 (same idiom as upstream
        # triton_heuristics). Avoid cc_warp_size (removed in 2.13.0 release triton_compat)
        # and warp_size_or_default (absent on 2.13.0.dev DeviceProperties); the warp_size
        # field exists in both versions and is None on NPU -> falls back to 32.
        target = GPUTarget(
            compile_meta["device_type"],
            compile_meta["cc"],
            self.device_props.warp_size or 32,
        )

        options = {
            "num_warps": compile_meta["num_warps"],
            "num_stages": compile_meta["num_stages"],
            "debug": compile_meta["debug"],
            "sanitize_overflow": False,
            # NPU: force vector kernel generation
            "mix_mode": "aiv",
            "enable_bisheng_compile": True,
            # VF Fusion controls (see config.py for documentation)
            "enable_vf_fusion": _runtime_config(self.inductor_meta, "enable_vf_fusion"),
            "vf_fusion_mode": _runtime_config(self.inductor_meta, "vf_fusion_mode"),
            "vf_merge_level": _runtime_config(self.inductor_meta, "vf_merge_level"),
        }
        compile_kwargs = {
            "target": target,
            "options": options,
        }
        # Backend compile options (auto_blockify_size & co.) ride the upstream
        # third-party Config.extra_options slot; forward them through the
        # options channel. NPUOptions.parse_options maps the keys it knows onto
        # its fields and silently drops the rest.
        options.update(getattr(cfg, "extra_options", None) or {})

        try:
            binary = triton.compile(*compile_args, **compile_kwargs)
        except Exception as e:
            from triton.compiler.errors import MLIRCompilationError, CompilationError
            if isinstance(e, (MLIRCompilationError, CompilationError)):
                log.debug(
                    "Triton compilation failed (will skip config): %s\nmetadata: %s",
                    self.inductor_meta.get("kernel_name", "triton_"),
                    compile_meta,
                )
            else:
                log.exception(
                    "Triton compilation failed: %s\nmetadata: %s",
                    self.inductor_meta.get("kernel_name", "triton_"),
                    compile_meta,
                )
            raise

        # Attach block_hints from inductor_meta for use in NPU grid dispatch
        inductor_meta_with_hints = {
            **self.inductor_meta,
            "block_hints": self.triton_meta.get("block_hints", {}),
        }
        # Also cover candidates compiled directly by later tuning passes, which
        # do not go through _precompile_worker().
        TritonBundler.put(
            triton_hash_to_path_key(binary.hash), int(self.triton_meta.get("device") or 0)
        )
        static_kernel = NPUStaticTritonCompileResult.can_statically_launch(
            binary,
            compile_meta=compile_meta,
            inductor_meta=inductor_meta_with_hints,
            heuristic_type=self.heuristic_type,
        )
        if static_kernel is not None:
            return NPUStaticTritonCompileResult(
                static_kernel,
                cfg,
                compile_meta,
                inductor_meta_with_hints,
            )
        return NPUTritonCompileResult(binary, cfg, compile_meta, inductor_meta_with_hints)

    def _clone_all_args_for_autotune(self, args, kwargs):
        """Deep-copy every tensor arg so autotune never writes the real buffers.

        Unlike upstream maybe_clone_args (which clones only mutated_arg_names),
        this clones ALL tensor args — positional and kwarg — preserving strides.
        Non-tensor args pass through unchanged. The returned copies are what the
        whole autotune (PreRun + event bench) runs against, so no config — not
        even one producing NaN/Inf — can leak into the caller's buffers. The
        converged single launch in run() still uses the real args.
        """
        from torch._inductor.compile_fx import clone_preserve_strides

        def _clone(a):
            if isinstance(a, torch.Tensor):
                return clone_preserve_strides(a)
            return a

        cloned_args = [_clone(a) for a in args]
        cloned_kwargs = {k: _clone(v) for k, v in kwargs.items()}
        return cloned_args, cloned_kwargs

    def benchmark_all_configs(self, *args, **kwargs):
        timings = self._benchmark_all_configs_npu(*args, **kwargs)
        if log.isEnabledFor(logging.DEBUG):
            log.debug("[AUTOTUNE] %s benchmark results:", self.fn.__name__)
            for launcher, t in sorted(timings.items(), key=lambda x: x[1]):
                log.debug("  %s -> %.4f ms", launcher.config, t)
        return timings

    def _benchmark_all_configs_npu(self, *args, **kwargs):
        """Batch benchmark all configs.

        Aligned with torch_npu._inductor.runtime.triton_heuristics._benchmark_all_configs:
        grouped NPU-event timing. No torch_npu.profiler CSV path is used during
        autotune.
        """
        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())

        # Isolate real buffers from autotune: clone EVERY tensor arg once and run the whole
        # autotune (PreRun + event bench) against the clones. Upstream maybe_clone_args only
        # clones mutated_arg_names, so any buffer a kernel writes that inductor didn't mark
        # mutated (or a non-finite intermediate from a bad config) would leak into the
        # caller's real buffer. Full clone keeps real args untouched; only run() writes them.
        bench_args, bench_kwargs = self._clone_all_args_for_autotune(args, kwargs)

        tilling_kernel_list = []

        def kernel_call(launcher):
            def call_kernel():
                if not launcher.runnable:
                    return
                if launcher.config.pre_hook is not None:
                    launcher.config.pre_hook(
                        {**dict(zip(self._npu_arg_names(), bench_args)), **launcher.config.kwargs}
                    )
                cloned_args, cloned_kwargs = self.clone_args(*bench_args, **bench_kwargs)
                self.reset_to_zero_args(*cloned_args, **cloned_kwargs)
                launcher(*cloned_args, **cloned_kwargs, stream=stream)
            return call_kernel

        for idx, launcher in enumerate(self.launchers):
            if (
                not self.custom_kernel
                and launcher.n_spills is not None
                and launcher.n_spills > self.inductor_meta.get("spill_threshold", 16)
            ):
                launcher.runnable = False
            kernel_call_fn = kernel_call(launcher)
            tilling_kernel_list.append(kernel_call_fn)

            try:
                kernel_call_fn()
                torch.npu.synchronize()
            except Exception as e:
                launcher.runnable = False
                log.debug("[AUTOTUNE] PreRun [%s] index=%s tiling [%s] failed: %s",  # noqa: G200
                          self.fn.__name__, idx, launcher.config, e)

        valid_tiling_length = len([l for l in self.launchers if l.runnable])
        if not valid_tiling_length:
            raise RuntimeError(f"All tiling for [{self.fn.__name__}] are not runnable.")

        def do_event_benchmark(tilling_kernel_list):
            """Per-launcher grouped NPU-event timing.

            This opens no profiler and needs no LD_PRELOAD. Kernels without
            reset arguments use grouped events. Reset kernels use individual
            event pairs to exclude per-launch initialization.
            """
            out = []
            for idx, launcher in enumerate(self.launchers):
                if not launcher.runnable:
                    out.append(float('inf'))
                    continue
                try:
                    if launcher.config.pre_hook is not None:
                        launcher.config.pre_hook(
                            {**dict(zip(self._npu_arg_names(), bench_args)), **launcher.config.kwargs}
                        )
                    # Clone outside the measured event window, but reset the
                    # launched buffers before every invocation. Unlike upstream
                    # bench(), these clones are reused rather than recreated
                    # from the reset source on each call.
                    cloned_args, cloned_kwargs = self.clone_args(*bench_args, **bench_kwargs)

                    def direct_call():
                        launcher(*cloned_args, **cloned_kwargs, stream=stream)

                    if self.reset_to_zero_arg_names:
                        def prepare():
                            self.reset_to_zero_args(*cloned_args, **cloned_kwargs)

                        out.append(self._do_bench_npu(direct_call, device_interface, prepare=prepare))
                    else:
                        out.append(self._do_bench_npu(direct_call, device_interface))
                except Exception as e:
                    log.debug("[AUTOTUNE] event bench failed for %s idx=%s cfg=%s: %s",  # noqa: G200
                              self.fn.__name__, idx, launcher.config, e)
                    out.append(float('inf'))
            return out

        def do_mspti_benchmark():
            """Per-launcher TRUE device-time via one mspti monitor session.

            Clones args per-launcher and frees before the next (never holds N
            cloned buffer-sets → no autotune OOM). reset_to_zero runs per launch
            for correctness; its memset kernel is non-``triton``-named so the
            record filter drops it. Returns ms-per-launcher aligned to
            self.launchers, or None to signal a clean fallback to events.
            """
            runnable = [l for l in self.launchers if l.runnable]
            if not runnable:
                return None

            # Bind one measured launch per launcher: clone once (outside the
            # measured window is impossible across launchers sharing a session,
            # so clone up front per launcher but free eagerly after its chunk).
            bound = {}
            for launcher in runnable:
                if launcher.config.pre_hook is not None:
                    launcher.config.pre_hook(
                        {**dict(zip(self._npu_arg_names(), bench_args)), **launcher.config.kwargs}
                    )
                cloned_args, cloned_kwargs = self.clone_args(*bench_args, **bench_kwargs)
                bound[launcher] = (cloned_args, cloned_kwargs)

            def run_one(launcher):
                ca, ck = bound[launcher]
                self.reset_to_zero_args(*ca, **ck)
                launcher(*ca, **ck, stream=stream)

            warmup_iters = ncfg.mspti_warmup
            active_iters = ncfg.mspti_active
            per = _mspti_bench_calls(
                runnable, run_one, warmup_iters, active_iters, device_interface
            )
            # Free clones promptly regardless of outcome.
            bound.clear()
            if per is None:
                return None
            timing_map = dict(zip(runnable, per))
            return [timing_map.get(l, float("inf")) for l in self.launchers]

        try:
            timinglist = None
            if _mspti_autotune_enabled():
                try:
                    timinglist = do_mspti_benchmark()
                except Exception as e:
                    log.debug("[AUTOTUNE][mspti] device-time bench failed for %s: %s; falling back to events.",  # noqa: G200
                              self.fn.__name__, e)
                    timinglist = None

            if timinglist is None:
                # Grouped NPU-event timing. Do NOT use torch_npu.profiler CSV
                # during autotune: nested profiler sessions corrupt outer traces
                # and profiler startup/parse overhead is high.
                global _warned_event_fallback
                if not _warned_event_fallback:
                    _warned_event_fallback = True
                    log.warning(
                        "[AUTOTUNE] mspti device-time bench unavailable (%s); falling "
                        "back to event-based autotune. Event timing is unreliable for "
                        "small NPU kernels (host dispatch cost dwarfs device compute), "
                        "so autotune may pick a suboptimal config.",
                        _reason_no_mspti(),
                    )
                timinglist = do_event_benchmark(tilling_kernel_list)

            if len(timinglist) != len(self.launchers):
                raise RuntimeError("len(timinglist) != len(self.launchers)")
            timings = dict(zip(self.launchers, timinglist))
        except Exception as e:
            log.debug("[AUTOTUNE] batch benchmark failed for %s: %s, falling back to single bench",  # noqa: G200
                      self.fn.__name__, e)
            timings = {
                launcher: self.bench(launcher, *bench_args, **bench_kwargs) if launcher.runnable else float("inf")
                for launcher in self.launchers
            }

        for k, v in timings.items():
            self.coordesc_tuner.cache_benchmark_result(k.config, v)

        return timings

    def bench(self, launcher, *args, with_profiler=False, **kwargs):
        """NPU bench override: use device events for accurate timing instead of torch.cuda events."""
        if not self.custom_kernel and launcher.n_spills > self.inductor_meta.get(
            "spill_threshold", 16
        ):
            return float("inf")

        # coordinate_descent_tuning()/combo autotune build candidate launchers
        # with _precompile_config().make_launcher(), which bypasses
        # _make_launchers(); wrap here so they are benched with the same
        # i64/fp64 boundary casts they use at run time. Idempotent for the
        # batched launchers that _make_launchers() already wrapped.
        launcher = self._wrap_downcast(launcher)

        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())

        # Reset-only scratch arguments are not necessarily marked mutated.
        # Isolate them for direct bench() calls without batch-level copies.
        if set(self.reset_to_zero_arg_names) - set(self.mutated_arg_names):
            args, kwargs = self._clone_all_args_for_autotune(args, kwargs)
        cpu_copies = self.copy_args_to_cpu_if_needed(*args, **kwargs)

        if self.reset_to_zero_arg_names:
            cloned_args, cloned_kwargs = (), {}

            def prepare():
                nonlocal cloned_args, cloned_kwargs
                cloned_args, cloned_kwargs = self.maybe_clone_args(cpu_copies, *args, **kwargs)
                self.reset_to_zero_args(*cloned_args, **cloned_kwargs)

            def launch():
                launcher(*cloned_args, **cloned_kwargs, stream=stream)

            def cleanup():
                self.restore_args_from_cpu(cpu_copies)

            return self._do_bench_npu(launch, device_interface, prepare=prepare, cleanup=cleanup)

        def kernel_call():
            cloned_args, cloned_kwargs = self.maybe_clone_args(cpu_copies, *args, **kwargs)
            try:
                launcher(*cloned_args, **cloned_kwargs, stream=stream)
            finally:
                self.restore_args_from_cpu(cpu_copies)

        return self._do_bench_npu(kernel_call, device_interface)

    @staticmethod
    def _do_bench_npu(fn, device_interface, warmup=25, rep=100, *, prepare=None, cleanup=None):
        """NPU-event benchmark with optional per-launch setup outside timing.

        A single event pair around one tiny kernel includes event-record and
        launch bookkeeping overhead comparable to 10-100us kernels, which makes
        autotune rankings noisy. Time groups of repeated launches with one event
        pair and divide by the inner repeat count to amortize event overhead.
        With setup, use individual event pairs so buffer initialization is not
        measured, flushing the cache before each sample. These samples use full
        setup wall time to estimate warmup/rep budgets, capped at 10 warmup
        launches and ncfg.event_bench_max_samples measured ones. Host enqueue
        gaps can still affect rankings.
        Returns milliseconds.
        """
        try:
            if prepare is not None:
                prepare()
            fn()
        finally:
            if cleanup is not None:
                cleanup()
        device_interface.synchronize()

        cache = torch.empty(int(256e6 // 4), dtype=torch.int, device="npu")
        if prepare is not None:
            # Per-launch samples cannot amortize event overhead by grouping.
            # Bound their count independently and budget the full setup cost.
            sample_limit = max(1, ncfg.event_bench_max_samples)
            event_pairs = [
                (device_interface.Event(enable_timing=True), device_interface.Event(enable_timing=True))
                for _ in range(sample_limit)
            ]
            # Initialize event handles before measuring kernel intervals.
            for start_event, end_event in event_pairs:
                start_event.record()
                end_event.record()
            device_interface.synchronize()

            def sample(start_event, end_event):
                cache.zero_()
                try:
                    prepare()
                    start_event.record()
                    try:
                        fn()
                    finally:
                        end_event.record()
                finally:
                    if cleanup is not None:
                        cleanup()

            started = time.perf_counter()
            sample(*event_pairs[0])
            device_interface.synchronize()
            sample_cost_ms = max((time.perf_counter() - started) * 1000, 1e-6)
            # The untimed call above and this estimate are already two warm
            # launches, so warmup_count only buys extra ones. It reaches 0 when
            # a single setup+launch already exceeds the whole warmup budget;
            # forcing another there would overshoot it for the slowest configs.
            warmup_count = max(0, min(10, int(warmup / sample_cost_ms)))
            sample_count = max(3, min(sample_limit, int(rep / sample_cost_ms)))
            for _ in range(warmup_count):
                sample(*event_pairs[0])
            device_interface.synchronize()
            for start_event, end_event in event_pairs[:sample_count]:
                sample(start_event, end_event)
            device_interface.synchronize()
            times = sorted(start.elapsed_time(end) for start, end in event_pairs[:sample_count])
            return times[len(times) // 2]

        def _time_group(inner_repeats):
            start_event = device_interface.Event(enable_timing=True)
            end_event = device_interface.Event(enable_timing=True)
            cache.zero_()
            start_event.record()
            for _ in range(inner_repeats):
                fn()
            end_event.record()
            device_interface.synchronize()
            return start_event.elapsed_time(end_event) / max(inner_repeats, 1)

        # Estimate one-launch latency, then choose enough repeats so each event
        # window is several ms. Clamp to avoid pathological autotune time for
        # very slow configs while still amortizing event overhead for tiny ones.
        estimate_ms = max(_time_group(10), 1e-6)
        target_group_ms = ncfg.event_bench_target_ms
        max_inner = ncfg.event_bench_max_inner
        inner_repeats = max(1, min(max_inner, int(target_group_ms / estimate_ms)))

        n_warmup_groups = max(1, int(warmup / max(estimate_ms * inner_repeats, 1e-6)))
        n_repeat_groups = max(3, int(rep / max(estimate_ms * inner_repeats, 1e-6)))
        n_repeat_groups = min(n_repeat_groups, ncfg.event_bench_max_groups)

        for _ in range(n_warmup_groups):
            for _ in range(inner_repeats):
                try:
                    fn()
                finally:
                    if cleanup is not None:
                        cleanup()
        device_interface.synchronize()

        times = [_time_group(inner_repeats) for _ in range(n_repeat_groups)]
        times.sort()
        return times[len(times) // 2]


def _npu_config_key(cfg: Config) -> tuple:
    """Identity key for config dedup and autotune-cache hashing: upstream's
    triton_config_to_hashable/hash_configs key ONLY (kwargs, num_warps,
    num_stages), which would collapse candidates that differ solely in the
    backend extra_options slot (auto_blockify_size {2,4,8} all share the same
    tile kwargs). Extend the key so each backend-option candidate stays a
    distinct autotune candidate. Static restore uses this same identity and
    hashes the saved original set, not only successfully compiled configs."""
    items = sorted(cfg.kwargs.items())
    items.append(("num_warps", cfg.num_warps))
    items.append(("num_stages", cfg.num_stages))
    extra = getattr(cfg, "extra_options", None)
    if extra:
        items.extend(sorted(extra.items()))
    return tuple(items)


def _npu_unique_configs(configs):
    seen = set()
    out = []
    for cfg in configs:
        cfg = NPUConfig.from_config(cfg)
        key = _npu_config_key(cfg)
        if key in seen:
            continue
        seen.add(key)
        out.append(cfg)
    return out


def _npu_hash_configs(configs):
    hasher = hashlib.sha256()
    for cfg in configs:
        hasher.update(f"{_npu_config_key(cfg)}\n".encode())
    return hasher.hexdigest()


def _npu_autotune_cache_enabled(inductor_meta, heuristic_type):
    deterministic_reduction = heuristic_type in (
        HeuristicType.REDUCTION, HeuristicType.PERSISTENT_REDUCTION
    ) and any(inductor_meta.get(key, False) for key in (
        "deterministic", "are_deterministic_algorithms_enabled", "force_filter_reduction_configs"
    ))
    local_disabled = not config.autotune_local_cache or not inductor_meta.get("autotune_local_cache", True)
    remote_disabled = config.autotune_remote_cache is False or inductor_meta.get("autotune_remote_cache") is False
    return not (
        inductor_meta.get("force_disable_caches", False)
        or config.force_disable_caches
        or deterministic_reduction
        or os.environ.get("TRITON_INTERPRET", "0") == "1"
        or (local_disabled and remote_disabled)
    )


def _create_npu_autotune_cache(configs, filename, inductor_meta, heuristic_type):
    if (
        not filename
        or (len(configs) <= 1 and not inductor_meta.get("coordinate_descent_tuning"))
        or not _npu_autotune_cache_enabled(inductor_meta, heuristic_type)
    ):
        return None
    # Honor both the producing request and the consumer's cache opt-outs.
    meta = dict(inductor_meta)
    if not config.autotune_local_cache:
        meta["autotune_local_cache"] = False
    if config.autotune_remote_cache is False:
        meta["autotune_remote_cache"] = False
    return AutotuneCache.create(meta, filename, _npu_hash_configs(configs))


def _read_npu_autotune_cache(cache, inductor_meta, configs):
    # Upstream may attach extra_options to a matching Config. Never let a
    # read mutate the original candidate identity retained in the snapshot.
    # Dynamic small-block fallback winners may legitimately be outside configs.
    candidates = [NPUConfig.from_config(cfg) for cfg in configs]
    best = cache.read_best(inductor_meta, copy.deepcopy(candidates))
    return NPUConfig.from_config(best) if best is not None else None


def _add_tile_consistent_config(size_hints, configs, fn, heuristic_type, inductor_meta=None):
    # Tiny dynamic sizes fail the (XBLOCK,) assert; swap in one config at tile width.
    # Detect the generated shape assertion, then use its producer's tile alignment.
    if heuristic_type != HeuristicType.POINTWISE:
        return configs
    import inspect

    try:
        gated = any(
            ".shape ==" in ln for ln in inspect.getsource(fn.fn).splitlines()
        )
    except Exception:
        return configs
    if not gated or not configs:
        return configs
    if isinstance(size_hints, dict):
        hint = size_hints.get("x")
    elif size_hints:
        hint = size_hints[0]
    else:
        hint = None
    if not isinstance(hint, int) or hint <= 0:
        return configs
    align = max(int(_runtime_config(inductor_meta, "tile_align")), 1)

    def _aligned(n):
        return ((n + align - 1) // align) * align

    for cfg in configs:
        xb = cfg.kwargs.get("XBLOCK")
        if not isinstance(xb, int) or xb <= 0 or _aligned(min(hint, xb)) == xb:
            return configs
    extra = copy.deepcopy(configs[-1])
    extra.kwargs["XBLOCK"] = _aligned(hint)
    return [extra]


def _warn_fp64_downcast_for_kernel(triton_meta, inductor_meta, filename=None):
    """Report an fp64->fp32 demotion when a kernel module is (re)loaded.

    ``codegen/triton.py`` serializes ``downcast_args`` and the in-kernel
    ``has_demoted_fp64_ops`` marker into ``triton_meta``.  Reporting here
    covers both cold compiles (the generated module imports right after
    codegen) and FX graph cache hits, which skip codegen entirely.  The
    generated module path (``filename``) is the warn-once source identity, so
    same-named kernels from different generated sources still warn separately.
    """
    if not triton_meta:
        return
    downcast_args = triton_meta.get("downcast_args") or {}
    has_demoted = bool(triton_meta.get("has_demoted_fp64_ops"))
    if not downcast_args and not has_demoted:
        return
    # Lazy import: generated kernels import this module at runtime; pull the
    # codegen helpers only for kernels that actually demoted fp64.
    from .codegen.triton import _warn_fp64_downcast
    kernel_name = (inductor_meta or {}).get("kernel_name") or "<unknown>"
    _warn_fp64_downcast(
        downcast_args,
        kernel_name,
        has_demoted,
        kernel_hash=filename,
    )


def cached_autotune(
    size_hints: Optional[List[int]],
    configs: List[Config],
    triton_meta,
    heuristic_type,
    filename=None,
    inductor_meta=None,
    custom_kernel=False,
):
    """
    Override of cached_autotune to redirect to NPU autotuner subclass.
    In 2.7.1, uses AutotuneCache instead of manual file caching.
    """
    inductor_meta = {} if inductor_meta is None else inductor_meta
    # Pre-compiled-kernel loader path: when a pickled tuner is restored, the
    # kernel arrives here already compiled with its production config, so this
    # entry point is NOT on the filtering path for those kernels. The filter
    # below covers the heuristic-built candidate sets (all pointwise /
    # reduction / persistent / foreach call sites) and the autotune-cache
    # winner read-back; compile-failure small-block fallbacks are guarded at
    # their own construction site, and coordinate-descent neighbours (only
    # active with inductor coordinate_descent_tuning=True, off by default)
    # are refused at the _precompile_config choke point they share with every
    # other compile path.
    _warn_fp64_downcast_for_kernel(triton_meta, inductor_meta, filename)
    load_kernel = pop_compiled_triton_kernel_loader(inductor_meta.get("kernel_name"))
    if load_kernel is not None:
        kernel = load_kernel()
        return lambda fn: kernel

    deterministic_reduction = heuristic_type in (HeuristicType.REDUCTION, HeuristicType.PERSISTENT_REDUCTION) and any(
        inductor_meta.get(key, False)
        for key in ("deterministic", "are_deterministic_algorithms_enabled", "force_filter_reduction_configs")
    )
    if deterministic_reduction:
        # Different reduction tiles change floating-point accumulation order.
        # Filter before reading a timing-selected cache entry, as upstream does.
        configs = filter_reduction_configs_for_determinism(inductor_meta, configs)
    configs = _npu_unique_configs(configs)
    if len(configs) != 1 and not filename:
        raise ValueError("[triton_experimental] cached_autotune requires a filename when multiple configs are given")
    mutated_arg_names = inductor_meta.pop("mutated_arg_names", ())
    optimize_mem = inductor_meta.pop("optimize_mem", True)

    if "restore_value" in triton_meta:
        mutated_arg_names += triton_meta.pop("restore_value")

    reset_to_zero_arg_names: List[str] = []
    if "reset_to_zero" in triton_meta:
        reset_to_zero_arg_names.extend(triton_meta.pop("reset_to_zero"))

    def decorator(fn):
        import inspect

        if "XBLOCK" not in inspect.signature(fn.fn).parameters:
            for tconfig in configs:
                if "XBLOCK" in tconfig.kwargs:
                    if tconfig.kwargs["XBLOCK"] != 1:
                        raise RuntimeError("[triton_experimental] XBLOCK must be 1 when the kernel has no XBLOCK parameter")
                    tconfig.kwargs.pop("XBLOCK")

        final_configs = _add_tile_consistent_config(
            size_hints, configs, fn, heuristic_type, inductor_meta
        )
        # Filter AFTER tile-consistent replacement (it may swap in one config
        # at the aligned full width, i.e. a full-tile candidate) and BEFORE the
        # candidate snapshot that feeds the autotune cache.
        final_configs = _drop_fulltile_x0_candidates(
            final_configs, triton_meta, inductor_meta, heuristic_type
        )

        # Snapshot after signature normalization, before cache narrowing, tier
        # selection or compilation failures remove candidates.
        original_configs = copy.deepcopy(final_configs)
        autotune_cache = _create_npu_autotune_cache(
            original_configs, filename, inductor_meta, heuristic_type
        )
        if autotune_cache is not None:
            best = _read_npu_autotune_cache(autotune_cache, inductor_meta, original_configs)
            if best is not None and _fulltile_x0_reject(
                best, triton_meta, inductor_meta, heuristic_type
            ):
                # A cached winner outside the admitted set (e.g. a dynamic
                # small-block fallback winner from an earlier run): drop it
                # and fall back to normal tuning rather than reviving a
                # candidate the probed compiler behavior rules out.
                # Contract-pinned winners (permute-gather pin, min_xblock
                # floor with no legal replacement) are kept -- dropping them
                # would break the caller's contract, see
                # _fulltile_x0_contract_keeps.
                best = None
            if best is not None:
                final_configs = [best]
        tuner = NPUCachingAutotuner(
            fn,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            configs=final_configs,
            save_cache_hook=autotune_cache and autotune_cache.save,
            mutated_arg_names=mutated_arg_names,
            reset_to_zero_arg_names=reset_to_zero_arg_names,
            optimize_mem=optimize_mem,
            heuristic_type=heuristic_type,
            size_hints=size_hints,
            custom_kernel=custom_kernel,
            filename=filename,
        )

        from torch._inductor.runtime.cache_dir_utils import cache_dir

        tuner._npu_autotune_configs = original_configs
        relative = os.path.relpath(filename, cache_dir()) if filename else None
        if relative is not None and (relative == os.pardir or relative.startswith(os.pardir + os.sep)):
            relative = None
        tuner._npu_cache_relative_filename = relative
        return tuner

    return decorator


def npu_triton_config(
    size_hints,
    x,
    y=None,
    z=None,
    num_stages=1,
    num_elements_per_warp=256,
    min_elem_per_thread=0,
    auto_blockify_size=None,
) -> Config:
    cfg = {"XBLOCK": min(x, size_hints["x"])}
    if y:
        cfg["YBLOCK"] = min(y, size_hints["y"])
    if z:
        cfg["ZBLOCK"] = min(z, size_hints["z"])
    config = Config(cfg, num_warps=8, num_stages=num_stages)
    if auto_blockify_size is not None:
        # Backend compile option, NOT a kernel constexpr: it must never enter
        # cfg.kwargs (whose keys all flow into ASTSource constants and must be
        # kernel signature params). Ride the upstream third-party backend slot
        # Config.extra_options instead -- AutotuneCache.save serializes it and
        # read_best restores it -- and reach triton.compile via the options
        # dict (NPUOptions.auto_blockify_size), same channel triton-ascend's
        # own autotune examples use at JIT-launch level.
        config.extra_options = {"auto_blockify_size": auto_blockify_size}
    return config


# When TRITON_ALL_BLOCKS_PARALLEL=1 the Ascend backend folds a >65535 grid down
# to the physical core count.  `auto_blockify_size` controls the chunking of
# the leftmost folded dim.  We expose 1/2/4/8 as autotune candidates (matching
# the values triton-ascend ships in its docs) and let the cache pick a winner.
_NPU_AUTO_BLOCKIFY_CANDIDATES = (1, 2, 4, 8)


@functools.lru_cache(maxsize=1)
def _npu_total_cores() -> int:
    # Lazy on purpose: get_npu_vector_core_count() initializes NPU, which
    # must not happen at import time -- Inductor forked compile workers
    # re-import this module and are barred from device initialization.
    return get_npu_vector_core_count()

# Lower bound on grid blocks a 1D-pointwise config must produce, as _NPU_TOTAL_CORES //
# this divisor (floored at 2). Fewer blocks than cores is NOT automatically bad: on a small
# memory-bound kernel a larger tile (fewer blocks, some cores idle) can beat full occupancy
# when per-tile overhead dominates. So admit configs down to cores//DIVISOR and let autotune
# bench them; raise the divisor to admit even larger tiles.
_NPU_MIN_BLOCKS_DIVISOR = 4

# Runtime boundary conversions used by ``_wrap_launcher_with_downcast``. They bridge
# fp64/i64 tensors to the fp32/i32 signatures emitted for NPU kernels; mutated outputs are
# copied back afterward. This only fixes an ABI dtype mismatch, not arithmetic overflow.
_DTYPE_DOWNCAST_MAP = {
    "*i64": (torch.int64, torch.int32),
    "*fp64": (torch.float64, torch.float32),
}

# Stripped pointer element-type string ("fp32" from "*fp32") -> bytes/element.
# Shared dtype-width table for _min_ptr_elem_bytes and _pw1d_formula_configs;
# .get(t, 4) defaults to 4 (fp32) on miss.
_NPU_PTR_ELEM_BYTES = {
    "fp8": 1, "i8": 1, "u8": 1,
    "fp16": 2, "bf16": 2, "i16": 2,
    "fp32": 4, "f32": 4, "i32": 4,
    "fp64": 4, "f64": 4, "i64": 8,
}

# Input-only fp64/i64 boundary downcasts may be shared by several fused kernels. Without
# memoization, every kernel repeats the AI_CPU scalar ``.to()`` (~55 us for a 0-D value).
# ``_memoized_downcast`` reads the live ``ncfg.dedup_downcast`` setting and stores entries
# as (weakref(src), version, downcast_dtype, downcast_tensor). The map is keyed by id(src),
# since tensor lookup would invoke Tensor.__eq__ and launch a device-side comparison. The
# weakref and identity check prevent a later tensor that reuses id(src) from hitting stale
# data. Output downcasts are not memoized because each needs a fresh write-back buffer.
_downcast_memo: dict = {}


def _is_npugraph_tree_warmup_active() -> bool:
    """Return whether this thread is running in an NPU graph-tree warmup pool."""
    try:
        from torch_npu.npu._graph_tree import get_obj, local

        containers = get_obj(local, "npu_tree_manager_containers")
        container = containers.get(torch.npu.current_device())
        manager = None if container is None else container.tree_manager
        return manager is not None and manager.in_warmup
    except (AttributeError, RuntimeError):
        return False


def _reachable_span(t):
    """Storage cells covered by ``t`` from its data_ptr: ``1 + max reachable
    offset``; zero-size dims contribute nothing. Negative strides cannot
    occur: torch.as_strided refuses them, so no Python-visible view (and
    hence no launcher arg) carries them. Shared by the layout-preserving
    cast and the writeback flat copy so the two cannot drift apart."""
    span = 1
    for stride, size in zip(t.stride(), t.shape):
        if size:
            span += stride * (size - 1)
    return span


def _to_dtype_preserving_layout(src, dst_dtype):
    """Cast ``src`` to ``dst_dtype`` keeping the exact storage layout.

    ``Tensor.to()`` routes tensors that are not non-overlapping-and-dense
    (overlapping ``as_strided`` views, gapped slices, broadcasts) through
    ``empty_like(preserve_format)``, which falls back to a *contiguous*
    output -- silently changing the layout. The compiled Triton kernel
    indexes this arg with the strides recorded at compile time (offsets
    relative to data_ptr), so a layout change reads/writes the wrong
    elements. For that class, cast the RAW STORAGE CELLS instead: a dense
    1-D view over the reachable span from data_ptr, ``.to()`` (fast path
    on dense input), then re-wrap with the original box strides. This
    avoids both failure modes of the obvious alternatives -- logical
    ``.to()`` collapsing the layout, and a strided ``copy_`` into an
    overlapping/expanded destination tripping the eager internal-overlap
    guard. Aliased cells hold one value each, so cell-for-cell casting is
    exact. Gapped views cost a span-sized temp (larger than numel) and
    re-cast on every launch when ``ncfg.dedup_downcast`` is off (no memo)."""
    # _debug_has_internal_overlap returns 0 ("No") exactly for the tensors
    # whose strides are the contiguous strides of ``shape`` under some dim
    # permutation (numel >= 2) -- the one class ``Tensor.to(preserve_format)``
    # reproduces verbatim; 1 is expanded, 2 covers gapped/overlapping. Empty
    # and single-element tensors also report 0 and ride this fast path. Same
    # ATen predicate family as the writeback branch below, so input-side and
    # writeback-side classification cannot drift apart.
    if torch._debug_has_internal_overlap(src) == 0:
        # preserve_format reproduces these strides verbatim
        return src.to(dst_dtype)
    span = _reachable_span(src)
    if span > 4 * src.numel():
        # Gapped view: stride preservation forces a span-sized temp (larger
        # than numel) and casts cells no view position reads. Inherent to
        # the layout contract; surface it for memory debugging --
        # contiguifying upstream removes the amplification.
        log.debug(
            "boundary downcast: gapped view numel=%d materializes span=%d "
            "cells; contiguify upstream to avoid the amplification",
            src.numel(),
            span,
        )
    flat = torch.as_strided(src, (span,), (1,)).to(dst_dtype)
    return torch.as_strided(flat, src.shape, src.stride())


def _memoized_downcast(src, dst_dtype):
    """Return the layout-preserving cast of ``src``, reusing a cached copy
    while ``src`` is alive and unmutated. Falls back to a plain cast if
    memoization is disabled or the tensor is not weak-referenceable."""
    # A cached tensor allocated during NPU graph warmup/capture would outlive
    # the compiled function through this module-level dictionary. Graph trees
    # can only manage private-pool allocations represented by graph
    # inputs/outputs, so retaining such a temporary violates their
    # memory-pool invariant: the pool ends up with a live block that no
    # recorded graph accounts for, and check_memory_pool() rejects it.
    # ``is_current_stream_capturing`` precisely identifies capture. Graph-tree
    # warmup also allocates from the private graph pool without capturing, so
    # it needs a separate runtime guard. ``cudagraph_trees`` itself is not a
    # guard: it defaults to True even during ordinary execution.
    if (
        not ncfg.dedup_downcast
        or torch_npu.npu.is_current_stream_capturing()
        or _is_npugraph_tree_warmup_active()
    ):
        return _to_dtype_preserving_layout(src, dst_dtype)
    # Inference tensors have no version counter: reading `_version` raises
    # RuntimeError instead of AttributeError, so skip caching for them.
    if src.is_inference():
        return _to_dtype_preserving_layout(src, dst_dtype)
    key = id(src)
    try:
        ver = src._version
    except AttributeError:
        return _to_dtype_preserving_layout(src, dst_dtype)
    entry = _downcast_memo.get(key)
    if entry is not None:
        wref, e_ver, e_dtype, e_tmp = entry
        if wref() is src and e_ver == ver and e_dtype == dst_dtype:
            return e_tmp
    tmp = _to_dtype_preserving_layout(src, dst_dtype)
    try:
        wref = weakref.ref(src, lambda _r, _k=key: _downcast_memo.pop(_k, None))
    except TypeError:
        # Not weakly referenceable -- cast without caching.
        return tmp
    _downcast_memo[key] = (wref, ver, dst_dtype, tmp)
    return tmp


def _copy_downcast_output(dst, src, dtype):
    """Copy each physical output element once, including expanded views."""
    dst_view, src_view = _collapse_expanded_output(dst, src)
    dst_view.copy_(src_view.to(dtype))


def _collapse_expanded_output(dst, src=None):
    sizes = tuple(
        1 if size > 1 and stride == 0 else size
        for size, stride in zip(dst.size(), dst.stride())
    )
    dst_view = dst.as_strided(sizes, dst.stride())
    # Prove sparse outputs do not overlap after collapsing expanded singleton axes.
    dimensions = sorted(
        (abs(int(stride)), int(size))
        for size, stride in zip(sizes, dst.stride())
        if size > 1
    )
    covered = 1
    for stride, size in dimensions:
        if stride < covered:
            raise RuntimeError(
                "cannot downcast an output with non-expanded overlapping strides"
            )
        covered = stride * size
    if torch._debug_has_internal_overlap(dst_view) == 1:
        raise RuntimeError(
            "cannot downcast an output with non-expanded overlapping strides"
        )
    if src is None:
        return dst_view, None
    return dst_view, src.as_strided(sizes, src.stride())


def _empty_downcast_like(tensor, dtype):
    collapsed, _ = _collapse_expanded_output(tensor)
    # Preserve gapped strides so kernel writes stay within the temporary allocation.
    storage = torch.empty_strided(
        collapsed.size(), collapsed.stride(), dtype=dtype, device=tensor.device
    )
    return storage.as_strided(tensor.size(), tensor.stride())


def _downcast_preserving_layout(tensor, dtype):
    result = _empty_downcast_like(tensor, dtype)
    _copy_downcast_output(result, tensor, dtype)
    return result


def _wrap_launcher_with_downcast(launcher, downcast_args, mutated_arg_names):
    """Wrap a launcher to cast i64/fp64 tensor args to i32/fp32 at the boundary.

    For pure output args (out_ptr): allocate an empty buffer of the downcast
    dtype.  In/out or mutated args must preserve their input contents, so cast
    them into a fresh temporary before launch.  Both kinds are copied back to
    the original dtype buffer after the kernel.  Input-only args use the
    memoized cast path.
    """
    def_args = getattr(launcher, "_npu_def_args", None)
    if not def_args:
        return launcher

    def_args_tuple = tuple(def_args)
    cast_indices = []
    for i, name in enumerate(def_args_tuple):
        if name in downcast_args:
            orig_type = downcast_args[name]
            if orig_type in _DTYPE_DOWNCAST_MAP:
                src_dtype, dst_dtype = _DTYPE_DOWNCAST_MAP[orig_type]
                is_mutated = name in mutated_arg_names
                is_in_out = name.startswith("in_out_ptr")
                is_output = (
                    name.startswith("out_ptr") or is_in_out or is_mutated
                )
                preserve_input = is_in_out or is_mutated
                cast_indices.append(
                    (
                        i,
                        name,
                        src_dtype,
                        dst_dtype,
                        is_output,
                        preserve_input,
                    )
                )

    if not cast_indices:
        return launcher

    def wrapped(*args, stream=None, **kwargs):
        if len(args) < len(def_args_tuple):
            return launcher(*args, stream=stream, **kwargs)

        new_args = list(args)
        writebacks: List[Tuple[Any, Any, torch.dtype]] = []
        cast_any = False
        for (
            idx,
            name,
            src_dtype,
            dst_dtype,
            is_output,
            preserve_input,
        ) in cast_indices:
            if idx >= len(new_args):
                continue
            a = new_args[idx]
            if not isinstance(a, torch.Tensor) or a.dtype != src_dtype:
                continue
            if is_output:
                tmp = (
                    _downcast_preserving_layout(a, dst_dtype)
                    if preserve_input
                    else _empty_downcast_like(a, dst_dtype)
                )
                writebacks.append((a, tmp, src_dtype))
            else:
                tmp = _memoized_downcast(a, dst_dtype)
            new_args[idx] = tmp
            cast_any = True

        if not cast_any:
            return launcher(*args, stream=stream, **kwargs)

        ret = launcher(*new_args, stream=stream, **kwargs)
        for orig, tmp, src_dt in writebacks:
            _copy_downcast_output(orig, tmp, src_dt)

        return ret

    for attr in (
        "config", "runnable", "n_regs", "n_spills", "shared", "store_cubin",
        "fn", "bin", "def_args", "call_args", "_npu_def_args", "cache_hash",
        "_is_static", "_is_fast_static", "_npu_fast_launcher_kind", "_static_kernel_owner",
        "_expected_positional_count", "_compile_result",
    ):
        if hasattr(launcher, attr):
            setattr(wrapped, attr, getattr(launcher, attr))
    wrapped._npu_original_launcher = launcher
    wrapped._npu_downcast_wrapper = True
    return wrapped


def _filter_balanced_xblock_configs(configs, size_hints, min_xblock_floor=256, axis_hints=None):
    """Drop pointwise configs whose tiling pattern is dispatch-bound.
    1D pointwise: enforce XBLOCK >= max(min_xblock_floor, 256) (with a sane
    fallback when xnumel is smaller) AND total_blocks >= cores //
    _NPU_MIN_BLOCKS_DIVISOR. Tiny XBLOCK on a 1D kernel makes each core walk
    thousands of micro-tiles whose dispatch and control-flow overhead drowns the
    actual vector work. The caller passes its own per-kernel `bs` so very large
    xnumel kernels (where bs > 256) reject mid-range candidates that the
    aligned-block expansion pulls in (e.g. length=8 axis seeds 8,16,32,...,256
    even when xnumel is 13M, where XBLOCK=256 leaves each core walking 1.3K
    tiles). The block-count floor is cores // _NPU_MIN_BLOCKS_DIVISOR rather than
    a hard cores: a large tile with fewer-than-cores blocks can win on a small
    memory-bound kernel where per-tile overhead dominates, so those candidates
    are kept for autotune to bench.

    Multi-axis 1D pointwise (>= 4 constexpr axes): the high-stride floor
    becomes harmful. Each tile is shaped by per-axis ``real_block`` products,
    so XBLOCK grows the tile multiplicatively and large XBLOCK candidates
    overflow UB while small ones are still dispatch-saturated via the axis
    factorisation. In that regime we relax the floor to a constant 256.

    2D/3D pointwise: drop configs whose per-axis BLOCK is below 8 (or below
    the axis numel when the axis itself is smaller). Empirically per-axis
    BLOCKs of 1..4 on a {y, x} kernel pick degenerate tilings (e.g.
    {XBLOCK:32, YBLOCK:4} on a y-fused permute went 12x slower than {32,32}).
    8 is a safe floor that still keeps (8,8)-style square tiles which
    sometimes win on small kernels.
    """
    if not size_hints:
        return list(configs)
    axis_to_kw = {"x": "XBLOCK", "y": "YBLOCK", "z": "ZBLOCK"}

    if len(size_hints) == 1:
        xnumel = size_hints.get("x")
        if not xnumel or xnumel <= 0:
            return list(configs)
        # For small kernels (xnumel < cores * 256), the total_blocks >= cores
        # constraint is impossible to satisfy with any reasonable XBLOCK.
        # In that case, prefer XBLOCK >= xnumel (single block, no loop) or
        # XBLOCK that evenly divides xnumel for balanced dispatch.
        small_kernel = xnumel < _npu_total_cores() * 256
        min_xblock = min(max(min_xblock_floor, 256), xnumel)
        kept = []
        for cfg in configs:
            xblock = cfg.kwargs.get("XBLOCK")
            if not isinstance(xblock, int) or xblock <= 0:
                kept.append(cfg)
                continue
            if small_kernel:
                # For small kernels: accept XBLOCK >= xnumel (one block, no
                # loop overhead) or XBLOCK that yields reasonable block count.
                if xblock >= xnumel:
                    kept.append(cfg)
                elif xblock >= min(xnumel, 8):
                    kept.append(cfg)
            else:
                if xblock < min_xblock:
                    continue
                # Upper bound: reject only tiles so large too few blocks remain to keep the
                # machine busy. A larger tile with fewer blocks than cores can still win when
                # per-tile dispatch/loop overhead dominates (measured: a 53K-elem 26-input
                # cat picked XBLOCK=1664 at 32/40 blocks, 27% faster than 1024 at 52/40).
                # So admit down to cores // _NPU_MIN_BLOCKS_DIVISOR and let autotune decide.
                x_blocks = (xnumel + xblock - 1) // xblock
                min_blocks = max(2, _npu_total_cores() // _NPU_MIN_BLOCKS_DIVISOR)
                if x_blocks < min_blocks:
                    continue
                kept.append(cfg)
        if not kept:
            return list(configs)
        return kept

    # 2D/3D path: drop configs where any axis BLOCK is too small to amortize
    # dispatch. Empirically a per-axis BLOCK of 1..4 on a {y, x} kernel makes
    # autotune pick degenerate tilings (e.g. {XBLOCK:32, YBLOCK:4} on a y-fused
    # permute went 12x slower than {32,32}). 8 is a safe floor that still keeps
    # (8,8)-style square tiles which sometimes win.
    min_block_2d = 8
    kept = []
    for cfg in configs:
        bad = False
        for axis, numel in size_hints.items():
            kw = axis_to_kw.get(axis)
            if kw is None:
                continue
            block = cfg.kwargs.get(kw)
            if not isinstance(block, int):
                continue
            axis_floor = min(min_block_2d, numel) if isinstance(numel, int) and numel > 0 else min_block_2d
            if block < axis_floor:
                bad = True
                break
        if bad:
            continue
        kept.append(cfg)
    if not kept:
        return list(configs)
    return kept


# Ascend UB (Unified Buffer) capacity in bytes, resolved per-chip: 192 KiB on
# Ascend910B-class parts (the value the bishengir-compile error reports as
# "1572864 bits available"), 256 KiB on Ascend950. Queried from soc_version via
# device_props so a different chip picks up its real capacity instead of a
# hardcoded 910B3 value.
_NPU_UB_CAPACITY_BYTES = get_npu_ub_size_bytes()
# Multi-buffer + scratch overhead factor. The compiler doubles each live
# buffer for software pipelining, and emits scratch tensors for broadcasts.
# 2.0 matches the observed "requires X bits" report on UB-overflow failures
# (e.g. a 256-elem fp32 tile with ~9 live broadcasts reported ~36KB used).
_NPU_UB_OVERHEAD_FACTOR = 2.0
# Fallback XBLOCK if combo metadata does not provide one; current codegen uses 256.
_TE_COMBO_DEFAULT_XBLOCK = 256

# Block-size candidates offered when te_combo_allow_autotune is on. The range is
# deliberately narrow: XBLOCK drives UB usage, and every candidate costs a full
# recompile. One step either side of the default measured best on Ascend 910B4
# (see #5988); widening to two steps only increased compile time.
_TE_COMBO_XBLOCK_MIN = 64
_TE_COMBO_XBLOCK_MAX = 4096
_TE_COMBO_XBLOCK_TUNE_HALVINGS = 1
_TE_COMBO_XBLOCK_TUNE_DOUBLINGS = 1
# Cap on how many input tiles the UB estimate treats as simultaneously live. A many-input
# pattern (26-way cat) doesn't hold every tile resident (the compiler streams them), so
# counting all num_load buffers over-estimates peak UB and rejects tiles that fit (XBLOCK
# 1248/1664 predicted to overflow yet ran, 1664 fastest). Overflow is non-fatal (precompile
# worker skips it), so a slight under-estimate only risks a skipped config, never a crash.
_NPU_UB_MAX_CORESIDENT_LOADS = 8

def _estimate_pointwise_tile_bytes(cfg, size_hints, axis_hints, num_load=1, num_reduction=0):
    """Conservative UB-bytes estimate for a 1D-pointwise candidate.

    Tile element count is the product over constexpr axes of
    ``min(length, max(1, XBLOCK // divisor))``. Bytes = tile * 4 (fp32) *
    (num_load + num_reduction + 1 output) * overhead_factor.

    Returns ``None`` when we don't have enough metadata to estimate
    (caller should keep the config in that case).
    """
    if not axis_hints:
        return None
    xblock = cfg.kwargs.get("XBLOCK")
    if not isinstance(xblock, int) or xblock <= 0:
        return None
    tile_elems = 1
    for h in axis_hints:
        length = h.get("length") if isinstance(h, dict) else None
        divisor = h.get("divisor") if isinstance(h, dict) else None
        if not isinstance(length, int) or length <= 0:
            return None
        if not isinstance(divisor, int) or divisor <= 0:
            divisor = 1
        # Mirror the codegen formula: real_block = length if length <= XBLOCK//divisor
        # else max(1, XBLOCK // divisor). When XBLOCK < divisor this collapses
        # the axis to 1, so the tile stays small for that axis.
        per_axis = xblock // divisor if divisor > 0 else xblock
        per_axis = max(1, per_axis)
        per_axis = min(length, per_axis)
        tile_elems *= per_axis
    bytes_per_elem = 4
    live_loads = min(num_load, _NPU_UB_MAX_CORESIDENT_LOADS)
    buffers = max(1, live_loads + num_reduction + 1)
    overhead = _NPU_UB_OVERHEAD_FACTOR
    return int(tile_elems * bytes_per_elem * buffers * overhead)


def _filter_by_ub_estimate(configs, size_hints, axis_hints, inductor_meta):
    """Drop pointwise configs whose estimated tile exceeds NPU UB capacity.

    Only applies to 1D pointwise kernels with constexpr axis hints. Conservative:
    if estimation is impossible we keep the config; if all configs exceed the
    bound we keep the smallest-tile one so autotune still has a candidate
    (it will surface the real compiler error rather than NoTritonConfigsError).
    """
    if not configs or len(size_hints) != 1 or not axis_hints:
        return list(configs)
    inductor_meta = inductor_meta or {}
    num_load = inductor_meta.get("num_load", 1) or 1
    num_reduction = inductor_meta.get("num_reduction", 0) or 0
    annotated = []
    for cfg in configs:
        est = _estimate_pointwise_tile_bytes(
            cfg, size_hints, axis_hints, num_load=num_load, num_reduction=num_reduction
        )
        annotated.append((cfg, est))
    kept = [c for c, est in annotated if est is None or est <= _NPU_UB_CAPACITY_BYTES]
    if kept:
        return kept
    # All candidates over the bound: keep the smallest so the user still sees
    # the compiler's UB-overflow error instead of "No valid triton configs".
    sized = [(c, est) for c, est in annotated if est is not None]
    if not sized:
        return list(configs)
    sized.sort(key=lambda t: t[1])
    return [sized[0][0]]


def _pw1d_formula_configs(size_hints, triton_meta, inductor_meta, min_elem_per_thread):
    """1D-pointwise default-path candidate configs (formula-driven, ~3 configs).

    predict the winner XBLOCK, bracket it, 32B-align, keep the UB/numel cap.
    Hardware inputs (core count, UB, dtype width) come from the shared probes."""
    numel = functools.reduce(operator.mul, size_hints.values())
    num_load = (inductor_meta or {}).get("num_load", 1) or 1
    # element dtype width = ceil(mean) across ALL '*'-pointers in the triton signature
    # (see _ceil_mean_ptr_elem_bytes): exact for the dt*(num_load+1) byte-budget term
    # (mean*(num_load+1) == Σwidths) and a slight over-estimate (no UB overshoot) on
    # mixed-dtype kernels; byte-identical to the old first-pointer pick when homogeneous.
    dt = _ceil_mean_ptr_elem_bytes((triton_meta or {}).get("signature", {}))

    # §1 winner prediction: pred = 0.74 * min(max(band, wave), ub_cap, numel).
    # 0.74 calibrates the winner below the bound; 0.40 / 0.95 are the fitted exponents.
    band = 17500.0 / ((num_load + 1) ** 0.40 * dt)   # MTE amortization band (~17.5 KiB/transfer)
    wave = (numel / _npu_total_cores()) ** 0.95        # wave target, sublinear in numel
    ub_cap = _NPU_UB_CAPACITY_BYTES / (dt * (num_load + 1) * 2)
    pred = 0.74 * min(max(band, wave), ub_cap, numel)

    # §2 candidates: bracket pred with {0.5,1,1.5,2}x, 32B-align, drop > UB/numel,
    # always append the cap (UB-bound winners sit at the cap; monotone -> no regression).
    align = max(1, 32 // dt)
    hi = min(_NPU_UB_CAPACITY_BYTES // (dt * (num_load + 1) * 2), int(numel))
    xblocks = []
    for f in (0.5, 1.0, 1.5, 2.0):
        v = max(1, ((int(pred * f) + align - 1) // align) * align)   # align_up, floored at 1
        if 1 <= v <= hi and v not in xblocks:
            xblocks.append(v)
    cap = (hi // align) * align
    if cap >= 1 and cap not in xblocks:
        xblocks.append(cap)

    # >= Ascend950: include largest pow2 XBLOCK fitting usable UB with num_stages=2.
    pw_mb = _runtime_config(inductor_meta, "pointwise_multibuffer_mode")
    pw_k = int(_runtime_config(inductor_meta, "pointwise_coarsen_factor") or 0)
    if (
        device_props.is_a5()
        and pw_mb in ("replace", "dual")
        and pw_k > 1
        and not (inductor_meta or {}).get("atomic_add_found", False)
    ):
        s2_max_x = int(_NPU_UB_CAPACITY_BYTES * 0.85) // max(1, dt * (num_load + 1) * 2)
        if s2_max_x >= align:
            s2_p2 = max(align, ((1 << (s2_max_x.bit_length() - 1)) // align) * align)
            if 1 <= s2_p2 <= hi and s2_p2 not in xblocks:
                xblocks.append(s2_p2)

    xblocks.sort()
    if not xblocks:                                   # tiny kernel: align granularity > numel
        xblocks = [int(numel)]

    configs = [
        npu_triton_config(size_hints, x, min_elem_per_thread=min_elem_per_thread)
        for x in xblocks
    ]
    configs = _apply_pointwise_multibuffer_configs(
        configs, size_hints, triton_meta, inductor_meta
    )
    # Huge kernel: grid > 65535 coreDim -> ``all_blocks_parallel`` folds it; let autotune
    # pick the fold chunking (auto_blockify_size {2,4,8}) on the largest tile. The
    # cap>0 check guards ceildiv against the empty-tensor fallback (xblocks=[0]).
    if _runtime_config(inductor_meta, "all_blocks_parallel") and xblocks[-1] > 0 and ceildiv(int(numel), xblocks[-1]) > 65535:
        for ab in (2, 4, 8):
            configs.append(
                npu_triton_config(
                    size_hints, xblocks[-1], min_elem_per_thread=min_elem_per_thread,
                    auto_blockify_size=ab,
                )
            )
    return configs


def _apply_multibuffer_mode(configs, mode: str, predicate):
    """Apply ``replace`` or ``dual`` num_stages=2 policy to configs passing predicate."""
    out = []
    for cfg in configs:
        if cfg.num_stages >= 2 or not predicate(cfg):
            out.append(cfg)
            continue
        staged = copy.deepcopy(cfg)
        staged.num_stages = 2
        if mode == "dual":
            out.append(cfg)
        out.append(staged)
    return out


def _apply_pointwise_multibuffer_configs(configs, size_hints, triton_meta, inductor_meta):
    """Apply >= Ascend950 1D pointwise auto-multi-buffer (num_stages=2) policy."""
    inductor_meta = inductor_meta or {}
    mode = _runtime_config(inductor_meta, "pointwise_multibuffer_mode")
    coarsen_k = int(_runtime_config(inductor_meta, "pointwise_coarsen_factor") or 0)
    if (
        not configs or not device_props.is_a5() or len(size_hints) != 1
        or inductor_meta.get("atomic_add_found", False)
        or mode not in ("replace", "dual") or coarsen_k <= 1
    ):
        return configs
    numel = int(next(iter(size_hints.values())))
    num_load = inductor_meta.get("num_load", 1) or 1
    dt = _ceil_mean_ptr_elem_bytes((triton_meta or {}).get("signature", {}))
    min_threshold = max(512, _npu_total_cores() * (coarsen_k // 2 if coarsen_k >= 16 else coarsen_k))
    usable_ub = int(_NPU_UB_CAPACITY_BYTES * 0.85)
    return _apply_multibuffer_mode(
        configs,
        mode,
        lambda cfg: (
            isinstance((xb := cfg.kwargs.get("XBLOCK", 1)), int)
            and xb > 0
            and ceildiv(numel, xb) >= min_threshold
            and (xb * dt * (num_load + 1) * 2) <= usable_ub
        ),
    )


def _count_x_axis_hints(triton_meta):
    xblock_hints = triton_meta.get("block_hints", {}).get("XBLOCK_HINT", [])
    count = 0
    for hint in xblock_hints:
        if isinstance(hint, dict):
            break
        count += 1
    return count


def _extract_axis_hint_payloads(triton_meta, block_hint_key="XBLOCK_HINT"):
    block_hints = triton_meta.get("block_hints", {}).get(block_hint_key, [])
    static_lengths = [h for h in block_hints if isinstance(h, int) and h > 0]
    divisor_payload = next((h for h in block_hints if isinstance(h, dict) and "divisors" in h), {})
    divisor_hints = [d for d in divisor_payload.get("divisors", []) if isinstance(d, int) and d > 0]
    axis_hints = triton_meta.get("axis_hints", [])
    return static_lengths, divisor_hints, axis_hints


def _fulltile_x0_tile_align(triton_meta, inductor_meta, x0_len):
    """Alignment the generated code applies to the innermost x tile width.

    Primary source is the fact codegen records per axis: ``axis_hints[0]["align"]``
    is the alignment ``_codegen_header_npu_for_tree`` ACTUALLY applied to that
    axis (1 = none, e.g. a sub-block axis or an exempt kernel). Reading the fact
    keeps this predicate on the width the kernel is really generated with,
    instead of re-deriving the header's rules and drifting from them -- which is
    how XBLOCK 4/2/1 on an 8-long axis with ``tile_align`` 8 were all kept while
    each generated ``real_block_x0 = 8``.

    Falls back to re-deriving the rules (stride-1 axis only, alignment skipped
    below one aligned block) when no fact is recorded, i.e. for metadata written
    before the fact existed, such as an AutotuneCache entry from an older build.

    Returns 1 when no alignment applies, i.e. when the axis is not stride-1,
    the alignment is disabled or exempted, or the axis is below one aligned block.
    """
    axis_hints = (triton_meta or {}).get("axis_hints") or []
    first = axis_hints[0] if axis_hints and isinstance(axis_hints[0], dict) else {}
    recorded = first.get("align")
    if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded >= 1:
        return recorded
    if first.get("divisor") != 1:
        return 1
    try:
        align = max(int(_runtime_config(inductor_meta, "tile_align")), 1)
    except (TypeError, ValueError):
        return 1
    if align <= 1 or not isinstance(x0_len, int) or x0_len < align:
        return 1
    return align


def _fulltile_x0_effective_block(xb, x0_len, align):
    """Generated innermost tile width for one candidate XBLOCK."""
    block = min(xb, x0_len)
    if align > 1:
        block = ((block + align - 1) // align) * align
    return block


def _fulltile_x0_safe_block(x0_len, align):
    """Largest power-of-two XBLOCK whose generated (aligned) width stays below
    the x0 length, or None when no such width exists.

    None is the ``x0_len <= tile_align`` case (and x0 length 1): every block
    width the alignment can produce is the full tile, so no filtered
    replacement exists and the candidate keeps its pre-fix behavior (see
    :func:`_fulltile_x0_contract_keeps`) instead of being replaced by a seed
    that is full-tile all the same.
    """
    cand = _largest_pow2_below(x0_len)
    while cand is not None:
        if _fulltile_x0_effective_block(cand, x0_len, align) < x0_len:
            return cand
        cand = _largest_pow2_below(cand)
    return None


def _fulltile_x0_dangerous(cfg, triton_meta, inductor_meta=None):
    """Whether one candidate keeps the whole innermost x axis in-tile on a
    kernel known to carry the TE nearest2d-backward lowering.

    Evidence scope: the same fulltile-x0 candidate shape is encoded here since
    the filter was first probed on triton-ascend 3.2.2 (vendored core 3.2.0),
    and the identical MLIR abort (``invalid tensor dimension size``,
    ``TritonToLinalg`` pass, exit 134) is still reproduced on triton-ascend
    3.6.0.post2 / Ascend950DT_9582 with the fused 4D gather kernel from
    ``(2, 64, 64, 64)`` ``scale_factor=1.7``: x chain lengths
    ``[64, 64, 64, 2]``, x0 length 64, every XBLOCK >= 64 fails to compile
    (1216/2048/2424/3272 from the pointwise formula, plus the small-block
    sweep's 64/128/256) while XBLOCK in 1..32 compiles and matches eager.
    API-generation detection from ``.compat`` is deliberately not used as an
    exemption: the 3.6 generation is affected too.

    Earlier triton-ascend 3.2.2 probe (vendored core 3.2.0;
    single-compile-process probes with caches disabled): the MLIR
    MarkTensorKind abort ("invalid tensor dimension
    size", compile subprocess exit 134) was reproduced only on kernels
    containing ``aten.upsample_nearest2d_backward.default`` -- the isolated
    pointwise TE kernel (x chain [4, 4, 6], x0 length 4) at pinned XBLOCK=4
    and at the HEAD candidate ladder [40, 72, 96] (all >= x0 length), and
    the CI-matching mul-fused TE kernel at [40, 72, 96]. XBLOCK 1..2
    compiled on the same kernel. Non-TE kernels compiled at full tile in
    the same probes -- a genuine two-node chain [16, 2] with candidates
    [16, 24, 32] (all >= x0 length 16) and single-node chains
    [6]/[24]/[96]/[216] at XBLOCK >= x0 -- so this predicate is gated on the
    ``has_upsample_nearest2d_backward`` codegen marker (an IR-stage
    FX-origin scan of the node schedule, never generated-source matching)
    in addition to the x-chain shape; the shape conditions were necessary
    but not sufficient to explain the observed crashes.

    Scope limits, stated as probed facts: single-node TE kernels at full
    tile were not probed and stay unfiltered. Reduction-host scope and
    recovery boundary: in a permute+sum consumer graph the TE op stays in its
    own POINTWISE kernel (the marker lands on the pointwise host only; the
    consumer kernel is a POINTWISE host as well -- the size-3 ``sum(-1)`` is
    unrolled to elementwise loads/adds and scans ``te_bwd=False``), so
    POINTWISE admission covers the common fusion shapes. A full-tensor
    ``sum()`` fuses this scale-aware gather lowering into a REDUCTION kernel
    (``te_bwd=True``), where the new lowering can trigger ``invalid tensor
    dimension size`` on part of the candidate set rather than inheriting a
    base failure: under PyTorch 2.13 / Triton 3.6 on Ascend950 for
    ``input_size=(2, 3, 64, 64)`` with ``scale=1.7``, ``XBLOCK=1`` with
    ``R0_BLOCK=512/1024/2048`` compiles on base (which uses upstream's
    non-gather lowering) but fails to compile with this lowering, while
    smaller ``R0_BLOCK=2/8/16/32`` candidates compile and run correctly
    (earlier triton-ascend 3.2.2 probes saw all probed default ``XBLOCK=1``
    candidates fail). Because those REDUCTION candidates already have
    ``XBLOCK=1``, this ``XBLOCK``-based filter does not apply (disabling
    ``fulltile_x0_filter`` yields the same result); non-POINTWISE candidate
    sets are left untouched so autotuning can recover via other valid
    ``R0_BLOCK`` candidates (see :func:`_fulltile_x0_reject`).

    The comparison is made on the tile width the kernel is generated with,
    not on the raw XBLOCK: ``tile_align`` rounds the innermost stride-1
    ``real_block`` UP (see :func:`_fulltile_x0_tile_align`), so on
    ``x0_len == 8`` with ``tile_align == 8`` the candidates 4/2/1 all generate
    the full tile and are dangerous too.

    Undecidable metadata (no static x0 length, non-integer XBLOCK,
    unreadable schedule) is conservatively reported as safe. Returns False
    when ``ncfg.fulltile_x0_filter`` is off (diagnostics).
    """
    if not ncfg.fulltile_x0_filter:
        return False
    if not inductor_meta or not inductor_meta.get("has_upsample_nearest2d_backward"):
        return False
    if not isinstance(triton_meta, dict):
        return False
    if inductor_meta.get("te_combo_meta") is not None:
        # Combo dispatch derives tile offsets/counts from combo_xblock, so a
        # seed rebuild must never rewrite that config. Combos currently carry
        # no axis_hints; this is a contract guard, not a live path.
        return False
    if not isinstance(getattr(cfg, "kwargs", None), dict):
        return False
    xb = cfg.kwargs.get("XBLOCK")
    if not isinstance(xb, int) or xb <= 0:
        return False
    if _count_x_axis_hints(triton_meta) < 2:
        return False
    axis_hints = (triton_meta or {}).get("axis_hints") or []
    if not axis_hints:
        return False
    x0_len = axis_hints[0].get("length") if isinstance(axis_hints[0], dict) else None
    if not isinstance(x0_len, int) or x0_len <= 0:
        return False
    align = _fulltile_x0_tile_align(triton_meta, inductor_meta, x0_len)
    return _fulltile_x0_effective_block(xb, x0_len, align) >= x0_len


def _largest_pow2_below(n):
    """Largest power of two strictly below ``n`` (n >= 1), or None for n == 1."""
    if n <= 1:
        return None
    return 1 << ((n - 1).bit_length() - 1)


class _FulltileX0CandidateRejected(Exception):
    """Raised instead of compiling one candidate the probed compiler
    aborts on (full-tile x0 on a kernel carrying the TE nearest2d-backward
    marker) when no caller contract forces keeping it.

    Coordinate-descent neighbours reach :meth:`_precompile_config` without
    passing the candidate-list filters, so this is the choke point that keeps
    the probed-dangerous shape out of the compiler on that path too. Every
    caller in this module treats it as a candidate-level failure (skip and
    record); upstream's coordinate-descent ``compare_config`` catches it via
    its generic ``except Exception`` and skips the neighbour.
    """


def _fulltile_x0_contract_keeps(cfg, triton_meta, inductor_meta=None):
    """Caller contracts that force keeping a probed-dangerous candidate.

    Returns True when the candidate trips the probed danger but a caller
    contract wins over the filter, so the candidate keeps its pre-fix
    behavior everywhere (candidate list, autotune-cache winner read-back,
    small-block sweep, coordinate descent) instead of being silently dropped
    or replaced by a config that violates the contract:

    - ``triton_meta["npu_permute_gather"]``: reduction() pins exactly one
      (XBLOCK, R0_BLOCK) pair validated against the gather rewrite; there is
      no alternative to switch to.
    - No legal filtered replacement exists: x0 length 1 (``XBLOCK=1`` still
      satisfies the danger predicate, no smaller power of two exists), an x0
      length at or below ``tile_align`` (every width the alignment can
      produce is the full tile, see :func:`_fulltile_x0_safe_block`), or a
      codegen ``min_xblock`` floor the synthesized seed cannot satisfy --
      dropping the candidate would leave the kernel without any config that
      honors the pin, and for the alignment case would narrow the ladder to a
      seed that is full-tile all the same.

    The ``min_xblock`` clause is a contract guard rather than a live path
    today: torch_npu only reads that key, and upstream writes it from the
    grouped/local reduction codegen, whose host admission
    (:func:`_fulltile_x0_reject`, POINTWISE only) rejects before reaching
    here. It is kept so a future POINTWISE writer cannot silently lose the
    floor.
    """
    if (triton_meta or {}).get("npu_permute_gather"):
        return True
    axis_hints = (triton_meta or {}).get("axis_hints") or []
    x0_len = axis_hints[0].get("length") if isinstance(axis_hints[0], dict) else None
    if not isinstance(x0_len, int) or x0_len <= 0:
        return False
    align = _fulltile_x0_tile_align(triton_meta, inductor_meta, x0_len)
    safe_xb = _fulltile_x0_safe_block(x0_len, align)
    if safe_xb is None:
        return True
    min_xblock = (inductor_meta or {}).get("min_xblock")
    if isinstance(min_xblock, int) and safe_xb < min_xblock:
        return True
    return False


def _fulltile_x0_reject(cfg, triton_meta, inductor_meta=None, heuristic_type=None):
    """Single admission decision for one candidate, shared by every compile
    entry point (candidate-list filter, autotune-cache winner read-back,
    small-block sweep, coordinate descent via ``_precompile_config``).

    True iff the candidate trips the probed fulltile-x0 danger
    (:func:`_fulltile_x0_dangerous`) AND no caller contract forces keeping it
    (:func:`_fulltile_x0_contract_keeps`). Keeping the raw danger predicate
    separate from admission keeps the factual shape statement (used by tests
    and diagnostics) distinct from the contract-aware decision the runtime
    paths consume.
    """
    if heuristic_type is not None and heuristic_type is not HeuristicType.POINTWISE:
        # This XBLOCK filter applies to POINTWISE hosts only (see
        # _fulltile_x0_dangerous): consumer reduction kernels either do not
        # carry the marker (permute+sum keeps the TE op in its own pointwise
        # kernel) or fuse the new scale-aware gather lowering into a
        # REDUCTION kernel with XBLOCK=1, where large R0_BLOCK candidates
        # (e.g. 512/1024/2048 under PT 2.13 / Triton 3.6) can fail to compile
        # while smaller R0_BLOCK candidates (e.g. 2/8/16/32) compile and run
        # correctly. Filtering on XBLOCK does not apply there (toggling
        # fulltile_x0_filter makes no difference), so non-pointwise candidate
        # sets are left untouched to recover through remaining candidates.
        return False
    if not _fulltile_x0_dangerous(cfg, triton_meta, inductor_meta):
        return False
    return not _fulltile_x0_contract_keeps(cfg, triton_meta, inductor_meta)


def _drop_fulltile_x0_candidates(configs, triton_meta, inductor_meta=None, heuristic_type=None):
    """Remove candidates the probed compiler behavior rules out, using
    the shared contract-aware admission (:func:`_fulltile_x0_reject`).

    Admission (per candidate) is contract-aware, so the decision a candidate
    gets here is the same decision it gets at the autotune-cache winner
    read-back, the small-block sweep and coordinate descent:
    - probed-dangerous candidates on contract-pinned callers
      (``npu_permute_gather`` pin, ``min_xblock`` floor with no legal
      replacement) are KEPT -- the caller's contract wins over the filter;
    - everything else the probed danger rules out is dropped.

    Only when every candidate is rejected does this rebuild one seed config
    with the XBLOCK replaced by the largest power of two whose generated
    (tile-aligned) width stays strictly below the x0 length (other kwargs,
    warps and stages preserved); the input configs are never mutated. When no
    such width exists -- ``x0_len <= tile_align`` or a length-1 axis -- there
    is nothing legal to synthesize and the caller's list is kept unchanged,
    so the kernel keeps its pre-fix behavior instead of being narrowed to a
    seed that is full-tile all the same. The floor check below stays as defense in depth: the
    admission layer normally keeps floor-conflict candidates, so this branch
    is unreachable through :func:`_fulltile_x0_reject` alone.

    Interaction with :func:`_add_tile_consistent_config`, which runs just
    before this filter and may replace the whole list with a single config at
    the aligned full tile width so a generated ``.shape ==`` assertion holds:
    on a marked kernel that single config trips the danger predicate, so the
    seed rebuilt here sits below the x0 length and that assertion no longer
    holds. This is deliberately not added to the contract keeps: on both
    probed generations the full-width config aborts the compiler, so either
    way the kernel fails to build (generated assertion vs MLIR abort) and
    neither path returns wrong values, while keeping the full-width config
    would reintroduce exactly the abort this filter exists to avoid.
    """
    if not configs or not ncfg.fulltile_x0_filter:
        return configs
    kept = [
        cfg for cfg in configs
        if not _fulltile_x0_reject(cfg, triton_meta, inductor_meta, heuristic_type)
    ]
    if kept:
        return kept
    axis_hints = (triton_meta or {}).get("axis_hints") or []
    x0_len = axis_hints[0].get("length") if isinstance(axis_hints[0], dict) else None
    safe_xb = None
    if isinstance(x0_len, int) and x0_len > 0:
        safe_xb = _fulltile_x0_safe_block(
            x0_len, _fulltile_x0_tile_align(triton_meta, inductor_meta, x0_len)
        )
    min_xblock = (inductor_meta or {}).get("min_xblock")
    if (
        safe_xb is None
        or (isinstance(min_xblock, int) and safe_xb < min_xblock)
    ):
        # No legal seed: the caller's floor contract (or a degenerate x0
        # length) leaves no config we are allowed to synthesize. Keep the
        # caller's list unchanged.
        return configs
    src_cfg = min(
        (cfg for cfg in configs if isinstance(cfg.kwargs.get("XBLOCK"), int)),
        key=lambda cfg: cfg.kwargs["XBLOCK"],
    )
    seed = copy.deepcopy(src_cfg)
    seed.kwargs["XBLOCK"] = safe_xb
    if hasattr(src_cfg, "extra_options"):
        # Triton 3.6's Config copy drops dynamically attached attributes;
        # preserve the backend compile options (e.g. auto_blockify_size).
        seed.extra_options = copy.deepcopy(src_cfg.extra_options)
    return [seed]


def pointwise(
    size_hints,
    triton_meta,
    tile_hint=None,
    filename=None,
    min_elem_per_thread=0,
    inductor_meta=None,
):
    """
    Construct @triton.heuristics() based on size_hints.
    """
    inductor_meta = {} if inductor_meta is None else inductor_meta
    if inductor_meta.get("no_x_dim"):
        raise RuntimeError("[triton_experimental] pointwise heuristic does not support no_x_dim")

    numel = functools.reduce(operator.mul, size_hints.values())
    bs = max(256, min(numel // 128, 1024))

    # 2.7.1: autotune_hints_to_configs requires device_props parameter
    device_props: DeviceProperties = triton_meta["device"]
    hinted_configs = autotune_hints_to_configs(
        inductor_meta.get("autotune_hints", set()), size_hints, bs, device_props
    )

    triton_config_with_settings = functools.partial(
        npu_triton_config, min_elem_per_thread=min_elem_per_thread
    )

    def _filter_reasonable_pointwise_2d_configs(configs):
        return configs

    # 2.7.1: disable_pointwise_autotuning requires inductor_meta parameter
    if len(size_hints) == 1:
        if disable_pointwise_autotuning(inductor_meta) and not (
            inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False)
        ):
            return cached_autotune(
                size_hints,
                [triton_config_with_settings(size_hints, bs)],
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
                filename=filename,
            )
        # ``autotune_enhance`` uses the compact formula unless the saved
        # ``autotune_fallback`` or an Inductor max-autotune setting requests the
        # exhaustive search.
        elif _runtime_config(inductor_meta, "autotune_enhance"):
            if (not _runtime_config(inductor_meta, "autotune_fallback")
                    and not (inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False))):
                configs = _pw1d_formula_configs(
                    size_hints, triton_meta, inductor_meta, min_elem_per_thread
                )
                return cached_autotune(
                    size_hints,
                    configs,
                    triton_meta=triton_meta,
                    inductor_meta=inductor_meta,
                    heuristic_type=HeuristicType.POINTWISE,
                    filename=filename,
                )
            import numpy as np
            _, _, axis_hints = _extract_axis_hint_payloads(triton_meta)
            start = bs
            end = 16384
            bs_list = np.floor(np.linspace(start, end, 20))
            bs_list = bs_list // 32 * 32
            bs_list = bs_list.tolist()
            bs_list_base = [bs, bs * 2, bs * 4, bs * 8, bs * 16, bs * 32]

            # In linearize mode, XBLOCK should be a multiple of each static node
            # length so that real_block = node_length // divisor covers as many
            # elements as possible and minimises inner-loop iterations.
            # Extract static node lengths from block_hints and add aligned candidates.
            aligned_bs_list = []
            xblock_hints = triton_meta.get("block_hints", {}).get("XBLOCK_HINT", [])
            static_lengths = [h for h in xblock_hints if isinstance(h, int) and h > 0]
            divisor_payload = next((h for h in xblock_hints if isinstance(h, dict)), {})
            divisor_hints = [d for d in divisor_payload.get("divisors", []) if isinstance(d, int) and d > 0]
            for length in static_lengths:
                k = 1
                while length * k <= 65536:
                    aligned_bs_list.append(length * k)
                    k *= 2
            # For high-stride axes the real bottleneck is often XBLOCK // divisor.
            # Add divisor-aligned large-block candidates so real_block on those
            # axes can exceed 1/2 instead of staying collapsed.
            for divisor in divisor_hints:
                for mul in (1, 2, 4):
                    cand = divisor * mul
                    if cand <= 65536:
                        aligned_bs_list.append(cand)
            aligned_bs_list.append(65536)
            # Always include xnumel itself as a candidate so single-block
            # execution is available for small kernels.
            if numel <= 65536:
                aligned_bs_list.append(numel)
            # Saturation candidates: when xnumel is so large even XBLOCK=65536 leaves each
            # core many mini-tiles, autotune can't pick a one-tile-per-core layout from the
            # seeds. Add geometric candidates between 65536 and numel/total_cores*2 to reach
            # block sizes that saturate the NPU. UB-overflow configs are skipped by
            # _precompile_worker.
            sat_target = max(numel // _npu_total_cores(), 65536) * 2
            cand = 65536
            while cand < sat_target and cand < numel:
                cand *= 2
                if cand <= numel:
                    aligned_bs_list.append(int(cand))
            aligned_bs_list = sorted(set(aligned_bs_list))

            def create_triton_configs(size_hints, bs_list, hinted_configs):
                return [
                    triton_config_with_settings(
                        size_hints,
                        bs,
                        num_elements_per_warp=256,
                    )
                    for bs in bs_list_base
                ] + [
                    triton_config_with_settings(
                        size_hints,
                        int(bs),
                        num_elements_per_warp=64,
                    )
                    for bs in bs_list
                ] + [
                    triton_config_with_settings(
                        size_hints,
                        ab,
                    )
                    for ab in aligned_bs_list
                ] + [
                    copy.deepcopy(cfg)
                    for cfg in hinted_configs
                ]

            configs = create_triton_configs(size_hints, bs_list, hinted_configs)
            configs = _filter_balanced_xblock_configs(
                configs, size_hints, min_xblock_floor=bs, axis_hints=axis_hints
            )
            configs = _filter_by_ub_estimate(configs, size_hints, axis_hints, inductor_meta)
            # 3+ axis selector-pattern kernels (select_scatter backward in linearize mode)
            # can have every reasonable XBLOCK overflow UB (the per-axis real_block product
            # blows up the tile). Append an XBLOCK=1 fallback that collapses every axis to
            # real_block=1 so the tile fits UB, even if slow.
            if len(axis_hints) >= 3:
                fallback = triton_config_with_settings(
                    size_hints,
                    128,
                )
                fallback_key = tuple(sorted(fallback.kwargs.items()))
                existing_keys = {tuple(sorted(c.kwargs.items())) for c in configs}
                if fallback_key not in existing_keys:
                    configs.append(fallback)
            return cached_autotune(
                size_hints,
                configs,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
                filename=filename,
            )
        else:
            base_bs = [bs, bs * 2, bs * 4, bs * 8, bs * 16, bs * 32]
            static_lengths, divisor_hints, axis_hints = _extract_axis_hint_payloads(triton_meta)
            extra_bs = [65536]
            for divisor in divisor_hints:
                for mul in (1, 2, 4):
                    cand = divisor * mul
                    if cand <= 65536:
                        extra_bs.append(cand)
            extra_bs = [b for b in sorted(set(extra_bs)) if b not in base_bs]

            # Compile-time pruning strategy:
            # 1) prefer large/divisor-aligned XBLOCK values for high-stride kernels
            # 2) avoid full cartesian products across axes
            all_block_sizes = sorted(set(base_bs + extra_bs))
            preferred_blocks = []
            if all_block_sizes:
                preferred_blocks.append(all_block_sizes[0])
                preferred_blocks.append(all_block_sizes[-1])
            large_divisor_blocks = sorted([b for b in all_block_sizes if b in extra_bs])
            preferred_blocks.extend(large_divisor_blocks[-3:])
            preferred_blocks = sorted(set(preferred_blocks))

            def build_configs(block_sizes):
                return [
                    triton_config_with_settings(size_hints, b)
                    for b in block_sizes
                ]

            if _runtime_config(inductor_meta, "all_blocks_parallel"):
                configs_list = build_configs(preferred_blocks)
                large_candidates = preferred_blocks[-2:] if len(preferred_blocks) >= 2 else preferred_blocks
                for b in large_candidates:
                    for ab in _NPU_AUTO_BLOCKIFY_CANDIDATES:
                        if ab == 1:
                            continue
                        configs_list.append(
                            triton_config_with_settings(
                                size_hints,
                                b,
                                auto_blockify_size=ab,
                            )
                        )
            else:
                configs_list = build_configs(preferred_blocks)
            configs_list = _filter_balanced_xblock_configs(
                configs_list + list(hinted_configs), size_hints, min_xblock_floor=bs,
                axis_hints=axis_hints,
            )
            configs_list = _filter_by_ub_estimate(
                configs_list, size_hints, axis_hints, inductor_meta
            )
            return cached_autotune(
                size_hints,
                configs_list,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
                filename=filename,
            )
    if len(size_hints) == 2:
        _, _, axis_hints = _extract_axis_hint_payloads(triton_meta)
        if (
            disable_pointwise_autotuning(inductor_meta) or tile_hint == TileHint.SQUARE
        ) and not (inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False)):
            square_configs = [
                triton_config_with_settings(size_hints, 8, 8),
                triton_config_with_settings(size_hints, 16, 16),
                triton_config_with_settings(size_hints, 32, 32),
                triton_config_with_settings(size_hints, 64, 64),
                triton_config_with_settings(size_hints, 128, 128),
                triton_config_with_settings(size_hints, 256, 256),
                triton_config_with_settings(size_hints, 256, 16),
                triton_config_with_settings(size_hints, 16, 256),
                triton_config_with_settings(size_hints, 512, 64),
                triton_config_with_settings(size_hints, 64, 512),
                triton_config_with_settings(size_hints, 1024, 32),
                triton_config_with_settings(size_hints, 32, 1024),
                triton_config_with_settings(size_hints, 2048, 16),
                triton_config_with_settings(size_hints, 16, 2048),
                triton_config_with_settings(size_hints, 256, 1024),
                triton_config_with_settings(size_hints, 1024, 256),
                triton_config_with_settings(size_hints, 512, 512),
                triton_config_with_settings(size_hints, 4096, 8),
                triton_config_with_settings(size_hints, 8, 4096),
            ]
            return cached_autotune(
                size_hints,
                _filter_balanced_xblock_configs(
                    _filter_reasonable_pointwise_2d_configs(square_configs), size_hints
                ),
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
                filename=filename,
            )
        base_2d_configs = [
            triton_config_with_settings(size_hints, 8, 8),
            triton_config_with_settings(size_hints, 16, 16),
            triton_config_with_settings(size_hints, 32, 32),
            triton_config_with_settings(size_hints, 64, 64),
            triton_config_with_settings(size_hints, 128, 128),
            triton_config_with_settings(size_hints, 256, 256),
            triton_config_with_settings(size_hints, 256, 16),
            triton_config_with_settings(size_hints, 16, 256),
            triton_config_with_settings(size_hints, 128, 4),
            triton_config_with_settings(size_hints, 4, 128),
            triton_config_with_settings(size_hints, 64, 4),
            triton_config_with_settings(size_hints, 4, 64),
            triton_config_with_settings(size_hints, 32, 4),
            triton_config_with_settings(size_hints, 4, 32),
            triton_config_with_settings(size_hints, bs, 1),
            triton_config_with_settings(size_hints, 1, bs),
            *hinted_configs,
        ]
        # Add size-hint-aware configs: pair the small axis hint (and its
        # divisors) with progressively bigger BLOCKs on the large axis.
        # Filter: only keep configs where XBLOCK*YBLOCK is in [256, 16384]
        # to avoid dispatch-bound (too small) or UB-overflow (too large) tiles.
        y_hint = size_hints.get("y", 1) if isinstance(size_hints, dict) else size_hints[0]
        x_hint = size_hints.get("x", 1) if isinstance(size_hints, dict) else size_hints[1]

        def _divisors_down(n):
            """Yield n, n//2, n//4, ... that evenly divide n, down to 1."""
            divs = []
            v = n
            while v >= 1:
                if n % v == 0:
                    divs.append(v)
                v = v // 2 if v > 1 else 0
            if 1 not in divs:
                divs.append(1)
            return divs

        _TILE_MIN = 256
        # The winning config often lands exactly at _TILE_MAX (256x64), so the tile budget
        # — not the XBLOCK sweep — is the real ceiling. A too-low cap forces large XBLOCK
        # onto tiny YBLOCK (2048x8), starving the parallel axis. The configured tile cap
        # lets large XBLOCK pair with adequate YBLOCK; autotune skips UB-overflow configs.
        _TILE_MAX = _runtime_config(inductor_meta, "pointwise_tile_max")
        _XB_SWEEP = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        for yb in _divisors_down(y_hint):
            for xb in _XB_SWEEP:
                if xb <= x_hint and _TILE_MIN <= xb * yb <= _TILE_MAX:
                    base_2d_configs.append(
                        triton_config_with_settings(size_hints, xb, yb)
                    )
        for xb in _divisors_down(x_hint):
            for yb in _XB_SWEEP:
                if yb <= y_hint and _TILE_MIN <= xb * yb <= _TILE_MAX:
                    base_2d_configs.append(
                        triton_config_with_settings(size_hints, xb, yb)
                    )
        return cached_autotune(
            size_hints,
            _filter_balanced_xblock_configs(
                _filter_reasonable_pointwise_2d_configs(base_2d_configs), size_hints
            ),
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            filename=filename,
            heuristic_type=HeuristicType.POINTWISE,
        )

    if len(size_hints) == 3:
        if disable_pointwise_autotuning(inductor_meta):
            return cached_autotune(
                size_hints,
                [triton_config_with_settings(size_hints, 16, 16, 16)],
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
                filename=filename,
            )
        configs_3d = [
            triton_config_with_settings(size_hints, 16, 16, 16),
            triton_config_with_settings(size_hints, 64, 8, 8),
            triton_config_with_settings(size_hints, 8, 64, 8),
            triton_config_with_settings(size_hints, 8, 8, 64),
            triton_config_with_settings(size_hints, bs, 1, 1),
            triton_config_with_settings(size_hints, 1, bs, 1),
            triton_config_with_settings(size_hints, 1, 1, bs),
            *hinted_configs,
        ]
        return cached_autotune(
            size_hints,
            configs_3d,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            filename=filename,
            heuristic_type=HeuristicType.POINTWISE,
        )
    raise NotImplementedError(f"size_hints: {size_hints}")


def npu_triton_config_reduction(
    size_hints,
    x,
    r,
    num_stages=1,
    num_warps=None,
    register_intensive=False,
) -> Config:
    # triton_config_reduction requires XBLOCK to divide max_block (4096),
    # so size_hints["x"] must be a power of 2 for the min(x, hint) result
    # to satisfy that constraint.
    aligned_hints = dict(size_hints)
    for key in aligned_hints:
        if isinstance(aligned_hints[key], int) and aligned_hints[key] > 0:
            aligned_hints[key] = next_power_of_2(aligned_hints[key])
    base_cfg = triton_config_reduction(
        aligned_hints,
        x,
        r,
        num_stages=num_stages,
        num_warps=num_warps,
        register_intensive=register_intensive,
    )
    return base_cfg


def _min_ptr_elem_bytes(signature):
    """Smallest element-byte width across ``*``-pointer args in ``signature``
    (``triton_meta["signature"]`` -- ``{arg: "*fp32"}``), defaulting to 4 (fp32).

    The strictest alignment is governed by the narrowest pointer operand, so the
    min (not the first) width is the conservative choice. Shared by the reduction
    elide-where path and the formula-driven reduction candidate generator."""
    best = None
    for v in (signature or {}).values():
        if isinstance(v, str) and v.startswith("*"):
            b = _NPU_PTR_ELEM_BYTES.get(v[1:])
            if b is not None:
                best = b if best is None else min(best, b)
    return best or 4


def _ceil_mean_ptr_elem_bytes(signature):
    """ceil(mean) element-byte width across '*'-pointer args in ``signature``
    (``triton_meta["signature"]`` -- ``{arg: "*fp32"}``), defaulting to 4 (fp32).

    The UB byte-budget term (``ub_cap = UB/(d*buffers*overhead)`` in the formula
    generators) models total tile bytes as ``elems*d*buffers``, whose exact value is
    Σwidths == mean*buffers when the pointer count matches ``buffers``. ceil(mean) keeps
    ``d`` int (the formula needs an int) AND stays a slight over-estimate
    (ceil(mean)*buffers >= Σwidths), so ub_cap never overshoots real UB on mixed-dtype
    kernels (e.g. fp16 inputs + fp32 accumulator). For lane alignment use
    _min_ptr_elem_bytes instead -- the narrowest dtype governs 32B lane alignment."""
    ws = [
        _NPU_PTR_ELEM_BYTES.get(v[1:], 4)
        for v in (signature or {}).values()
        if isinstance(v, str) and v.startswith("*")
    ]
    return (sum(ws) + len(ws) - 1) // len(ws) if ws else 4


# Formula-driven reduction autotune candidate generator. Mirrors _pw1d_formula_configs;
# num_warps is derived by the launcher (next_pow2((X*R0)//128)), num_stages=1. UB infeasibility
# is pruned by the autotuner's compile-fail (the static UB estimate here is a loose upper bound).


def _reduction_ub_supports_multibuffer(
    x: int,
    r: int,
    *,
    d_ub: int,
    num_load: int,
    num_reduction: int,
    hoisted_1d_loads: int = 0,
    is_persistent: bool = False,
    is_vec_argreduce: bool = False,
    ub_capacity_bytes: Optional[int] = None,
) -> bool:
    """Estimate whether an (XBLOCK, R0_BLOCK) tile fits UB with num_stages=2."""
    if not isinstance(x, int) or not isinstance(r, int) or x <= 0 or r <= 0:
        return False
    ub_bytes = _NPU_UB_CAPACITY_BYTES if ub_capacity_bytes is None else ub_capacity_bytes
    if is_persistent and ub_capacity_bytes is None:
        ub_bytes = int(ub_bytes * 0.85)
    eff_bytes = max(4, d_ub) if ncfg.npu_triton.codegen_upcast_to_fp32 else max(1, d_ub)
    eff_num_load = max(1, num_load - max(0, int(hoisted_1d_loads)))
    eff_num_red = 1 if is_vec_argreduce else (min(max(1, num_reduction), 2) if is_persistent else max(1, num_reduction))
    return (x * r * eff_bytes * (2 * eff_num_load + eff_num_red)) <= ub_bytes


def _apply_reduction_multibuffer_configs(
    configs, size_hints, triton_meta, inductor_meta, *, default_rblock: Optional[int] = None, is_persistent: bool = False
):
    """Apply >= Ascend950 reduction auto-multi-buffer (num_stages=2) policy."""
    mode = _runtime_config(inductor_meta, "reduction_multibuffer_mode")
    if not configs or not device_props.is_a5() or mode not in ("replace", "dual"):
        return configs
    inductor_meta = inductor_meta or {}
    num_load = inductor_meta.get("num_load", 1) or 1
    num_reduction = inductor_meta.get("num_reduction", 1) or 1
    hoisted_1d_loads = int(inductor_meta.get("npu_hoisted_1d_loads", 0) or 0)
    is_vec_argreduce = bool(inductor_meta.get("npu_vec_argreduce", False))
    d_ub = _ceil_mean_ptr_elem_bytes((triton_meta or {}).get("signature", {}))
    x_hint = size_hints.get("x", 1)
    r_hint = (
        default_rblock
        if default_rblock is not None
        else functools.reduce(operator.mul, (v for k, v in size_hints.items() if k != "x"), 1)
    )

    def _fits(cfg):
        xb, rb = cfg.kwargs.get("XBLOCK", 1), cfg.kwargs.get("R0_BLOCK", r_hint)
        eff_x = min(xb, x_hint) if isinstance(xb, int) and isinstance(x_hint, int) and x_hint > 0 else xb
        eff_r = min(rb, r_hint) if isinstance(rb, int) and isinstance(r_hint, int) and r_hint > 0 else rb
        return _reduction_ub_supports_multibuffer(
            eff_x, eff_r, d_ub=d_ub, num_load=num_load, num_reduction=num_reduction,
            hoisted_1d_loads=hoisted_1d_loads, is_persistent=is_persistent, is_vec_argreduce=is_vec_argreduce,
        )

    return _apply_multibuffer_mode(configs, mode, _fits)


def _red_formula_configs(size_hints, triton_meta, inductor_meta):
    """Reduction default-path candidate configs (formula-driven).

    Reads xnumel/rnumel, num_load/num_reduction and the narrowest pointer element
    width, then picks (XBLOCK, R0_BLOCK) pairs across three rnumel regimes."""
    def _p2floor(n):
        """Largest power of 2 in [1, n] (None if n < 1)."""
        return None if (n is None or n < 1) else 1 << int(math.floor(math.log2(n)))

    def _p2round(n):
        """Nearest power of 2 (>=1)."""
        return 1 if (n is None or n < 1) else 1 << int(round(math.log2(max(1, n))))

    xnumel = size_hints.get("x", 1)
    rnumel = size_hints["r0_"]
    num_load = (inductor_meta or {}).get("num_load", 1) or 1
    num_reduction = (inductor_meta or {}).get("num_reduction", 0) or 0
    # P (tile-product target) asks "any <=16-bit operand?" -> narrowest width (min); ub_cap
    # is a byte budget -> average width (ceil mean, see _ceil_mean_ptr_elem_bytes): min would
    # under-count bytes and over-state UB capacity on mixed-dtype kernels (fp16 + fp32 accum).
    d = _min_ptr_elem_bytes((triton_meta or {}).get("signature", {}))           # narrowest (for P)
    d_ub = _ceil_mean_ptr_elem_bytes((triton_meta or {}).get("signature", {}))  # mean (for ub_cap)
    # XBLOCK ceiling = p2floor(min(xnumel, 4096)); 4096 = Triton check_max_block["X"].
    # P = tile-product target, dtype-conditioned (16-bit -> 2048, else 4096).
    x_cap = _p2floor(min(xnumel, 4096))
    P = 2048 if d <= 2 else 4096
    buffers = num_load + num_reduction + 1
    ub_cap = _NPU_UB_CAPACITY_BYTES / (d_ub * buffers * _NPU_UB_OVERHEAD_FACTOR)  # loose max tile elems
    rmax = _p2floor(min(rnumel, max(ub_cap, 1)))   # UB-bounded R0 ceiling; max(.,1) guards huge buffers
    r_cap = next_power_of_2(rnumel)                    # over-tile ceiling (rnumel=49 -> 64)

    cands = set()

    def add(X, R):
        if X > xnumel or R > r_cap:                    # XBLOCK <= xnumel; allow only tiny R0 over-tile
            return
        cands.add((X, R))

    # rnumel regimes sit in empty dead zones of the corpus: HOLE (>=50k), SMALL (<=64), MID.
    if rnumel >= 50000:                                # HOLE: UB-saturated, rnumel-independent -> 4x4 grid
        for X in (1, 2, 4, 8):
            for R in (512, 1024, 2048, 4096):
                add(X, R)
    elif rnumel <= 64:                                 # SMALL/FILL: R0=rnumel or ceil over-tile; search X
        rset = {rnumel, next_power_of_2(rnumel)}
        pX = _p2round(P / rnumel)                  # X hitting the tile-product at R0=rnumel
        for X in {1, pX // 4, pX // 2, pX, pX * 2, pX * 4}:
            if X <= x_cap:
                for R in rset:
                    add(X, R)
    else:                                              # MID (64<rnumel<50000): predict (pX,pR), grid + safety cols
        ratio = xnumel / rnumel
        # OLS split of log2(X/R0) vs log2(xnumel/rnumel) (R^2=0.62; degrades gracefully).
        split = 2.0 ** (-2.06 + 0.59 * math.log2(ratio))
        pX = min(_p2round(math.sqrt(P * split)), x_cap)
        pR = min(_p2round(math.sqrt(P / split)), rmax)
        # core grid around the anchor (X ladder always includes 1 and x_cap).
        xs = [x for x in sorted({1, max(1, pX // 2), pX, min(pX * 2, x_cap), x_cap})
              if 1 <= x <= x_cap]
        rs = [r for r in sorted({max(1, pR // 2), pR, min(pR * 2, rmax)}) if 1 <= r <= rmax]
        for X in xs:
            for R in rs:
                add(X, R)
        for R in (pR // 4, pR // 8, 16, 32):           # small-R0 column (P* over-predicts R0)
            if 1 <= R < pR and R <= rmax:
                add(pX, R)
        if rnumel <= ub_cap:                           # FILL column: exact rnumel covers wR==rnumel winners
            for X in (1, 2, 4, 8, 16, 32, 64, 128):    # powers of 2 <= 128 (min(x_cap,128) caps here)
                if X <= min(x_cap, 128):
                    add(X, rnumel)
        add(x_cap, 2)                                  # hugex anchors (tiny-R0 / large-X winners)
        add(x_cap, min(rnumel, 8))

    pairs = sorted(cands) or [(1, max(1, min(rnumel, 16384)))]  # fallback: 1 legal tile
    return [npu_triton_config_reduction(size_hints, x, r) for x, r in pairs]


def reduction(
    size_hints,
    reduction_hint=False,
    triton_meta=None,
    filename=None,
    inductor_meta=None,
):
    """args to @triton.heuristics()"""
    inductor_meta = {} if inductor_meta is None else inductor_meta
    inductor_meta["reduction_hint"] = reduction_hint
    if inductor_meta.get("no_x_dim"):
        size_hints = dict(size_hints)
        size_hints["x"] = 1
    elif inductor_meta.get("batch_invariant"):
        size_hints = dict(size_hints)
        _orig_x = size_hints.get("x", 1)
        if isinstance(_orig_x, int) and _orig_x > 64:
            size_hints["x"] = 64
        # Force a single fixed config to ensure the same kernel binary for all
        # batch sizes. Different XBLOCK values produce different kernel
        # binaries with different FP behavior on NPU. XBLOCK=64/R0_BLOCK=128
        # keeps [64,128]*5*4B*2 ~ 131KB within the 192KB UB limit, but still
        # honor the codegen-pinned floors: a staged kernel whose body needs
        # R0_BLOCK >= min_rblock cannot compile the hard-coded 128 tile
        # (tl.arange(0, 0)).
        _fixed_x = max(64, int(inductor_meta.get("min_xblock") or 1))
        _fixed_r = max(128, int(inductor_meta.get("min_rblock") or 1))
        return cached_autotune(
            size_hints,
            [npu_triton_config_reduction(size_hints, _fixed_x, _fixed_r)],
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            heuristic_type=HeuristicType.REDUCTION,
            filename=filename,
        )

    if triton_meta is None:
        raise ValueError("[triton_experimental] triton_meta must not be None")
    xnumel = size_hints.get("x", 1)
    # Collapse all reduction prefixes to a linear numel. For ND tile reductions
    # (triton.tile_reductions=True, e.g. var_mean over >=2 dims) size_hints carries
    # r0_/r1_; npu_triton_config_reduction -> triton_config_reduction ->
    # _get_nd_reduction_numels splits this linear r back into R0_BLOCK/R1_BLOCK.
    # Mirrors upstream _reduction_configs which does
    # `rnumel = get_total_reduction_numel(size_hints)` ("convert reductions to 1D").
    # For the single-reduction-dim case (len==2) this reduces to size_hints["r0_"].
    rnumel = functools.reduce(
        operator.mul, (v for k, v in size_hints.items() if k != "x")
    )
    _, divisor_hints, axis_hints = _extract_axis_hint_payloads(triton_meta)
    x_axis_count = _count_x_axis_hints(triton_meta)
    axis_hints = axis_hints[:x_axis_count]

    def reduction_cfg(x, r, *, num_stages=1, num_warps=None, register_intensive=False):
        return npu_triton_config_reduction(
            size_hints,
            x,
            r,
            num_stages=num_stages,
            num_warps=num_warps,
            register_intensive=register_intensive,
        )

    # Upstream heuristics read inductor_meta["min_rblock"]/["min_xblock"]
    # (pinned by the nested/staged codegen: kernel.min_rblock = ...) to keep
    # the derived-family block floors. The NPU reduction path generates its own
    # candidates, so enforce the same floors here: a kernel body that emits
    # tl.arange(0, R0_BLOCK // LOCAL_REDUCTION_SIZE) cannot compile with
    # R0_BLOCK < LOCAL_REDUCTION_SIZE (arange end <= start for every candidate).
    _min_rblock = inductor_meta.get("min_rblock")
    _min_xblock = inductor_meta.get("min_xblock")

    def _apply_min_blocks(configs):
        if _min_rblock is None and _min_xblock is None:
            return configs
        out = []
        for cfg in configs:
            xb = cfg.kwargs.get("XBLOCK")
            rb = cfg.kwargs.get("R0_BLOCK")
            if _min_rblock is not None and isinstance(rb, int) and rb < _min_rblock:
                continue
            if _min_xblock is not None and isinstance(xb, int) and xb < _min_xblock:
                continue
            out.append(cfg)
        if not out:
            # No legal candidate: force one tile that satisfies both floors.
            # XBLOCK must stay 1 when there is a single output element, or
            # check_config rejects the config before the floor can help.
            x0 = 1 if xnumel == 1 else max(1, int(_min_xblock or 1))
            r0 = max(1, int(_min_rblock or 1))
            out = [reduction_cfg(x0, r0)]
        return out

    if len(size_hints) in (2, 3):
        # Permute-gather rewrite (ncfg.enable_permute_gather): the codegen
        # rewrote the strided reduction load into a contiguous DMA + tl.gather,
        # which is only valid when the greedy tile chain gives the interior axis
        # the full XBLOCK run (real_block_row == 1). Pin exactly the config the
        # rewrite was validated against; a sweep would run other (XBLOCK, R0_BLOCK)
        # pairs whose real_block_row != 1 silently miscompile the gather.
        # Checked BEFORE pin_xr: the rewrite's emitted tiling is only valid
        # under this forced config, so the PG marker must win over the
        # diagnostic pin when both are set.
        _pg = triton_meta.get("npu_permute_gather")
        if _pg:
            return cached_autotune(
                size_hints,
                [reduction_cfg(int(_pg["XBLOCK"]), int(_pg["R0_BLOCK"]))],
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.REDUCTION,
                filename=filename,
            )

        # TEMP DIAGNOSTIC: pin a single (XBLOCK, R0_BLOCK) to measure the real
        # kernel at a chosen trip count. Remove after validation.
        _pin = _runtime_config(inductor_meta, "pin_xr")
        if _pin:
            _px, _pr = (int(v) for v in _pin.split(","))
            return cached_autotune(
                size_hints,
                [reduction_cfg(_px, _pr)],
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.REDUCTION,
                filename=filename,
            )

        # ``autotune_enhance`` uses the compact reduction formula unless the saved
        # ``autotune_fallback`` or an Inductor max-autotune setting requests the
        # exhaustive candidate cascade below. The formula candidates still have to
        # respect the codegen-pinned min_rblock/min_xblock floors.
        if (_runtime_config(inductor_meta, "autotune_enhance")
                and not _runtime_config(inductor_meta, "autotune_fallback")
                and not (inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False))):
            configs = _apply_min_blocks(
                _red_formula_configs(size_hints, triton_meta, inductor_meta)
            )
            configs = _apply_reduction_multibuffer_configs(
                configs, size_hints, triton_meta, inductor_meta
            )
            return cached_autotune(
                size_hints,
                configs,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.REDUCTION,
                filename=filename,
            )

        contiguous_r = rnumel if 256 <= rnumel <= 16384 else min(rnumel, 16384)
        contiguous_config = reduction_cfg(1, contiguous_r)
        outer_config = reduction_cfg(64, 8)
        tiny_config = reduction_cfg(2 * (256 // rnumel) if rnumel <= 256 else 1, min(rnumel, 16384))
        block_hints = triton_meta.get("block_hints", {}) if triton_meta else {}

        def _full_r_range(lo, hi):
            """Generate power-of-2 values from lo to hi inclusive."""
            vals = []
            v = lo
            while v <= hi:
                vals.append(v)
                v *= 2
            return vals

        if inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False):
            x_list = [1, 2, 4, 8, 16]
            r_list = _full_r_range(8, 16384)
        elif _runtime_config(inductor_meta, "autotune_enhance"):
            x_list = [1, 2, 4, 8, 16]
            r_list = _full_r_range(8, 16384)
        elif reduction_hint == ReductionHint.INNER:
            x_list = [1, 2, 4]
            r_list = _full_r_range(8, contiguous_r)
            if contiguous_r not in r_list:
                r_list.append(contiguous_r)
                r_list.sort()
        elif reduction_hint == ReductionHint.OUTER:
            x_list = [16, 32, 64, 128, 256, 512, 1024]
            r_list = _full_r_range(8, min(rnumel, 256))
        elif reduction_hint == ReductionHint.OUTER_TINY:
            x_list = [2 * (256 // rnumel) if rnumel <= 256 else 1]
            r_list = _full_r_range(8, min(rnumel, 2048))
        elif disable_pointwise_autotuning(inductor_meta):
            x_list = [32]
            r_list = [128]
        else:
            x_list = [1, 2, 4, 8, 16, 32, 64]
            r_list = _full_r_range(8, min(rnumel, 4096))

        # Hints add candidates; they do not constrain R0_BLOCK (see #5954).
        for hint_val in block_hints.get("R0_BLOCK_HINT", []):
            if isinstance(hint_val, int) and hint_val > 0 and hint_val not in r_list:
                r_list = sorted(set(r_list) | {hint_val})

        # Always include contiguous_r (the actual rnumel) as a candidate
        if isinstance(contiguous_r, int) and contiguous_r > 0 and contiguous_r not in r_list:
            r_list = sorted(set(r_list) | {contiguous_r})

        # ``elide_reduction_where``: for a static single-reduction-axis kernel fitting one
        # tile, offer two R0_BLOCK candidates: (1) rnumel — r0_mask all-true; (2) align_up
        # (rnumel, 32B) — 32B-aligned lane count (150→152 fp32). Both keep ONE tile so
        # codegen drops the accumulator tl.where: (1) has no pad lanes, (2)'s are neutralised
        # at the LOAD (other=identity). Bounded rnumel<=4096 so the tile fits UB.
        if (
            _runtime_config(inductor_meta, "elide_reduction_where")
            and isinstance(rnumel, int)
            and 0 < rnumel <= 4096
        ):
            # Strictest element-count alignment across all pointer operands:
            # the smallest dtype needs the most lanes to reach a 32-byte run,
            # so align to (32 // min_elem_bytes) lanes. Default 4B (fp32).
            _eb = _min_ptr_elem_bytes((triton_meta or {}).get("signature", {}))
            _lane_align = max(1, 32 // _eb)
            _aligned = (
                (rnumel + _lane_align - 1) // _lane_align
            ) * _lane_align
            # ADD the single-tile candidates; do NOT overwrite (that drops every smaller
            # R0_BLOCK, so a kernel whose single tile overflows UB — native_layernorm_bw:
            # 400KB tile vs 192KB — has no fitting fallback → all configs fail). Guard
            # elision is sound for ANY R0_BLOCK (pad/tail lanes neutralised at the LOAD,
            # not by assuming one tile), so we only make the aligned tile available.
            _extra = [rnumel]
            if _aligned != rnumel and _aligned <= 4096:
                _extra.append(_aligned)
            r_list = sorted(set(r_list) | set(_extra))

        # XBLOCK_HINT is especially important for multi-x-axis reductions.
        # Convert static per-axis block hints into legal reduction XBLOCK
        # candidates (powers of 2 dividing max_block=4096) so autotune can
        # explore tiles large enough to cover hint-guided x-axis structure.
        xblock_hint_vals = []
        for hint_val in block_hints.get("XBLOCK_HINT", []):
            if isinstance(hint_val, int) and hint_val > 0:
                xblock_hint_vals.append(hint_val)
        if xblock_hint_vals:
            x_hint_product = 1
            for v in xblock_hint_vals:
                x_hint_product *= v
            legal_xblocks = []
            v = 1
            while v <= 4096:
                if v >= min(x_hint_product, 4096):
                    legal_xblocks.append(v)
                v *= 2
            if not legal_xblocks:
                legal_xblocks = [4096]
            x_list = sorted(set(x_list) | set(legal_xblocks))

        if reduction_hint == ReductionHint.DEFAULT:
            if isinstance(xnumel, int) and xnumel > 0:
                x_list = sorted(set(x_list) | {32, 64})
            x_cap = 64
            # Small rnumel ⇒ small RBLOCK ⇒ UB headroom for a larger XBLOCK. The default
            # cap 64 is calibrated for rnumel ~1024+; scale it up when rnumel is small to
            # amortize per-launch overhead. UB budget ≈ XBLOCK*RBLOCK*4B*(loads+reductions+1)
            # *2; targeting ~4K tile elements leaves ~96KB of 192KB for intermediates.
            # Autotuner compile-failure-skip prunes anything that still overflows.
            if isinstance(rnumel, int) and rnumel > 0:
                rblock_p2 = 1 << (rnumel - 1).bit_length() if rnumel > 1 else 1
                rnumel_cap = max(64, 4096 // max(1, rblock_p2))
                x_cap = max(x_cap, min(4096, rnumel_cap))
            # Multi-x-axis reductions: divisor_hints encode tile shape via real_block_xN =
            # XBLOCK // divisor_N. A divisor d>1 needs XBLOCK ≥ d to put >1 element on that
            # axis (XBLOCK < d collapses it to length 1, starving the tile). Lift the cap to
            # several multiples of the largest divisor for aligned candidates above it.
            divisor_max = max((d for d in divisor_hints if isinstance(d, int) and d > 1), default=1)
            if divisor_max > 1:
                x_cap = max(x_cap, min(4096, divisor_max * 8))
            if xblock_hint_vals:
                x_cap = min(4096, max(x_cap, min(x_hint_product, 4096)))
            if isinstance(xnumel, int) and xnumel > 0:
                xnumel_p2 = 1 << (xnumel - 1).bit_length() if xnumel > 1 else 1
                x_cap = min(x_cap, xnumel_p2)
            # Backfill power-of-2 candidates up to the (possibly raised) cap.
            expanded = set(x_list)
            v = 1
            while v <= x_cap:
                expanded.add(v)
                v *= 2
            # Add divisor-aligned candidates so the tile covers the secondary x axis in one
            # launch (d=768 → 768,1536,3072 vs 512/1024 from power-of-2). GEOMETRIC not
            # linear: a small divisor (6=HEADS) with `m += divisor_max` emits x_cap/divisor
            # candidates (~683), ballooning autotune × the R range into thousands of configs.
            # Geometric (d,2d,4d,…) + hard cap 8 bounds the count to O(log(x_cap/divisor)).
            if divisor_max > 1:
                m = divisor_max
                added = 0
                while m <= x_cap and added < 8:
                    expanded.add(m)
                    added += 1
                    m *= 2
            x_list = sorted(x for x in expanded if 0 < x <= x_cap)

        if reduction_hint == ReductionHint.INNER:
            x_upper = min(int(xnumel), 4096) if isinstance(xnumel, int) and xnumel > 0 else 16
            x_candidates = set(x_list)
            v = 1
            while v <= x_upper:
                x_candidates.add(v)
                v *= 2
            x_list = sorted(x for x in x_candidates if x <= x_upper and x > 0) or [1]
        else:
            x_list = sorted({x for x in x_list if x > 0})

        # Unified r_cap: next_power_of_2(rnumel), hard max 65536
        r_cap = min(1 << (rnumel - 1).bit_length(), 65536) if isinstance(rnumel, int) and rnumel > 0 else 65536
        r_list = sorted({r for r in r_list if r > 0 and r <= r_cap})
        if not r_list:
            r_list = [max(8, 1 << (min(int(rnumel) if isinstance(rnumel, int) else 128, 4096) - 1).bit_length())]

        # Thin r_list to ≤6 values: always keep smallest, largest, contiguous_r; sample the
        # rest log-spaced. Also keep the "few-trips" sweet spot: reduction cost is dominated
        # by TRIP COUNT (rnumel // R0_BLOCK) since each trip has fixed overhead, so a narrow
        # R0 is ~1.4x slower than a fat one at the same tile size. Even-index sampling can
        # evict it (rnumel=512 drops R0=64 → T5 2.8x gap), so pin the smallest in-budget R0.
        _MAX_R_CANDIDATES = 6
        _TRIP_BUDGET = 8
        low_trip_r = None
        if isinstance(rnumel, int) and rnumel > _TRIP_BUDGET:
            _target = -(-rnumel // _TRIP_BUDGET)  # ceil(rnumel / budget)
            _target_p2 = 1 << (_target - 1).bit_length() if _target > 1 else 1
            cands = [r for r in r_list if r >= _target_p2]
            if cands:
                low_trip_r = min(cands)
        if len(r_list) > _MAX_R_CANDIDATES:
            must_keep = {r_list[0], r_list[-1]}
            if contiguous_r in r_list:
                must_keep.add(contiguous_r)
            if low_trip_r is not None:
                must_keep.add(low_trip_r)
            remaining_slots = _MAX_R_CANDIDATES - len(must_keep)
            others = [r for r in r_list if r not in must_keep]
            if remaining_slots > 0 and others:
                step = max(1, (len(others) - 1) / (remaining_slots - 1)) if remaining_slots > 1 else len(others)
                sampled = {others[int(round(i * step))] for i in range(remaining_slots) if int(round(i * step)) < len(others)}
            else:
                sampled = set()
            r_list = sorted(must_keep | sampled)

        base_configs = [
            reduction_cfg(x, r)
            for x in x_list
            for r in r_list
        ]

        if _runtime_config(inductor_meta, "autotune_enhance"):
            # The generic enhanced sweep is conservative, leaving a gap that hurts
            # RMSNorm-style backward reductions (INNER: x dynamic rows, r fixed 2048;
            # OUTER: x the 2048 weight axis, r dynamic rows): candidates jump from X<=16 to
            # huge XBLOCK_HINT (2048), missing the medium tiles that balance launch overhead,
            # UB pressure, and occupancy. Add explicit medium pairs; UB checks prune misfits.
            if reduction_hint == ReductionHint.INNER:
                extra_pairs = [
                    (8, 512), (8, 1024),
                    (16, 128), (16, 512), (16, 1024),
                    (32, 64), (32, 128), (32, 256),
                    (64, 64), (64, 128),
                ]
            elif reduction_hint == ReductionHint.OUTER:
                extra_pairs = [
                    (16, 128), (16, 512),
                    (32, 64), (32, 128), (32, 256),
                    (64, 32), (64, 64), (64, 128),
                    (128, 16), (128, 32), (128, 64),
                    (256, 16), (256, 32),
                ]
            else:
                extra_pairs = []
            seen_kwargs = {tuple(sorted(cfg.kwargs.items())) for cfg in base_configs}
            for x, r in extra_pairs:
                if isinstance(xnumel, int) and x > max(1, next_power_of_2(xnumel)):
                    continue
                if isinstance(rnumel, int) and r > max(1, next_power_of_2(rnumel)):
                    continue
                cfg = reduction_cfg(x, r)
                key = tuple(sorted(cfg.kwargs.items()))
                if key not in seen_kwargs:
                    base_configs.append(cfg)
                    seen_kwargs.add(key)

        if not (inductor_meta.get("max_autotune", False)
                or inductor_meta.get("max_autotune_pointwise", False)
                or _runtime_config(inductor_meta, "autotune_enhance")):
            preferred_configs = [contiguous_config, outer_config, tiny_config]
            for cfg in preferred_configs:
                if all(cfg.kwargs != existing.kwargs for existing in base_configs):
                    base_configs.append(cfg)

        configs = _apply_min_blocks(base_configs)
        configs = _apply_reduction_multibuffer_configs(
            configs, size_hints, triton_meta, inductor_meta
        )

        return cached_autotune(
            size_hints,
            configs,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            heuristic_type=HeuristicType.REDUCTION,
            filename=filename,
        )
    raise NotImplementedError(f"size_hints: {size_hints}")


def _apply_mix_order_config(configs, size_hints, inductor_meta, rnumel):
    """Apply upstream RSPLIT_SIZE post-processing and the NPU tile pin.

    Shared by the regular persistent-reduction path and the batch_invariant
    early return.  Both must emit RSPLIT_SIZE / NUM_STAGES: the mix-order
    kernel signature declares them as constexpr, and _precompile_config does
    not backfill uppercase constexpr args from metadata.
    """
    if not inductor_meta.get("RSPLIT_SIZE"):
        return configs
    # Upstream post-processing derives RSPLIT_SIZE / XBLOCK / NUM_STAGES per
    # config. The heuristic registry only exists in trees that ship mix-order
    # support; if it is missing, keep the incoming configs (XBLOCK /
    # NUM_STAGES are pinned below anyway).
    try:
        from torch._inductor.heuristics.registry import get_codegen_heuristic
    except ImportError:
        get_codegen_heuristic = None
    if get_codegen_heuristic is not None:
        reduction_heuristic = get_codegen_heuristic("reduction", "npu")
        configs = reduction_heuristic.apply_rsplit_size(
            configs,
            size_hints=size_hints,
            inductor_meta=inductor_meta,
        )
    # NPU hardware constraints (probed on 910B4 / triton-ascend 3.6):
    # - XBLOCK=1 mix-order kernels deadlock the device when two
    #   instances are enqueued back-to-back (autotune benching and
    #   real workloads both do this);
    # - several (XBLOCK, R0_BLOCK) shapes miscompile with
    #   NUM_STAGES=1 or num_warps=16 (zero / wrong rowsums);
    # - tiles above the UB budget fail bishengir compile with
    #   "Ub overflow detected".
    # Pin one proven-good tile and collapse the sweep, so autotune
    # never exercises the unsafe space. The tile is derived from the
    # real device UB budget instead of the 910B4 probe: codegen emits
    # R0BLOCK = next_power_of_2(rnumel), so the kernel footprint is
    # XBLOCK * R0BLOCK * _MIX_ORDER_UB_BYTES_PER_ELEM bytes.
    r0_block = next_power_of_2(rnumel)
    max_tile_elems = max(
        1, get_npu_ub_size_bytes() // _MIX_ORDER_UB_BYTES_PER_ELEM
    )
    # Read the pin from the metadata snapshot rather than the module-level
    # config: with parallel compilation the emitted wrapper can be loaded
    # (and its heuristic decorator re-run) in a worker process, where a
    # producer-side config.patch() never reached the worker's ncfg.
    pinned_xblock = _runtime_config(inductor_meta, "mix_order_xblock")
    npu_xblock = max(1, int(
        pinned_xblock
        or (4 if max_tile_elems // r0_block >= 4 else 2)
    ))
    if max_tile_elems // r0_block < 2:
        # XBLOCK=1 deadlocks back-to-back launches, so keep 2 rather
        # than trade a hang for a compile failure.
        log.warning(
            "mix-order tile [%d, %d] exceeds the %d-byte UB budget; "
            "keeping XBLOCK=2 and relying on bishengir to reject it",
            npu_xblock,
            r0_block,
            get_npu_ub_size_bytes(),
        )
    # RSPLIT_SIZE must be a multiple of XBLOCK. Codegen emits
    #   for _ in tl.range(0, min(RSPLIT_SIZE, xnumel - xoffset), XBLOCK)
    # and xmask only guards the global xnumel, so an XBLOCK that does not
    # divide RSPLIT_SIZE makes the last iteration of one program read into
    # the next program's slice. Upstream apply_rsplit_size derives XBLOCK
    # under this constraint, but the NPU tile pin above overrides it
    # afterwards -- re-validate it here.
    try:
        rsplit_size = max(1, int(inductor_meta["RSPLIT_SIZE"]))
    except (TypeError, ValueError):
        rsplit_size = 1
    if configs and "RSPLIT_SIZE" in configs[0].kwargs:
        try:
            rsplit_size = max(1, int(configs[0].kwargs["RSPLIT_SIZE"]))
        except (TypeError, ValueError):
            pass
    # Largest power-of-two tile not exceeding the pin that divides
    # RSPLIT_SIZE. The pin is 2/4 on the normal path and RSPLIT_SIZE is a
    # power of two (clamped to [16, 128] by the heuristic, or the user
    # override), so this only shrinks for explicit small overrides.
    xblock = max(1, min(npu_xblock, rsplit_size))
    xblock = 1 << (xblock.bit_length() - 1)
    while xblock > 1 and rsplit_size % xblock:
        xblock //= 2
    if xblock != npu_xblock:
        log.warning(
            "mix-order XBLOCK=%d does not divide RSPLIT_SIZE=%d; "
            "pinning XBLOCK=%d instead",
            npu_xblock,
            rsplit_size,
            xblock,
        )
    if xblock == 1:
        # XBLOCK=1 deadlocks back-to-back launches, but a larger tile would
        # read across program boundaries; keep the correct tiling and surface
        # the risk instead of miscompiling the reduction.
        log.warning(
            "mix-order RSPLIT_SIZE=%d admits only XBLOCK=1; "
            "back-to-back launches may deadlock",
            rsplit_size,
        )
    npu_xblock = xblock
    try:
        from torch._inductor.runtime.hints import (
            mix_order_reduction_max_num_stages,
        )
    except ImportError:
        # torch 2.14 ships mix-order scheduling and apply_rsplit_size but
        # not this helper: it inlines the same stage cap in
        # heuristics/triton_codegen/reduction.py. Mirror that formula so the
        # pinned tile keeps a valid stage bound on 2.14 instead of failing
        # the compile.
        def mix_order_reduction_max_num_stages(rnumel_hint, inductor_meta):
            if not inductor_meta.get(
                "mix_order_reduction_allow_multi_stages", True
            ):
                return 1
            if inductor_meta.get("uses_device_tma"):
                return 1
            return 2 if rnumel_hint is not None and rnumel_hint > 8192 else 3
    npu_num_stages = mix_order_reduction_max_num_stages(rnumel, inductor_meta)
    for c in configs:
        # The kernel signature declares RSPLIT_SIZE as a constexpr; trees
        # without the upstream apply_rsplit_size registry would otherwise
        # never put it into c.kwargs and codegen would fail on the missing
        # argument.
        # Overwrite instead of setdefault: RSPLIT_SIZE has already been
        # normalised to a valid value above (>= 1), so an invalid value that
        # came in on the config must not survive.
        c.kwargs["RSPLIT_SIZE"] = rsplit_size
        c.kwargs["XBLOCK"] = npu_xblock
        c.kwargs["NUM_STAGES"] = npu_num_stages
        c.num_warps = int(_runtime_config(inductor_meta, "mix_order_num_warps"))
    return configs[:1]


def persistent_reduction(
    size_hints,
    reduction_hint=False,
    triton_meta=None,
    filename=None,
    inductor_meta=None,
):
    """Persistent reduction reuses the reduction autotune config generation
    but emits a PERSISTENT_REDUCTION heuristic type (no loop over R)."""
    inductor_meta = {} if inductor_meta is None else inductor_meta
    inductor_meta["reduction_hint"] = reduction_hint
    if inductor_meta.get("no_x_dim"):
        size_hints = dict(size_hints)
        size_hints["x"] = 1

    if triton_meta is None:
        raise ValueError("[triton_experimental] triton_meta must not be None")
    xnumel = size_hints.get("x", 1)
    rnumel = size_hints["r0_"]
    _, _, axis_hints = _extract_axis_hint_payloads(triton_meta)
    x_axis_count = _count_x_axis_hints(triton_meta)
    axis_hints = axis_hints[:x_axis_count]

    def persistent_cfg(x, r, *, num_stages=1, num_warps=None):
        cfg = npu_triton_config_reduction(
            size_hints,
            x,
            r,
            num_stages=num_stages,
            num_warps=num_warps,
        )
        cfg.kwargs["R0_BLOCK"] = r
        return cfg

    if inductor_meta.get("batch_invariant") and not inductor_meta.get("no_x_dim"):
        # batch_invariant: pin a single config so every batch size compiles the
        # same kernel binary. XBLOCK is pinned to 64 (matching reduction()'s
        # batch_invariant pinning); R0_BLOCK is derived from rnumel, which is
        # static across batch sizes. no_x_dim keeps the generic path: x is
        # constantly 1 there, so its config list is already batch-stable.
        size_hints = dict(size_hints)
        if isinstance(size_hints.get("x"), int) and size_hints["x"] > 64:
            size_hints["x"] = 64
        r_fixed = rnumel if isinstance(rnumel, int) and rnumel > 0 else next_power_of_2(rnumel)
        cfg = persistent_cfg(64, r_fixed)
        cfg.kwargs.pop("R0_BLOCK", None)
        # A batch_invariant mix-order kernel also declares RSPLIT_SIZE /
        # NUM_STAGES as constexpr args; run the same post-processing as the
        # generic path instead of returning a config that only has XBLOCK.
        configs = _apply_mix_order_config(
            [cfg], size_hints, inductor_meta, rnumel
        )
        return cached_autotune(
            size_hints,
            configs,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            filename=filename,
            heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
        )

    if len(size_hints) == 2:
        block_hints = triton_meta.get("block_hints", {}) if triton_meta else {}

        def _full_r_range(lo, hi):
            vals = []
            v = lo
            while v <= hi:
                vals.append(v)
                v *= 2
            return vals

        if inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False):
            x_list = [1, 2, 4, 8, 16]
            r_list = _full_r_range(8, 16384)
        elif _runtime_config(inductor_meta, "autotune_enhance"):
            x_list = [1, 2, 4, 8, 16]
            r_list = _full_r_range(8, 16384)
        elif reduction_hint == ReductionHint.INNER:
            contiguous_r = rnumel if 256 <= rnumel <= 16384 else min(rnumel, 16384)
            x_list = [1, 2, 4]
            r_list = _full_r_range(8, contiguous_r)
            if contiguous_r not in r_list:
                r_list.append(contiguous_r)
                r_list.sort()
        elif reduction_hint == ReductionHint.OUTER:
            x_list = [16, 32, 64, 128, 256, 512, 1024]
            r_list = _full_r_range(8, min(rnumel, 256))
        elif reduction_hint == ReductionHint.OUTER_TINY:
            x_list = [2 * (256 // rnumel) if rnumel <= 256 else 1]
            r_list = _full_r_range(8, min(rnumel, 2048))
        elif disable_pointwise_autotuning(inductor_meta):
            x_list = [32]
            r_list = [128]
        else:
            x_list = [1, 2, 4, 8, 16, 32, 64]
            r_list = _full_r_range(8, min(rnumel, 4096))

        # Always include rnumel itself as a candidate (avoids tl.where overhead)
        if isinstance(rnumel, int) and rnumel >= 8 and rnumel not in r_list:
            r_list.append(rnumel)
            r_list.sort()

        # Hints add candidates; they do not constrain R0_BLOCK (see #5954).
        for hint_val in block_hints.get("R0_BLOCK_HINT", []):
            if isinstance(hint_val, int) and hint_val > 0 and hint_val not in r_list:
                r_list = sorted(set(r_list) | {hint_val})

        # Persistent reduction: shared static RBLOCK rule with NPUTritonKernel.
        r_block = (
            persistent_reduction_rblock(rnumel)
            if isinstance(rnumel, int)
            else next_power_of_2(rnumel)
        )
        r_list = [r_block]

        # Align x_list upper bound with XBLOCK_HINT, bounded by UB capacity so
        # persistent reductions do not compile guaranteed-overflow large XBLOCKs.
        max_x_ub = max(1, _NPU_UB_CAPACITY_BYTES // max(1, int(r_block) * 4 * 2))
        xblock_hint_vals = []
        for hint_val in block_hints.get("XBLOCK_HINT", []):
            if isinstance(hint_val, int) and hint_val > 0:
                xblock_hint_vals.append(hint_val)
        if xblock_hint_vals:
            x_hint_product = 1
            for v in xblock_hint_vals:
                x_hint_product *= v
            # Add powers of 2 up to min(hint, UB ceiling, 4096)
            x_upper = min(x_hint_product, max_x_ub, 4096)
            v = 1
            while v <= x_upper:
                if v not in x_list:
                    x_list.append(v)
                v *= 2
            x_list = sorted(set(x_list))

        # Cap x_list by both xnumel and UB ceiling (always keeping at least [1])
        x_cap = max_x_ub
        if isinstance(xnumel, int) and xnumel > 0:
            x_cap = min(x_cap, xnumel)
        x_list = sorted({x for x in x_list if 0 < x <= x_cap}) or [1]

        configs = [
            persistent_cfg(x, r)
            for x in x_list
            for r in r_list
        ]
        configs = _apply_reduction_multibuffer_configs(
            configs,
            size_hints,
            triton_meta,
            inductor_meta,
            default_rblock=r_block,
            is_persistent=True,
        )

        configs = _apply_mix_order_config(
            configs, size_hints, inductor_meta, rnumel
        )

        # R0_BLOCK is hardcoded in codegen_static_numels, not a constexpr arg
        for c in configs:
            c.kwargs.pop("R0_BLOCK", None)

        if disable_pointwise_autotuning(inductor_meta):
            configs = configs[:1]

        return cached_autotune(
            size_hints,
            configs,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            filename=filename,
            heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
        )
    raise NotImplementedError(f"persistent_reduction size_hints: {size_hints}")


def foreach(size_hints, triton_meta, filename=None, inductor_meta=None):
    """Pick the shared XBLOCK config for TE combo members.

    Combo codegen supplies ``combo_xblock`` in metadata. The config kwarg also
    supplies the XBLOCK constexpr expected by the generated kernel signature.

    When ``te_combo_allow_autotune`` is on, neighbours of the codegen-time
    default XBLOCK (halved / doubled within bounds) are offered as candidates
    and cached_autotune benchmarks them to pick the fastest; otherwise the
    single codegen default is used.
    """
    inductor_meta = {} if inductor_meta is None else inductor_meta
    combo_meta = inductor_meta.get("te_combo_meta") or {}
    xblock = int(combo_meta.get("combo_xblock") or _TE_COMBO_DEFAULT_XBLOCK)

    # XBLOCK is the only tuning axis a TE combo has: every member shares the
    # same constexpr, and each candidate compiles its own binary. Offer the
    # neighbours of the codegen-time default so cached_autotune can choose.
    #
    # Read through the metadata snapshot, not the global: a persistent worker
    # started before te_config.patch() would still see the old value, and a
    # cache restored in another scope has no patch around it at all.
    cands = [xblock]
    if _runtime_config(inductor_meta, "te_combo_allow_autotune"):
        cands = []
        for shift in range(
            -_TE_COMBO_XBLOCK_TUNE_HALVINGS, _TE_COMBO_XBLOCK_TUNE_DOUBLINGS + 1
        ):
            v = xblock << shift if shift >= 0 else xblock >> (-shift)
            if _TE_COMBO_XBLOCK_MIN <= v <= _TE_COMBO_XBLOCK_MAX and v not in cands:
                cands.append(v)
        # Keep the codegen-time default even if it sits outside the tuned
        # window; dropping it can leave a shape with no workable XBLOCK.
        if xblock not in cands:
            cands.append(xblock)
        # Not collapsing candidates that would compile the same binary: that
        # needs each member's numel, and ``foreach`` is handed only the x axis
        # size hint. real_block is min(member_numel, XBLOCK), so a member
        # shorter than every candidate does make the candidates equivalent --
        # but deciding that here would mean inferring the member length from a
        # hint that does not carry it, and guessing wrong drops a candidate
        # that would have won. Leave the duplicates to the compile cache.
        # Same gate the pointwise/reduction families honour, so a caller that
        # disabled pointwise autotuning does not get it through this path --
        # except under an explicit max_autotune / max_autotune_pointwise request,
        # where pointwise() and reduction() still autotune, so foreach() matches.
        if len(cands) <= 1 or (
            disable_pointwise_autotuning(inductor_meta)
            and not (inductor_meta.get("max_autotune", False) or inductor_meta.get("max_autotune_pointwise", False))
        ):
            cands = [xblock]

    num_warps = int(combo_meta.get("combo_num_warps") or 8)
    configs = [Config({"XBLOCK": v}, num_warps=num_warps, num_stages=1) for v in cands]
    return cached_autotune(
        size_hints,
        configs,
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=HeuristicType.POINTWISE,
        filename=filename,
    )


def grid(*numels):
    """
    Helper function to compute triton grids for NPU.
    Used in NPU kernel dispatch: grid_0 = number of AI-vector cores
    (chip-dependent — see _NPU_TOTAL_CORES), grid_1 and grid_2 are
    computed from numels.
    """
    if len(numels) == 1:
        xnumel, ynumel, znumel = numels[0], None, None
    elif len(numels) == 2:
        xnumel, ynumel, znumel = numels[1], numels[0], None
    elif len(numels) == 3:
        xnumel, ynumel, znumel = numels[2], numels[1], numels[0]
    else:
        raise AssertionError(f"invalid size for numels {len(numels)}")

    def get_grid_dim(numel, block, block_hint):
        if numel is None:
            return 1
        if block is None:
            return numel
        if isinstance(block_hint, (list, tuple)) and any(h == -1 for h in block_hint):
            return ceildiv(numel, block)
        if len(block_hint) == 0:
            raise AssertionError("Length of BLOCK_HINT cannot be 0.")
        real_blocks = []
        divisor = 1
        for node_length in block_hint:
            real_blocks.append(
                node_length
                if node_length <= (block // divisor)
                else (block // divisor)
                if (block > divisor)
                else 1
            )
            divisor *= int(node_length)

        total_grid = 1
        for idx in range(len(block_hint)):
            total_grid *= ceildiv(block_hint[idx], real_blocks[idx])
        return total_grid

    max_grid_dims = config.triton.max_tiles

    def grid_fn(meta):
        if "RSPLIT_SIZE" in meta:
            # mix-order: each grid program owns an RSPLIT_SIZE-wide x tile
            # (the body loops tl.range(0, split_size, XBLOCK) inside it).
            # Keep one masked program for an empty input, matching the
            # static launcher's max(1, ...) grid.
            rsplit_size = max(1, int(meta["RSPLIT_SIZE"]))
            x_grid = max(1, ceildiv(xnumel, rsplit_size))
        else:
            x_grid = get_grid_dim(
                xnumel, meta.get("XBLOCK", 1), meta.get("XBLOCK_HINT", 1)
            )
        y_grid = get_grid_dim(
            ynumel, meta.get("YBLOCK", None), meta.get("YBLOCK_HINT", 1)
        )

        MAX_Y_GRID = get_max_y_grid()
        if znumel is None and max_grid_dims <= 2:
            div = ceildiv(y_grid, MAX_Y_GRID)
            y_grid = y_grid // div
            z_grid = div
        else:
            z_grid = get_grid_dim(
                znumel, meta.get("ZBLOCK", None), meta.get("ZBLOCK_HINT", 1)
            )
            torch._check(
                y_grid <= MAX_Y_GRID,
                lambda: f"Generated y grid beyond 2^16 ({y_grid}) not supported with z dimension present.",
            )

        return (x_grid, y_grid, z_grid)

    return grid_fn


def template(num_stages, num_warps, triton_meta, filename=None, inductor_meta=None, **_kwargs):
    from torch_npu._inductor.runtime.triton_heuristics import template as npu_template

    return npu_template(
        num_stages=num_stages,
        num_warps=num_warps,
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        filename=filename,
        **_kwargs,
    )
