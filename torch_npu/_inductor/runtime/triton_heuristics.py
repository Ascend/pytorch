# This file is based on triton_heuristics with heuristics designed for NPU
import copy
import functools
from functools import lru_cache
import logging
import dataclasses
import math
import os
import re
import time
import shutil
import hashlib
import csv
import uuid
import threading
from itertools import count
from typing import Any, Dict, Literal, Optional, Union, List
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import torch
from torch._logging import warning_once
import triton
from torch._dynamo.testing import rand_strided
from torch._inductor import config
from torch._inductor.codecache import split_aot_inductor_output_path, write
from torch._inductor.runtime.autotune_cache import AutotuneCache
from torch._inductor.runtime.benchmarking import TritonBenchmarker
from torch._inductor.runtime.runtime_utils import (
    create_bandwidth_info_str,
    get_num_bytes,
)
from torch_npu._inductor.runtime.npu_tma_allocator import _install_npu_tma_runtime_allocator
from torch._inductor.utils import triton_version_uses_attrs_dict
from torch.utils._ordered_set import OrderedSet
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    CachingAutotunerPlugin,
    _enforce_reduction_config_block_minimums,
    DEFER,
    HeuristicType,
    unique_configs,
    hash_configs,
    Config,
    ASTSource,
    _find_names,
    get_first_attr,
    collected_calls,
    _dump_launch_params,
    builtins,
    NoTritonConfigsError,
    TritonCompileResult,
    GridExpr,
    config_to_dict,
    config_from_dict,
    compute_required_storage_length,
)
from .symbolic_grouping import (
    UnsupportedGroupedPlan,
    bucketize,
    build_group_representatives,
    find_primary_feature_index,
    is_open_bucket_group,
)
# used for wrapper codegen, do not remove this
from torch._inductor.runtime.triton_heuristics import (  # noqa: F401
    fixed_config,
    user_autotune,
    split_scan,
    FixedGrid,
    SequentialComboKernelGrid as BaseSequentialComboKernelGrid,
    PrecomputedGrid,
    Grid1D,
    Grid2D,
    Grid2DWithYZOverflow,
    Grid3D
)

from torch._inductor.runtime.runtime_utils import triton_hash_to_path_key
from torch._inductor.triton_bundler import TritonBundler
try:
    from triton import knobs
except ImportError:
    knobs = None

try:
    from triton.backends.compiler import GPUTarget
    from triton.runtime.autotuner import OutOfResources
    import torch.autograd.profiler as autograd_profiler
except ImportError:
    GPUTarget = None
    OutOfResources = None
    autograd_profiler = None

import torch_npu

from torch_npu._inductor.npu_compare import check_accuracy_triton

from .tile_generator import TileGenerator, ub_overflow_retry_configs
from .combo_tile_generator import ComboTileGenerator
from ..codegen.triton_utils import NPUKernelType
from ..config import log, autotune_continue_on_failure
from .. import config as npu_config
from ..profiler import simple_trace_handler, mspti_batch_benchmark

kernel_idx = count()
benchmarker = TritonBenchmarker()


class SequentialComboKernelGrid(BaseSequentialComboKernelGrid):
    """Flatten NPU subkernel split axes onto the single combo launch dimension."""

    def generate(self, meta, is_lazy=False):
        combo = self.inductor_meta["combo_grid_meta"]
        if "subkernel_grids" in combo:
            grids = [self.product([
                self.ceildiv(numel, meta.get(block, block)) for numel, block in axes
            ]) if axes else 1 for axes in combo["subkernel_grids"]]
            selected = meta.get("NPU_SUBKERNEL", -1)
            self.x_grid = grids[selected] if selected >= 0 else self.summation(grids)
            self.y_grid = self.z_grid = 1
            return
        if "split_numels" not in combo:
            return super().generate(meta, is_lazy=is_lazy)
        block = combo["split_block"]
        block_value = meta.get(block, meta.get("XBLOCK", block)) if is_lazy else meta.get(block, block)
        self.x_grid = self.summation(
            [
                1 if no_split else self.ceildiv(numel, block_value)
                for numel, no_split in zip(combo["split_numels"], combo["no_split"])
            ]
        )
        self.y_grid = 1
        self.z_grid = 1


def _metadata_value(metadata, name, default=None):
    """Read a compiler metadata field from both supported metadata shapes."""
    if isinstance(metadata, dict):
        return metadata.get(name, default)
    return getattr(metadata, name, default)


def _get_sync_block_lock_num(metadata):
    """Return a non-zero lock marker for legacy consumers.

    Triton-Ascend 3.6 replaced the old ``lock_num`` field with the packed
    ``sync_block_lock_layout`` field.  The C++ wrapper receives both fields;
    this helper keeps the old parameter non-zero for code paths (such as the
    experimental fast launcher) that only need to know whether a lock exists.
    """
    lock_num = int(_metadata_value(metadata, "lock_num", 0) or 0)
    layout = int(_metadata_value(metadata, "sync_block_lock_layout", 0) or 0)
    # A layout is a packed count, not an int64-slot count.  It is nevertheless
    # a useful non-zero marker for consumers that only decide whether the fast
    # launcher is safe to use.
    return max(lock_num, layout, 0)


def _get_sync_block_lock_layout(metadata):
    """Return Triton-Ascend's packed ordered/unordered lock layout."""
    return max(
        int(_metadata_value(metadata, "sync_block_lock_layout", 0) or 0),
        0,
    )


class CompileThreadPool:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=npu_config.precompile_thread_num)
        self.warmup()

    def warmup(self):
        event = threading.Event()

        def worker():
            event.wait()

        tasks = []
        for _ in range(npu_config.precompile_thread_num):
            tasks.append(self.submit(worker))
        event.set()
        for future in tasks:
            future.result()

    def submit(self, fn, *args, **kwargs):
        return self.pool.submit(fn, *args, **kwargs)

compile_thread_pool = CompileThreadPool()


def npu_profiler_session_active():
    """Whether a torch_npu profiler session is already tracing in this process.

    The NPU profiler backend is a process-wide singleton. A session opened
    inside another one finalizes the shared trace when it exits, so the outer
    session loses its data and reports "Profiler is not initialized". Autotune
    must therefore never open a profiler while the caller is profiling.
    """
    try:
        from torch_npu.profiler._profiler_path_creator import ProfPathCreator
        return bool(ProfPathCreator().is_prof_inited)
    except Exception as exc:  # the probe must never break a kernel launch
        log.debug("could not probe the torch_npu profiler state: %s", exc)  # noqa: G200
        return False


@contextmanager
def create_profiler(torch_path, wait=0, warmup=1, active=1, repeat=1, skip_first=1):
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0, )
    profile_path = torch_path
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            schedule=torch_npu.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first),
            on_trace_ready=simple_trace_handler(profile_path),
            experimental_config=experimental_config) as prof:
        yield prof

def delete_file_base(base_path):
    if os.path.exists(base_path):
        shutil.rmtree(base_path)

def read_device_time(torch_path, triton_only=True, return_list=True):
    for root, _, files in os.walk(torch_path):
        for file in files:
            if file != 'kernel_details.csv':
                continue
            target_file = os.path.join(root, file)
            with open(target_file, newline='') as csvfile:
                durations = []
                reader = csv.DictReader(csvfile)
                for row_read in reader:
                    durations.append(float(row_read['Duration(us)']))
            if return_list:
                return durations
            ret = sum(durations) / len(durations)
            return ret
    delete_file_base(torch_path)
    raise RuntimeError(f"Could not find kernel_details.csv from dir {torch_path}")

def _summarize_statistics(times, quantiles, return_mode):
    if quantiles is not None:
        ret = torch.quantile(times, torch.tensor(quantiles, dtype=torch.float)).tolist()
        if len(ret) == 1:
            ret = ret[0]
        return ret
    if return_mode == "all":
        return times.tolist()
    return getattr(torch, return_mode)(times).item()

def do_bench_using_profiling_npu(fn, warmup=2, rep=10, grad_to_none=None, quantiles=None, return_mode="mean"):
    if return_mode not in ["min", "max", "mean", "median", "all"]:
        raise RuntimeError("return_mode must be one of 'min', 'max', 'mean', 'median', 'all'")

    stream = torch.npu.current_stream()
    stream.synchronize()

    # Warm-up
    for _ in range(warmup):
        fn()
    stream.synchronize()

    random_uuid = uuid.uuid4().hex
    md5_hash = hashlib.md5(random_uuid.encode()).hexdigest()
    torch_path = os.path.join(os.getcwd(), "profile_result", f"triton_{md5_hash}")
    with create_profiler(torch_path, active=8) as prof:
        stream.synchronize()
        for _ in range(rep + 10):
            fn()
            prof.step()
        stream.synchronize()
    times = read_device_time(torch_path, triton_only=False, return_list=True)
    delete_file_base(torch_path)
    return _summarize_statistics(torch.tensor(times), quantiles, return_mode)

@dataclasses.dataclass
class GridNpu(GridExpr):
    numels: List[str] = None
    mode: Literal["python", "cpp"] = "python"

    def generate(self, meta: dict[str, int]) -> None:
        numel_args = []
        split_axis = meta.get("split_axis", None)
        split_blocks = meta.get("split_blocks", None)
        if split_axis is None or split_blocks is None:
            raise RuntimeError(
                f"Could not get split_axis or split_blocks from meta {meta}."
            )

        def grid_fn(i):
            if i >= len(split_axis):
                return "1"
            axis = split_axis[i]
            block = split_blocks[i]
            if block is None or block == 1:
                return self.numels[axis]
            if self.mode == "python":
                return f"({self.numels[axis]} + {block} - 1) // {block}"
            else:
                return f"(({self.numels[axis]} + ({block} - 1)) / ({block}))"

        self.x_grid = grid_fn(0)
        self.y_grid = grid_fn(1)
        self.z_grid = grid_fn(2)

def is_namedtuple_isinstance(obj):
    return (
        isinstance(obj, tuple) and
        hasattr(obj, '_fields') and
        hasattr(obj, '_asdict') and
        callable(obj._asdict)
    )

class GridExprNpu(GridExpr):
    @staticmethod
    def from_meta_and_set_numel(
        inductor_meta: dict[str, Any],
        cfg: Union[Config, dict[str, int]],
        numels: List[str],
        mode: Literal["python", "cpp"] = "python",
    ) -> GridExpr:
        grid_type = inductor_meta["grid_type"]

        grid_cls = globals().get(grid_type)
        if grid_cls is None:
            return GridExpr.from_meta(inductor_meta, cfg, mode)
        if not issubclass(grid_cls, GridNpu):
            grid = grid_cls(inductor_meta=inductor_meta, mode=mode)
            if isinstance(cfg, Config):
                cfg = config_to_dict(cfg)
            grid.generate(cfg)
            return grid

        grid = grid_cls(inductor_meta=inductor_meta, mode=mode, numels=numels)
        runtime_block_names = tuple(inductor_meta.get("runtime_block_arg_names", ()))
        if runtime_block_names:
            axis_names = tuple(inductor_meta.get("axis_names", ()))
            runtime_axes = []
            for block_name in runtime_block_names:
                axis_name = block_name.removesuffix("BLOCK").lower()
                if axis_name not in axis_names:
                    raise RuntimeError(
                        f"runtime block grid path could not resolve runtime block axis {axis_name}"
                    )
                runtime_axes.append(axis_names.index(axis_name))

            def runtime_grid_fn(i):
                if i >= len(runtime_axes):
                    return "1"
                axis = runtime_axes[i]
                block = runtime_block_names[i]
                if block is None or block == 1:
                    return numels[axis]
                if mode == "python":
                    return f"({numels[axis]} + {block} - 1) // {block}"
                return f"(({numels[axis]} + ({block} - 1)) / ({block}))"

            grid.x_grid = runtime_grid_fn(0)
            grid.y_grid = runtime_grid_fn(1)
            grid.z_grid = runtime_grid_fn(2)
            return grid

        if isinstance(cfg, Config):
            cfg = config_to_dict(cfg)
        grid.generate(cfg)
        return grid

    @staticmethod
    def from_grouped_meta_and_numel(
        inductor_meta: dict[str, Any],
        cfg: Union[Config, dict[str, int]],
        numels: List[str],
        runtime_block_names: tuple[str, ...],
        mode: Literal["python", "cpp"] = "python",
    ) -> GridExpr:
        grid_type = inductor_meta["grid_type"]
        grid_cls = globals().get(grid_type)
        if not issubclass(grid_cls, GridNpu):
            raise RuntimeError(
                f"grouped grid path expects GridNpu-compatible grid, got {grid_type}"
            )
        grid = grid_cls(inductor_meta=inductor_meta, mode=mode, numels=numels)
        axis_names = tuple(inductor_meta.get("axis_names", ()))
        runtime_axes = []
        for block_name in runtime_block_names:
            axis_name = block_name.removesuffix("BLOCK").lower()
            if axis_name not in axis_names:
                raise RuntimeError(
                    f"grouped grid path could not resolve runtime block axis {axis_name}"
                )
            runtime_axes.append(axis_names.index(axis_name))

        def grouped_grid_fn(i):
            if i >= len(runtime_axes):
                return "1"
            axis = runtime_axes[i]
            block = runtime_block_names[i]
            if block is None or block == 1:
                return numels[axis]
            if mode == "python":
                return f"({numels[axis]} + {block} - 1) // {block}"
            return f"(({numels[axis]} + ({block} - 1)) / ({block}))"

        grid.x_grid = grouped_grid_fn(0)
        grid.y_grid = grouped_grid_fn(1)
        grid.z_grid = grouped_grid_fn(2)
        return grid


def _create_launcher_grid(
    inductor_meta,
    cfg,
    numels,
    runtime_block_names,
):
    if inductor_meta.get("group_enabled", False):
        return GridExprNpu.from_grouped_meta_and_numel(
            inductor_meta,
            cfg,
            numels,
            runtime_block_names=runtime_block_names,
        )
    return GridExprNpu.from_meta_and_set_numel(inductor_meta, cfg, numels)


class TritonCompileResultNpu(TritonCompileResult):
    def make_launcher(self):
        cfg = self.config
        compile_meta = self.compile_meta
        binary = self.kernel
        fn = binary.src.fn
        binary._init_handles()

        known_constants = OrderedSet(
            arg for i, arg in enumerate(fn.arg_names) if i in fn.constexprs
        )
        none_args = OrderedSet(
            k
            for k, v in compile_meta["constants"].items()
            if v is None and k not in known_constants
        )
        none_args = none_args.difference(OrderedSet(compile_meta["signature"].keys()))

        if triton_version_uses_attrs_dict():
            runtime_block_names = tuple(
                self.inductor_meta.get("runtime_block_arg_names", ())
            )
            runtime_block_set = set(runtime_block_names)
            cfg_dict = config_to_dict(cfg)

            # 构造 constexpr 参数的字面量替换字典（保留 runtime block 参数）。
            # 用 repr 序列化，使 dtype 常量(如 tl.float32)生成可解析的限定名
            # "triton.language.float32"，而非 str 的裸名 "fp32"；字符串常量保持 r-string。
            def _convert_constant(constant):
                if isinstance(constant, str):
                    return "r'" + constant + "'"
                return repr(constant)

            repl = {}
            for i in fn.constexprs:
                arg = fn.arg_names[i]
                if arg in runtime_block_set:
                    continue
                if arg in compile_meta["constants"]:
                    repl[arg] = _convert_constant(compile_meta["constants"][arg])
                elif arg in cfg_dict:
                    repl[arg] = _convert_constant(cfg_dict[arg])

            # def_args: 过滤 constexpr 参数（保留 runtime block 参数），
            # 因为调用 launcher 时不传 constexpr 参数
            def_args = [
                arg
                for i, arg in enumerate(fn.arg_names)
                if i not in fn.constexprs or arg in runtime_block_set
            ]
            # call_args: 过滤不在 signature 里的参数（如 X0BLOCK_SUB），
            # constexpr 参数用字面量替换（因为 make_launcher 生成 wrapper 时
            # 期望所有 signature 参数，包括 constexpr）
            call_args = []
            for arg in fn.arg_names:
                if arg not in compile_meta["signature"]:
                    continue
                if arg in repl:
                    call_args.append(repl[arg])
                else:
                    call_args.append(arg)
        else:
            call_args = [
                arg
                for i, arg in enumerate(fn.arg_names)
                if i not in fn.constexprs and arg not in none_args
            ]
            cfg_dict = config_to_dict(cfg)
            runtime_block_names = tuple(
                self.inductor_meta.get("runtime_block_arg_names", ())
            )
            def_args = filter_launcher_def_args(
                fn.arg_names,
                cfg_dict,
                none_args,
                runtime_block_names,
            )

        if self.inductor_meta.get("group_enabled", False):
            runtime_block_names = tuple(
                self.inductor_meta.get("runtime_block_append_order", ())
            )
            missing_runtime_block_names = [
                name
                for name in runtime_block_names
                if name not in def_args or name not in call_args
            ]
            if missing_runtime_block_names:
                raise RuntimeError(
                    "Grouped launcher is missing runtime block args: "
                    f"{missing_runtime_block_names}"
                )

        binary_shared = (
            binary.shared if hasattr(binary, "shared") else binary.metadata.shared
        )
        if is_namedtuple_isinstance(binary.packed_metadata):
            binary.packed_metadata = binary.packed_metadata._asdict()
        if knobs is None:
            launcher_enter = binary.__class__.launch_enter_hook
            launcher_exit = binary.__class__.launch_exit_hook
        else:
            launcher_enter = knobs.runtime.launch_enter_hook
            launcher_exit = knobs.runtime.launch_exit_hook
        scope = {
            "grid_meta": cfg.kwargs,
            "bin": binary,
            "launch_enter_hook": launcher_enter,
            "launch_exit_hook": launcher_exit,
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
            # 注入模块命名空间，使 constexpr 常量(如 repr 生成的 "triton.language.float32")
            # 在 exec 生成 launcher 时能解析，避免 NameError。
            "math": math,
            "torch": torch,
            "triton": triton,
        }

        if not hasattr(binary, "launch_metadata"):
            # launch args before CompiledKernel.launch_metadata is added.
            # TODO(jansel): delete this branch in mid-2025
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
                *call_args,
            ]
        else:
            if launcher_enter:
                launch_metadata = f"bin.launch_metadata((grid_0, grid_1, grid_2), stream, {', '.join(call_args)})"
            else:
                launch_metadata = "None"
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
                *call_args,
            ]

        if "extra_launcher_args" in self.inductor_meta:
            def_args = [*def_args, *self.inductor_meta["extra_launcher_args"]]

        numels = [
            arg
            for arg in fn.arg_names
            if "_numel" in arg
        ]
        runtime_block_names = tuple(
            self.inductor_meta.get("runtime_block_arg_names", ())
        )
        grid = _create_launcher_grid(
            self.inductor_meta,
            cfg,
            numels,
            runtime_block_names,
        )
        # grid.prefix is usually empty, grid.x_grid is something like `-(xnumel//-1024)`
        lines = [
            f"def launcher({', '.join(def_args)}, stream):",
            *[f"    {line}" for line in grid.prefix],
            f"    grid_0 = {grid.x_grid}",
            f"    grid_1 = {grid.y_grid}",
            f"    grid_2 = {grid.z_grid}",
            f"    runner({', '.join(runner_args)})",
        ]
        exec("\n".join(lines), scope)

        launcher = scope["launcher"]
        launcher.config = cfg
        launcher.runnable = True
        launcher.n_regs = getattr(binary, "n_regs", None)
        launcher.n_spills = getattr(binary, "n_spills", None)
        binary_hash = getattr(binary, "hash", None)
        launcher.cache_hash = (
            triton_hash_to_path_key(binary_hash) if binary_hash is not None else None
        )
        launcher.shared = binary_shared
        launcher.store_cubin = self.inductor_meta.get("store_cubin", False)
        # store this global variable to avoid the high overhead of reading it when calling run
        if launcher.store_cubin:
            launcher.fn = fn
            launcher.bin = binary
            if triton_version_uses_attrs_dict():
                # arg filtering wasn't done above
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


class _NPUSkipPrecompilePlugin(CachingAutotunerPlugin):
    def pre_compile(self, autotuner):
        if getattr(autotuner, "skip_precompile", False):
            return None
        return DEFER

class NPUCachingAutotuner(CachingAutotuner):
    def __init__(
            self,
            fn,
            triton_meta,  # passed directly to triton
            configs,
            save_cache_hook,
            mutated_arg_names: List[str],  # see [Note: clone mutated buffers]
            optimize_mem,
            heuristic_type,
            size_hints=None,
            inductor_meta=None,  # metadata not relevant to triton
            custom_kernel=False,  # whether the kernel is inductor-generated or custom
            filename: Optional[str] = None,
            reset_to_zero_arg_names: Optional[List[str]] = None,
            autotune_cache_info: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(fn, triton_meta, configs, save_cache_hook, mutated_arg_names, optimize_mem, heuristic_type,
                         size_hints, inductor_meta, custom_kernel, filename, reset_to_zero_arg_names,
                         autotune_cache_info)
        self._plugins.insert(0, _NPUSkipPrecompilePlugin())

        self.exceptions = []
        self.fn_name = None
        self.runtime_block_arg_names = tuple(
            (inductor_meta or {}).get("runtime_block_arg_names", ())
        )
        # candidate_plan keeps the full runtime candidate space, while
        # variant_launcher_map points to the deduplicated compiled variants.
        self.candidate_plan = None
        self.variant_launcher_map = {}
        self.compiled_candidate_entries = ()
        self.best_candidate_config = None
        self.best_runtime_blocks = ()
        self.best_launcher = None

    def copy_args_to_cpu_if_needed(self, *args, **kwargs):
        if not self.optimize_mem:
            return {}

        copies = {}
        try:
            if torch.accelerator.current_accelerator() is None:
                return {}
            budget = (
                torch.accelerator.max_memory_allocated()
                - torch.accelerator.memory_allocated()
            )
        except RuntimeError:
            return {}

        def maybe_copy(name, arg):
            if name in self.mutated_arg_names and arg.device.type in (
                "cuda",
                "xpu",
                "npu",
            ):
                nonlocal budget
                assert isinstance(arg, torch.Tensor)
                required_storage_length = compute_required_storage_length(
                    arg.size(), arg.stride(), 0,
                )
                size = required_storage_length * arg.element_size()
                if size > budget:
                    try:
                        cpu_arg = torch.empty_strided(
                            (required_storage_length,),
                            (1,),
                            dtype=arg.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                        cpu_arg.copy_(
                            arg.as_strided(
                                (required_storage_length,), (1,)
                            ),
                            non_blocking=True,
                        )
                    except RuntimeError:
                        cpu_arg = arg.to("cpu")
                    copies[name] = (arg, cpu_arg)
                else:
                    budget -= size

        for name, arg in zip(self.fn.arg_names, args):
            maybe_copy(name, arg)
        for name, arg in kwargs.items():
            maybe_copy(name, arg)

        return copies

    def _set_best_candidate(
        self,
        candidate,
        launcher,
        runtime_blocks=None,
    ):
        if runtime_blocks is None:
            runtime_blocks = tuple(
                value for _, value in candidate.get("runtime_blocks", ())
            )
        else:
            runtime_blocks = tuple(runtime_blocks)

        if "full_config" in candidate:
            self.best_candidate_config = config_from_dict(candidate["full_config"])
        self.best_runtime_blocks = runtime_blocks
        self.best_launcher = launcher

    def _build_runtime_launch_args(self, args, runtime_blocks: tuple[int, ...]):
        return (*args, *runtime_blocks)

    def _diagnostic_runtime_blocks(self, candidate, args) -> tuple[int, ...]:
        return tuple(
            value for _, value in candidate.get("runtime_blocks", ())
        )

    def _first_compiled_candidate_entry(self):
        if not self.compiled_candidate_entries:
            raise RuntimeError(
                f"No compiled runtime block candidates are available for [{self.get_fn_name()}]."
            )
        return self.compiled_candidate_entries[0]

    def _precompile_variant_configs(self, configs=None):
        configs = self.configs if configs is None else configs
        plan = self.candidate_plan if configs is self.configs else None
        if plan is None:
            plan = build_candidate_plan(configs, self.runtime_block_arg_names)
        candidate_count = len(plan.get("candidate_entries", ()))
        variant_count = len(plan["variant_order"])
        if candidate_count > variant_count:
            log.info(
                "runtime block compile dedup: kernel=%s full_config_count=%s compile_config_count=%s",
                self.get_fn_name(),
                candidate_count,
                variant_count,
            )
        # Precompile only compile-distinct variants; candidate-level BLOCK choices
        # are still selected later during autotune.
        variant_configs = []
        for variant_id in plan["variant_order"]:
            variant_cfg = config_from_dict(plan["variants"][variant_id]["config"])
            variant_cfg._runtime_variant_id = variant_id
            variant_configs.append(variant_cfg)
        return variant_configs

    def _refresh_variant_launchers(self):
        self.variant_launcher_map = {}
        self.compiled_candidate_entries = ()
        if self.candidate_plan is None:
            self.candidate_plan = build_candidate_plan(
                self.configs, self.runtime_block_arg_names
            )
        launchers_by_variant_id = {}
        launchers_by_config = {
            repr(config_to_dict(launcher.config)): launcher for launcher in self.launchers
        }
        for launcher in self.launchers:
            variant_id = getattr(launcher.config, "_runtime_variant_id", None)
            if variant_id is not None and variant_id not in launchers_by_variant_id:
                launchers_by_variant_id[variant_id] = launcher
        for variant_id in self.candidate_plan["variant_order"]:
            launcher = launchers_by_variant_id.get(variant_id)
            if launcher is None:
                variant_config = self.candidate_plan["variants"][variant_id]["config"]
                launcher = launchers_by_config.get(repr(variant_config))
            if launcher is not None:
                self.variant_launcher_map[variant_id] = launcher
                continue
            log.debug(
                "No compiled launcher found for variant %s of kernel %s",
                variant_id,
                self.get_fn_name(),
            )
        self.compiled_candidate_entries = tuple(
            {
                "candidate": candidate,
                "launcher": self.variant_launcher_map[candidate["variant_id"]],
            }
            for candidate in self.candidate_plan["candidate_entries"]
            if candidate["variant_id"] in self.variant_launcher_map
        )

    def _build_candidate_plan(self, configs):
        return build_candidate_plan(configs, self.runtime_block_arg_names)

    def _prepare_configs_for_precompile(self):
        pass

    def _save_precompile_runtime_inputs(self, args, kwargs):
        pass

    def _prepare_precompile(self):
        self._prepare_configs_for_precompile()
        self.candidate_plan = self._build_candidate_plan(self.configs)

    def _precompile_worker(self):
        if getattr(self, "skip_precompile", False):
            return
        if self.compile_results:
            return self._precompile_worker_serial()
        self._prepare_precompile()
        # template() has no size hints; foreach() also uses TEMPLATE but keeps
        # size hints and must retain parallel compilation of its vector configs.
        is_template = (
            self.heuristic_type == HeuristicType.TEMPLATE
            and self.size_hints is None
        )
        if npu_config.precompile_thread_num > 1 and not is_template:
            self._precompile_worker_parallel()
        else:
            self._precompile_worker_serial()

    def _make_ttir_module_from_cfg(self, cfg):
        """Compile one config to TTIR module only (no backend lowering/launch)."""
        compile_meta = copy.deepcopy(self.triton_meta)
        cfg_kwargs = cfg.kwargs
        constexpr_arg_names = {self.fn.arg_names[i] for i in self.fn.constexprs}
        for k, v in cfg_kwargs.items():
            if k not in constexpr_arg_names:
                continue
            compile_meta["constants"][k] = v

        for i in self.fn.constexprs:
            arg_name = self.fn.arg_names[i]
            if arg_name not in compile_meta["constants"] and (
                arg_name == "num_warps" or arg_name == "num_stages"
            ):
                compile_meta["constants"][arg_name] = getattr(cfg, arg_name)
        compile_meta["num_warps"] = cfg.num_warps
        compile_meta["num_stages"] = cfg.num_stages
        compile_meta["debug"] = (
            os.getenv("INDUCTOR_ASCEND_DEBUG", 'false').lower() in ('true', '1')
            and self.inductor_meta.get("assert_indirect_indexing", True)
            and not self.inductor_meta.get("is_hip", False)
        )

        compile_meta['compile_mode'] = (
            cfg_kwargs.get('compile_mode') or NPUKernelType.SIMT_TEMPLATE.compile_mode()
        )

        # device type will be "hip" rather than "cuda" here
        compile_meta["device_type"] = self.device_props.type
        compile_meta["cc"] = self.device_props.cc

        if not ASTSource:
            raise RuntimeError(
                "Installed triton version too old, please upgrade")

        src_attrs = compile_meta["configs"][0] if compile_meta.get(
            "configs", None) else None
        src = ASTSource(self.fn, compile_meta["signature"],
                        compile_meta["constants"], src_attrs)
        cc_warp_size = 32
        target = GPUTarget(
            compile_meta["device_type"],
            compile_meta["cc"],
            cc_warp_size,
        )
        options = {
            "num_warps": compile_meta["num_warps"],
            "num_stages": compile_meta["num_stages"],
            "debug": compile_meta["debug"],
            "multibuffer": cfg_kwargs.get('multibuffer', False),
            "compile_mode": compile_meta['compile_mode'],
            "enable_vf_fusion": cfg_kwargs.get('enable_vf_fusion', False),
        }
        options = self.parse_triton_ascend_options(
            self.triton_meta.get("npu_compile_options", {}),
            options,
        )
        options = self.parse_triton_ascend_options(cfg_kwargs, options)
        options["block_batching_factor"] = 1

        from triton.compiler.code_generator import ast_to_ttir
        from triton.compiler.compiler import make_backend
        from triton._C.libtriton import ir
        from triton._C.libtriton.ascend import ir as ascend_ir

        backend = make_backend(target)
        extra_options = src.parse_options()
        options = backend.parse_options(dict(options or dict(), **extra_options))
        context = ir.context()
        ir.load_dialects(context)
        ascend_ir.load_dialects(context)
        return ast_to_ttir(self.fn, src, context, options, {}, {})

    def _select_ttir_test_config(self):
        smallest_config = None
        min_sub_product = float("inf")
        for cfg in self.configs:
            kwargs = getattr(cfg, "kwargs", None) or {}
            current_sub_product = 1
            has_sub_tiling = False
            for tiling_name, tiling in kwargs.items():
                if not isinstance(tiling_name, str) or not tiling_name.endswith("SUB"):
                    continue
                try:
                    tiling_value = int(tiling)
                except (TypeError, ValueError):
                    continue
                current_sub_product *= tiling_value
                has_sub_tiling = True
            if has_sub_tiling and current_sub_product < min_sub_product:
                min_sub_product = current_sub_product
                smallest_config = cfg
        return smallest_config if smallest_config is not None else self.configs[0]

    def _triton_make_ttir(self):
        if not self.configs:
            raise NoTritonConfigsError("No triton configs are available")

        def make_ttir_from_cfg(cfg):
            """Ahead of time compile a given autotuner config."""
            try:
                ttir_module = self._make_ttir_module_from_cfg(cfg)
                log.debug(
                    "Triton precompile success: %s\n%s\nmodule: %s",
                    self.inductor_meta.get("kernel_name", "triton_"),
                    self.fn.src,
                    str(ttir_module),
                )
            except Exception as e:
                log.debug(
                    "Triton precompile failed: %s\n%s",
                    self.inductor_meta.get("kernel_name", "triton_"),
                    self.fn.src,
                )
                raise e

            return ttir_module

        compile_results = []
        exc = None
        exc_stack = ""
        test_config = self._select_ttir_test_config()
        try:
            compile_results.append(make_ttir_from_cfg(test_config))
        except Exception as e:
            import traceback
            exc_stack = traceback.format_exc()
            exc = e
        if len(compile_results) == 0:
            raise NoTritonConfigsError(
                f"Failed to compile config {test_config} for make ttir {self.fn.__name__}: {exc} \nStack trace:{exc_stack}"
            )
        self.compile_results = compile_results

    def _precompile_configs_once(self, configs):
        compile_results = [None] * len(configs)
        compile_exceptions = [None] * len(configs)
        compile_exception_stacks = [""] * len(configs)
        for index, candidate_config in enumerate(configs):
            try:
                compile_results[index] = self._precompile_config(candidate_config)
            except Exception as exc:
                import traceback
                compile_exception_stacks[index] = traceback.format_exc()
                compile_exceptions[index] = exc
        return compile_results, compile_exceptions, compile_exception_stacks

    def _precompile_configs_with(self, configs, compile_once):
        if not configs:
            raise NoTritonConfigsError("No triton configs are available")

        compile_start_time = time.perf_counter()
        attempted_configs = list(configs)
        compile_results, exceptions, exception_stacks = compile_once(configs)
        successful_results = [
            result for result in compile_results if result is not None
        ]
        if not successful_results:
            exc, exc_stack = next(
                (
                    (exc, stack)
                    for exc, stack in zip(exceptions, exception_stacks)
                    if exc is not None
                ),
                (None, ""),
            )
            error = NoTritonConfigsError(
                f"No valid triton configs for kernel {self.get_fn_name()}. "
                f"{type(exc).__name__}: {exc} \nStack trace:{exc_stack}"
            )
            # All compile tasks have finished. Only an entirely UB-overflow
            # batch supplies feedback to the outer, one-shot search stage.
            if type(self) is NPUCachingAutotuner and len(exceptions) == len(attempted_configs):
                failures = _ub_overflow_failures(attempted_configs, exceptions)
                if failures:
                    error.ub_overflow_failures = failures
            raise error
        log.debug(
            "kernel: %s config compile elapsed time: %ss",
            self.get_fn_name(),
            time.perf_counter() - compile_start_time,
        )
        return successful_results

    def _precompile_configs(self, configs):
        return self._precompile_configs_with(
            configs, self._precompile_configs_once
        )

    def _precompile_current_configs(self, compile_fn):
        compile_configs = self._precompile_variant_configs(self.configs)
        self.compile_results = compile_fn(compile_configs)

    def _precompile_worker_with(self, compile_fn):
        if self.compile_results:
            for result in self.compile_results:
                TritonBundler.put(
                    triton_hash_to_path_key(result.kernel.hash),
                    self.triton_meta.get("device", 0),
                )
            return
        if self.launchers:
            raise AssertionError("Before _precompile_worker, launchers must bt empty")

        # The ordinary tuner retries the whole batch. Subclasses own their search scope.
        if type(self) is not NPUCachingAutotuner:
            self._precompile_current_configs(compile_fn)
            return

        try:
            self._precompile_current_configs(compile_fn)
        except NoTritonConfigsError as error:
            failures = getattr(error, "ub_overflow_failures", ())
            if not failures:
                raise
            try:
                if self._retry_with_smaller_configs(compile_fn, failures):
                    return
            except NoTritonConfigsError:
                pass
            # A failed or unavailable retry must preserve the original batch error.
            raise

    def _retry_with_smaller_configs(self, compile_fn, failures):
        if (
            getattr(self, "_ub_retry_attempted", False)
            or self.custom_kernel
            or self.inductor_meta.get("group_enabled", False)
        ):
            return False
        original_configs = unique_configs(self.configs)
        constexpr_names = {self.fn.arg_names[index] for index in self.fn.constexprs}
        extra_configs = ub_overflow_retry_configs(
            original_configs, failures, self.inductor_meta, constexpr_names,
            self.runtime_block_arg_names,
            persistent_reduction=self.heuristic_type in (
                HeuristicType.PERSISTENT_REDUCTION, HeuristicType.TEMPLATE,
            ),
        )
        if not extra_configs:
            return False
        self._ub_retry_attempted = True
        expanded_configs = [*original_configs, *extra_configs]
        expanded_plan = self._build_candidate_plan(expanded_configs)
        extra_variant_ids = {
            entry["variant_id"] for entry in expanded_plan["candidate_entries"][len(original_configs):]
        }
        extra_variants = [cfg for cfg in self._precompile_variant_configs(expanded_configs)
                          if cfg._runtime_variant_id in extra_variant_ids]
        log.warning(
            "All original configs failed with UB overflow for %s; "
            "retry adds %d smaller configs once: %s",
            self.get_fn_name(), len(extra_variants), [cfg.kwargs for cfg in extra_variants],
        )
        # Compile the appended configs once, without recursive expansion.
        compile_results = compile_fn(extra_variants)
        # Publish the expanded candidate space only after the new batch succeeds.
        self.configs = expanded_configs
        self.candidate_plan = expanded_plan
        self.compile_results = compile_results
        return True

    def _precompile_worker_serial(self):
        self._precompile_worker_with(self._precompile_configs)

    def parse_triton_ascend_options(self, tiling_kwargs, options):
        from triton.backends.ascend.compiler import NPUOptions
        for k in NPUOptions.__dataclass_fields__.keys():
            if k not in tiling_kwargs:
                continue
            options[k] = tiling_kwargs[k]

        return options

    def _precompile_config(self, cfg: Config) -> TritonCompileResultNpu:
        """Ahead of time compile a given autotuner config."""
        compile_meta = copy.deepcopy(self.triton_meta)
        cfg_kwargs = cfg.kwargs
        constexpr_arg_names = {self.fn.arg_names[i] for i in self.fn.constexprs}
        for k, v in cfg_kwargs.items():
            if k not in constexpr_arg_names:
                continue
            compile_meta["constants"][k] = v

        for i in self.fn.constexprs:
            arg_name = self.fn.arg_names[i]
            if arg_name not in compile_meta["constants"] and (
                arg_name == "num_warps" or arg_name == "num_stages"
            ):
                compile_meta["constants"][arg_name] = getattr(cfg, arg_name)
        compile_meta["num_warps"] = cfg.num_warps
        compile_meta["num_stages"] = cfg.num_stages
        compile_meta["debug"] = (
            os.getenv("INDUCTOR_ASCEND_DEBUG", 'false').lower() in ('true', '1')
            and self.inductor_meta.get("assert_indirect_indexing", True)
            and not self.inductor_meta.get("is_hip", False)
        )

        compile_meta['compile_mode'] = (
            cfg_kwargs.get('compile_mode') or NPUKernelType.SIMT_TEMPLATE.compile_mode()
        )

        # device type will be "hip" rather than "cuda" here
        compile_meta["device_type"] = self.device_props.type
        compile_meta["cc"] = self.device_props.cc

        if not ASTSource:
            raise RuntimeError("Installed triton version too old, please upgrade")

        if compile_meta.get("configs", None):
            compile_args = (
                ASTSource(
                    self.fn,
                    compile_meta["signature"],
                    compile_meta["constants"],
                    compile_meta["configs"][0],
                ),
            )
        else:
            compile_args = (
                ASTSource(
                    self.fn,
                    compile_meta["signature"],
                    compile_meta["constants"],
                ),
            )

        cc_warp_size = 32
        target = GPUTarget(
            compile_meta["device_type"],
            compile_meta["cc"],
            cc_warp_size,
        )

        options = {
            "num_warps": compile_meta["num_warps"],
            "num_stages": compile_meta["num_stages"],
            "debug": compile_meta["debug"],
            "compile_mode": compile_meta['compile_mode'],
        }

        options = self.parse_triton_ascend_options(
            self.triton_meta.get("npu_compile_options", {}),
            options,
        )
        options = self.parse_triton_ascend_options(cfg_kwargs, options)
        if (
            bool(self.inductor_meta.get("enable_auto_blockify", False))
            or self.inductor_meta.get("requires_no_linear_block_remap") is True
        ):
            # Older Triton-Ascend versions expose this option. Newer versions
            # manage block mapping internally, so the option is filtered out.
            options = self.parse_triton_ascend_options(
                {"enable_auto_blockify": True}, options
            )
        # Disable block batching after applying template and autotune options.
        options["block_batching_factor"] = 1

        compile_kwargs = {
            "target": target,
            "options": options,
        }
        start_time = 0
        if log.isEnabledFor(logging.DEBUG):
            start_time = time.perf_counter()
        try:
            binary = None
            binary = triton.compile(*compile_args, **compile_kwargs)
            required_ub_bits = binary.metadata.required_ub_bits
            cfg.real_ub_size = required_ub_bits

        except AttributeError as e:
            # 该错误表示编译无法通过（一些情况下也会被这个Exception捕获）
            log.debug("config: %s compile failed, cost time: %ss", cfg_kwargs, time.perf_counter() - start_time)
            if binary is None:
                raise Exception("Triton compilation failed") from e

            # mistake is metadata no required_ub_bits, but binary work.
            return TritonCompileResultNpu(binary, cfg, compile_meta, self.inductor_meta)

        except Exception:
            log.debug(
                "Triton compilation failed: %s\n%s\nmetadata: %s",
                self.inductor_meta.get("kernel_name", "triton_"),
                self.fn.src,
                compile_meta,
            )
            log.debug("config: %s compile failed, cost time: %ss", cfg_kwargs, time.perf_counter() - start_time)
            import traceback
            ts = traceback.format_exc()
            match = re.search(r"ub overflow.*?requires (\d+) bits", ts)
            if match:
                required_ub_bits = int(match.group(1))
                cfg.real_ub_size = required_ub_bits
            raise
        log.debug("config: %s compile success, cost time: %ss", cfg_kwargs, time.perf_counter() - start_time)
        return TritonCompileResultNpu(binary, cfg, compile_meta, self.inductor_meta)

    def _make_launchers(self):
        if len(self.launchers) == len(self.compile_results):
            return

        from torch._dynamo.device_interface import DeviceGuard

        device_interface = self.get_device_interface()

        # load binary to the correct device
        with DeviceGuard(device_interface, self.triton_meta["device"]):
            # need to initialize context
            device_interface.synchronize(device_interface.current_device())
            launchers = []
            exc = None
            exc_stack = ""
            for result in self.compile_results:
                try:
                    launchers.append(result.make_launcher())
                except Exception as e:
                    import traceback
                    exc_stack = traceback.format_exc()
                    exc = e

        if len(launchers) == 0:
            raise RuntimeError(f"No valid triton configs. {type(exc).__name__}: {exc}\n"
                               f"Stack trace: {exc_stack}")
        self.launchers = launchers
        self._refresh_variant_launchers()

    def save_gpu_kernel(self, stream, launcher):
        self.save_npu_kernel(stream, launcher)

    def save_npu_kernel(self, input_stream, input_launcher):
        key = self.inductor_meta.get("kernel_name", None)  # unique kernel name

        if key is None:
            raise RuntimeError("assert key is not None, kernel_name can not be None")
        params = {
            "mangled_name": (
                input_launcher.bin.metadata.name
                if hasattr(input_launcher.bin.metadata, "name")
                else input_launcher.bin.metadata["name"]
            ),
            "num_warps": (
                input_launcher.bin.num_warps
                if hasattr(input_launcher.bin, "num_warps")
                else input_launcher.bin.metadata.num_warps
            ),
            "shared_mem": (
                input_launcher.bin.shared
                if hasattr(input_launcher.bin, "shared")
                else input_launcher.bin.metadata.shared
            ),
            "stream": input_stream,
            # User defined triton kernels will have arbitrary kwarg names
            "meta": input_launcher.config.kwargs,
            "config": config_to_dict(input_launcher.config),
            "inductor_meta": self.inductor_meta,
            "triton_meta": self.triton_meta,
            "def_args": input_launcher.def_args,
            "call_args": input_launcher.call_args,
            "runtime_blocks": (
                dict(zip(self.runtime_block_arg_names, self.best_runtime_blocks))
                if self.best_runtime_blocks
                else (
                    dict(
                        self.compiled_candidate_entries[0]["candidate"]["runtime_blocks"]
                    )
                    if self.compiled_candidate_entries
                    else {}
                )
            ),
            "mix_mode": _metadata_value(input_launcher.bin.metadata, "mix_mode", ""),
            "parallel_mode": _metadata_value(
                input_launcher.bin.metadata, "parallel_mode", ""
            ),
            "is_pure_simt": bool(
                _metadata_value(
                    input_launcher.bin.metadata,
                    "is_pure_simt",
                    _metadata_value(input_launcher.bin.metadata, "force_simt_only", False),
                )
            ),
            "has_auto_blockify_blacklist_op": _metadata_value(
                input_launcher.bin.metadata, "has_auto_blockify_blacklist_op", False
            ),
            "auto_blockify_enabled": _metadata_value(
                input_launcher.bin.metadata, "auto_blockify_enabled", None
            ),
            "lock_num": _get_sync_block_lock_num(input_launcher.bin.metadata),
            "sync_block_lock_layout": _get_sync_block_lock_layout(
                input_launcher.bin.metadata
            ),
            "auto_tile_and_bind_subblock": bool(
                _metadata_value(
                    input_launcher.bin.metadata,
                    "auto_tile_and_bind_subblock",
                    False,
                )
            ),
            "lock_init_val": int(
                _metadata_value(input_launcher.bin.metadata, "lock_init_val", 0) or 0
            ),
            "workspace_size": int(
                _metadata_value(input_launcher.bin.metadata, "workspace_size", 0) or 0
            ),
        }
        enable_simt = ("simt" in params.get("parallel_mode", "")) or params.get(
            "is_pure_simt", False
        )
        if npu_config.is_ascend950 and enable_simt:
            params["shared_mem_dynamic_size"] = _metadata_value(
                input_launcher.bin.metadata, "shared_mem_dynamic_size", 0
            )

        from torch._inductor.codecache import CudaKernelParamCache

        bin_type = "npubin"
        binary = input_launcher.bin.asm[bin_type]  # npubin type = npubin
        # AOTI 打包（package_cpp_only）路径下，CudaKernelParamCache.set 会要求
        # 同时提供 kernel IR（asm/asm_type）。Ascend backend 的 ttadapter
        # stage 就是该 IR，这里一并落盘。
        asm_type = "ttadapter"
        asm = input_launcher.bin.asm.get(asm_type)
        CudaKernelParamCache.set(
            key, params, binary,
            bin_type="cubin", asm=asm, asm_type=asm_type,
        )  # CudaKernelParam

        self.cuda_kernel_saved = True

    def _precompile_configs_parallel_once(self, configs):
        compile_results = [None] * len(configs)
        compile_exceptions = [None] * len(configs)
        compile_exception_stacks = [""] * len(configs)

        def worker(index, config):
            try:
                return self._precompile_config(config)
            except Exception as exc:
                import traceback
                compile_exception_stacks[index] = traceback.format_exc()
                compile_exceptions[index] = exc
                return None

        tasks = [
            compile_thread_pool.submit(worker, index, config)
            for index, config in enumerate(configs)
        ]

        # Warm-cache compilation also runs in forked workers, where NPU runtime
        # initialization is forbidden. Device setup belongs in _make_launchers,
        # after compilation, when the binaries are actually loaded.
        for index, future in enumerate(tasks):
            compile_results[index] = future.result()

        return compile_results, compile_exceptions, compile_exception_stacks

    def _precompile_configs_parallel(self, configs):
        return self._precompile_configs_with(
            configs, self._precompile_configs_parallel_once
        )

    def _precompile_worker_parallel(self):
        self._precompile_worker_with(self._precompile_configs_parallel)

    # bench method is called by torch, grid can not be modified
    def bench(self, launcher, *args, with_profiler=None, runtime_blocks=None, **kwargs):
        """Measure the performance of a given launcher"""

        if not self.custom_kernel and launcher.n_spills > self.inductor_meta.get(
                "spill_threshold", 16
        ):
            return float("inf")

        if runtime_blocks is None:
            if launcher is self.best_launcher:
                runtime_blocks = self.best_runtime_blocks
            else:
                runtime_blocks = ()
                for entry in self.compiled_candidate_entries:
                    if entry["launcher"] is launcher:
                        runtime_blocks = self._diagnostic_runtime_blocks(
                            entry["candidate"], args
                        )
                        break
        launch_args = self._build_runtime_launch_args(args, tuple(runtime_blocks))
        return self._bench_with_launch_args(
            launcher,
            launch_args,
            args,
            with_profiler=with_profiler,
            **kwargs,
        )

    def _bench_with_launch_args(
        self, launcher, launch_args, reset_args, with_profiler=None, **kwargs
    ):
        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())

        def kernel_call():
            cloned_args, cloned_kwargs = self.clone_args(*launch_args, **kwargs)
            self.reset_to_zero_args(*reset_args, **kwargs)
            launcher(
                *cloned_args,
                **cloned_kwargs,
                stream=stream,
            )

        # Align with upstream CachingAutotuner.bench(): `with_profiler` is the
        # per-autotuner switch fed by
        # inductor_meta["profile_bandwidth_with_do_bench_using_profiling"].
        if with_profiler is None:
            with_profiler = self.inductor_meta.get(
                "profile_bandwidth_with_do_bench_using_profiling", False
            )
        if with_profiler and not npu_profiler_session_active():
            return do_bench_using_profiling_npu(kernel_call, rep=1)

        return benchmarker.benchmark_gpu(kernel_call, rep=1, device_type='npu', is_vetted_benchmarking=True)

    def _profile_batch_benchmark(self, kernel_funcs):
        def delete_file(base_path):
            if os.path.exists(base_path):
                shutil.rmtree(base_path)

        stream = torch.npu.current_stream()
        random_uuid = uuid.uuid4().hex
        md5_hash = hashlib.md5(random_uuid.encode()).hexdigest()

        kernel_count = len(kernel_funcs)
        autotune_path = os.path.join(os.getcwd(), "profile_result", f"triton_{md5_hash}")
        WAIT = 1
        WARMUP = 1
        ACTIVE = 10
        REPEAT = 1
        SKIP_FIRST = 1
        REDUNDANT_STEP = 3  # Add a few redundant steps to ensure profiler stability and sufficient triton kernel profiling data
        TOTAL_STEP = (WAIT + WARMUP + ACTIVE + SKIP_FIRST + REDUNDANT_STEP) * REPEAT
        with create_profiler(autotune_path, WAIT, WARMUP, ACTIVE, REPEAT, SKIP_FIRST) as prof:
            stream.synchronize()
            for _ in range(TOTAL_STEP):
                for fn in kernel_funcs:
                    fn()
                torch.npu.synchronize()
                prof.step()
            stream.synchronize()

        import pandas as pd
        for root, _, files in os.walk(autotune_path):
            for file in files:
                if file != 'kernel_details.csv':
                    continue
                target_file = os.path.join(root, file)
                df = pd.read_csv(target_file)
                triton_rows = df[df['Name'].str.startswith('triton', na=False)]
                if len(triton_rows) != kernel_count * ACTIVE:
                    raise RuntimeError(
                        f"Expected {kernel_count * ACTIVE} rows for triton kernels, "
                        f"but got {len(triton_rows)}. This may be due to profiling "
                        f"errors. Please check the profiling result at {target_file} "
                        "for more details."
                    )

                time_cost = [0] * kernel_count
                for kernel_index in range(kernel_count):
                    for active_index in range(ACTIVE):
                        row_index = kernel_index + kernel_count * active_index
                        time_cost[kernel_index] += triton_rows.iloc[row_index]['Duration(us)']
                delete_file(autotune_path)
                return [cost / ACTIVE for cost in time_cost]

        delete_file(autotune_path)
        return []

    def _benchmark_kernel_funcs_batch(self, kernel_funcs, benchmark_label):
        if not kernel_funcs or not npu_config.aggresive_autotune:
            return None

        if npu_profiler_session_active():
            warning_once(
                log,
                "autotune ran while the caller was profiling, so the batch benchmark "
                "was skipped in favour of the timer; warm the model up before "
                "starting the profiler to keep autotune out of the profiled region",
            )
            return None

        try:
            batch_timings = tuple(
                mspti_batch_benchmark(kernel_funcs, filter_list=["triton"])
            )
            if len(batch_timings) != len(kernel_funcs):
                raise RuntimeError(
                    f"{benchmark_label} mspti batch timing count does not match kernel funcs"
                )
            return batch_timings
        except Exception as mspti_exc:
            log.warning(  # noqa: G200
                "%s mspti batch benchmark failed, switched to profiler batch: %s",
                benchmark_label,
                mspti_exc,
            )

        try:
            batch_timings = tuple(self._profile_batch_benchmark(kernel_funcs))
            if len(batch_timings) != len(kernel_funcs):
                raise RuntimeError(
                    f"{benchmark_label} profiler batch timing count does not match kernel funcs"
                )
            return batch_timings
        except Exception as profile_exc:
            log.warning(  # noqa: G200
                "%s profiler batch benchmark failed, switched to single bench: %s",
                benchmark_label,
                profile_exc,
            )
            return None

    def _benchmark_candidate_entries(self, *args, **kwargs):
        plan = self.candidate_plan
        if not self.variant_launcher_map:
            self._refresh_variant_launchers()
        timings = self._benchmark_candidate_plan(plan, self.compiled_candidate_entries, args, kwargs)
        candidate_map = {
            candidate["candidate_id"]: candidate
            for candidate in plan["candidate_entries"]
        }
        for candidate_id, timing in timings.items():
            candidate = candidate_map.get(candidate_id)
            if candidate is None:
                continue
            self.coordesc_tuner.cache_benchmark_result(
                config_from_dict(candidate["full_config"]), timing
            )

        if not timings or all(value == float("inf") for value in timings.values()):
            raise RuntimeError(
                f"All runtime block candidates for [{self.fn.__name__}] are not runnable."
            )
        if log.isEnabledFor(logging.DEBUG):
            sorted_timings = sorted(timings.items(), key=lambda item: item[1])
            for candidate_id, timing in sorted_timings:
                candidate = candidate_map[candidate_id]
                log.debug(
                    "[%s] [%s] runtime_blocks=%s benchmark time: [%f] us",
                    self.fn.__name__,
                    candidate["full_config"],
                    candidate["runtime_blocks"],
                    timing,
                )
        return timings

    def _benchmark_candidate_plan(self, plan, compiled_entries, args, kwargs, benchmark_label="candidate",
                                  timing_cache=None):
        log.info(
            "%s candidate entry count = %s",
            self.get_fn_name(),
            len(plan['candidate_entries'])
        )
        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())
        timings = {
            candidate["candidate_id"]: float("inf")
            for candidate in plan["candidate_entries"]
        }
        prerun_cache, bench_cache = timing_cache if timing_cache is not None else ({}, {})
        cache_keys = {}
        runnable_candidates = []
        prerun_timings = []
        compiled_candidate_ids = {
            entry["candidate"]["candidate_id"]
            for entry in compiled_entries
        }
        for candidate in plan["candidate_entries"]:
            candidate_id = candidate["candidate_id"]
            if candidate_id in compiled_candidate_ids:
                continue
            log.debug(
                "No compiled launcher found for candidate %s (variant %s) of kernel %s",
                candidate_id,
                candidate["variant_id"],
                self.get_fn_name(),
            )

        # Benchmarking stays at candidate granularity even when several candidates
        # share the same compiled launcher through variant deduplication.
        for entry in compiled_entries:
            candidate = entry["candidate"]
            launcher = entry["launcher"]
            runtime_blocks = tuple(value for _, value in candidate["runtime_blocks"])
            candidate_id = candidate["candidate_id"]
            launch_args = self._build_runtime_launch_args(args, runtime_blocks)

            if not self.custom_kernel and launcher.n_spills > config.triton.spill_threshold:
                continue

            # Freeze loop variables so the batch benchmark keeps per-candidate args.
            def prerun(launcher=launcher, launch_args=launch_args):
                if launcher.config.pre_hook is not None:
                    launcher.config.pre_hook(
                        {
                            **dict(zip(self.arg_names, launch_args)),
                            **launcher.config.kwargs,
                        }
                    )
                cloned_args, cloned_kwargs = self.clone_args(*launch_args, **kwargs)
                self.reset_to_zero_args(*args, **kwargs)
                launcher(
                    *cloned_args,
                    **cloned_kwargs,
                    stream=stream,
                )

            try:
                cache_key = candidate_id if timing_cache is None else repr(candidate["full_config"])
                cache_keys[candidate_id] = cache_key
                if cache_key not in prerun_cache:
                    prerun_cache[cache_key] = _measure_prerun_ms(prerun)
                prerun_ms = prerun_cache[cache_key]
                prerun_timings.append((candidate_id, prerun_ms))
                runnable_candidates.append(
                    {
                        "candidate_id": candidate_id,
                        "launcher": launcher,
                        "runtime_blocks": runtime_blocks,
                        "prerun": prerun,
                    }
                )
                log.debug(
                    "PreRun [%s], candidate: %s\n"
                    " variant [%s] runtime_blocks [%s] "
                    "success, elapsed: %.3f ms",
                    self.fn.__name__,
                    candidate_id,
                    launcher.config,
                    runtime_blocks,
                    prerun_ms,
                )
            except Exception as e:
                prerun_log_str = (
                    f"PreRun [{self.fn.__name__}], candidate: {candidate_id}\n"
                    f" variant [{launcher.config}] runtime_blocks [{runtime_blocks}] \n err: {e}"
                )
                if autotune_continue_on_failure:
                    log.warning(prerun_log_str)
                else:
                    raise RuntimeError(prerun_log_str) from e

        selected_candidate_ids = _select_prerun_top_candidates(prerun_timings)
        selected_runnable_candidates = [
            entry
            for entry in runnable_candidates
            if entry["candidate_id"] in selected_candidate_ids
        ]

        selected_total_ms = sum(
            prerun_ms
            for candidate_id, prerun_ms in prerun_timings
            if candidate_id in selected_candidate_ids
        )
        prerun_total_ms = sum(prerun_ms for _, prerun_ms in prerun_timings)
        log.info(
            "%s select %s candidates to %s, total candidate prerun time = %.3f ms, "
            "need rerun benchmark time = %.3f ms, saved benchmark time = %.3f ms",
            self.get_fn_name(),
            len(plan["candidate_entries"]),
            len(selected_runnable_candidates),
            prerun_total_ms,
            selected_total_ms,
            prerun_total_ms - selected_total_ms,
        )

        pending = []
        for entry in selected_runnable_candidates:
            cid = entry["candidate_id"]
            if cache_keys[cid] in bench_cache:
                timings[cid] = bench_cache[cache_keys[cid]]
            else:
                pending.append(entry)
        if pending:
            batch_timings = self._benchmark_kernel_funcs_batch(
                [entry["prerun"] for entry in pending], benchmark_label
            )
            if batch_timings is None:
                batch_timings = [
                    self.bench(entry["launcher"], *args, runtime_blocks=entry["runtime_blocks"], **kwargs)
                    for entry in pending
                ]
            for entry, timing in zip(pending, batch_timings):
                cid = entry["candidate_id"]
                timings[cid] = bench_cache[cache_keys[cid]] = timing

        return timings

    def _should_skip_autotune_for_determinism(self):
        """
        When deterministic algorithms are enabled, skip benchmarking for
        reduction kernels and use the largest successfully compiled tile.
        All configs are still compiled so that compilation failures on NPU
        do not crash the program.
        Pointwise kernels are unaffected because their tiling does not change
        floating-point numerics.
        """
        return (
            (
                self.inductor_meta.get("deterministic")
                or self.inductor_meta.get("are_deterministic_algorithms_enabled")
            )
            and self.heuristic_type in (
                HeuristicType.REDUCTION,
                HeuristicType.PERSISTENT_REDUCTION,
            )
        )

    @staticmethod
    def _candidate_tile_size(entry):
        candidate = entry["candidate"]
        full_config = candidate.get("full_config")
        if full_config is None:
            kwargs = getattr(entry["launcher"].config, "kwargs", {})
        else:
            kwargs = full_config.get("kwargs", full_config)
        # BLOCK can describe a runtime loop range. BLOCK_SUB is the actual
        # compiled tile on that axis; never count both for the same axis.
        blocks = {
            name: value for name, value in kwargs.items()
            if name.endswith("BLOCK")
        }
        blocks.update({
            name.removesuffix("_SUB"): value
            for name, value in kwargs.items() if name.endswith("BLOCK_SUB")
        })
        return math.prod(blocks.values())

    @staticmethod
    def _deterministic_candidate_key(entry):
        full_config = entry["candidate"].get("full_config")
        if full_config is None:
            kwargs = getattr(entry["launcher"].config, "kwargs", {})
        else:
            kwargs = full_config.get("kwargs", full_config)
        return (
            NPUCachingAutotuner._candidate_tile_size(entry),
            bool(kwargs.get("multibuffer", False)),
        )

    def _pick_largest_compiled_candidate(self, reason):
        """Prefer the largest tile, then multibuffer, then stable plan order."""
        self._first_compiled_candidate_entry()  # Preserve the no-candidate error.
        entry = builtins.max(
            self.compiled_candidate_entries, key=self._deterministic_candidate_key
        )
        candidate = entry["candidate"]
        launcher = entry["launcher"]
        self._set_best_candidate(candidate, launcher)
        self.launchers = [launcher]
        log.info(
            "[%s] picked=largest_tile(%s) config=%s",
            self.get_fn_name(),
            reason,
            candidate.get("full_config", launcher.config),
        )
        if self.save_cache_hook:
            best_config = (
                self.best_candidate_config
                if self.best_candidate_config is not None
                else launcher.config
            )
            self.save_cache_hook(
                best_config,
                0,
                found_by_coordesc=self.inductor_meta.get(
                    "coordinate_descent_tuning", False
                ),
                triton_cache_hash=getattr(launcher, "cache_hash", None),
            )

    def autotune_to_one_config(self, *args, **kwargs):
        """Do the actual autotuning"""
        start_time = time.time_ns()
        if self.candidate_plan is None:
            self.candidate_plan = build_candidate_plan(
                self.configs, self.runtime_block_arg_names
            )
        timings = self._benchmark_candidate_entries(*args, **kwargs)
        benchmark_time_taken_ns = time.time_ns() - start_time
        candidate_map = {
            candidate["candidate_id"]: candidate
            for candidate in self.candidate_plan["candidate_entries"]
        }
        best_candidate_id, _ = builtins.min(
            timings.items(), key=lambda item: item[1]
        )
        best_candidate = candidate_map[best_candidate_id]
        if not self.variant_launcher_map:
            self._refresh_variant_launchers()
        best_launcher = self.variant_launcher_map[best_candidate["variant_id"]]
        self._set_best_candidate(best_candidate, best_launcher)
        self.launchers = [best_launcher]
        self.autotune_time_taken_ns = (
            self.precompile_time_taken_ns + benchmark_time_taken_ns
        )
        if self.save_cache_hook:
            best_config = (
                self.best_candidate_config
                if self.best_candidate_config is not None
                else self.launchers[0].config
            )
            self.save_cache_hook(
                best_config,
                self.autotune_time_taken_ns,
                found_by_coordesc=self.inductor_meta.get(
                    "coordinate_descent_tuning", False
                ),
                triton_cache_hash=getattr(self.launchers[0], "cache_hash", None)
            )

    @lru_cache(None)
    def get_fx_graph_dump_path(self):
        traced_graph_hash = self.inductor_meta.get("traced_graph_hash")
        if not traced_graph_hash:
            return None
        dump_dir = self.inductor_meta.get("traced_graph_dir", "")
        dump_path = os.path.join(dump_dir, traced_graph_hash)
        if dump_dir == "" or not os.path.exists(dump_path):
            return None
        return dump_path

    def data_dump(self, *args, dump_path=None):
        dump_path = self.get_fx_graph_dump_path() if dump_path is None else dump_path
        if dump_path is None:
            # Compile-time already named the skipped node/op; keep one runtime
            # warning per kernel instead of repeating it on every invocation.
            if not getattr(self, "_acc_dump_path_warned", False):
                log.warning(
                    "data dump for kernel %s skipped: no valid dump_path "
                    "(compile-time dump was not generated)",
                    self.get_fn_name())
                self._acc_dump_path_warned = True
            return False
        if not hasattr(self, '_dump_counter'):
            self._dump_counter = 0

        data_dump_path = os.path.join(dump_path, 'data.pth')
        input_info = {
            i: list(arg.shape) if isinstance(arg, torch.Tensor) else type(arg).__name__
            for i, arg in enumerate(args)
        }

        if self._dump_counter == 0:
            log.info("[ACC_DEBUG] %s invocation=#1 saving args=%s to data.pth",
                     self.get_fn_name(), input_info)
            torch.save(args, data_dump_path)
            self._dump_counter += 1
        else:
            log.debug("[ACC_DEBUG] %s invocation=#%s skip save (data.pth preserved from invocation #1, args=%s)",
                      self.get_fn_name(), self._dump_counter + 1, input_info)
        return True

    def get_fn_name(self):
        if self.fn_name is not None:
            return self.fn_name
        try:
            self.fn_name = self.fn.fn.__name__
        except AttributeError:
            self.fn_name = "unknown"
            if hasattr(self, 'kernel_name'):
                self.fn_name = self.kernel_name
        return self.fn_name

    @functools.lru_cache(None)
    def is_run_debug(self):
        return npu_config.dump_fx_graph or npu_config.check_accuracy

    def maybe_run_debug(self, *args, grid_, stream, launcher, **kwargs):
        kernel_name = self.get_fn_name()
        log.info("Try to run debug mode for kernel %s.", kernel_name)
        if npu_config.dump_fx_graph:
            if torch_npu.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "INDUCTOR_ASCEND_CHECK_ACCURACY / INDUCTOR_ASCEND_DUMP_FX_GRAPH "
                    "is not compatible with aclgraph.\n"
                    "Please disable aclgraph before enabling INDUCTOR_ASCEND_CHECK_ACCURACY "
                    "/ INDUCTOR_ASCEND_DUMP_FX_GRAPH, or unset these environment variables."
                )
            # Strip runtime_block args from the end before saving for replay.
            # data_dump receives *launch_args (= kernel_args + runtime_blocks),
            # but the replayed script will call run() which re-appends runtime_blocks
            # via _build_runtime_launch_args.  Saving only kernel_args avoids a
            # double-append that overflows positional parameters into "stream".
            num_rb = len(self.runtime_block_arg_names or ())
            args_for_dump = args[:-num_rb] if num_rb else args
            _ = self.data_dump(*args_for_dump)

        if npu_config.check_accuracy:
            if check_accuracy_triton(
                *args,
                launcher=launcher,
                grid=grid_,
                stream=stream,
                inductor_meta=self.inductor_meta,
                **kwargs
            ):
                return "check_accuracy"

        log.info("No debug mode is activated for kernel %s.", kernel_name)
        return None

    def run(
        self, *args, stream, benchmark_run=False, **kwargs
    ):  # type:ignore[override]
        # TMA workspace allocator must exist in the launching context at
        # launch time; cache hits and new threads never re-run lowering.
        _install_npu_tma_runtime_allocator()

        if self.triton_interpret:
            cfg = self.best_candidate_config or self.configs[0]
            runtime_blocks = self.best_runtime_blocks
            args, grid = self._interpret_args_grid(args, cfg, runtime_blocks)
            launch_args = self._build_runtime_launch_args(args, runtime_blocks)
            copied_kwargs = copy.copy(cfg.kwargs)
            copied_kwargs.pop('split_axis', None)
            copied_kwargs.pop('split_blocks', None)
            for name in self.runtime_block_arg_names:
                copied_kwargs.pop(name, None)

            return self.fn[grid](
                *launch_args,
                **kwargs,
                **copied_kwargs,
            )

        if len(self.launchers) == 1 and hasattr(self.launchers[0], "fallback"):
            return self.launchers[0](
                *args,
                **kwargs,
            )

        self.autotuner(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        launcher = self.best_launcher if self.best_launcher is not None else self.launchers[0]
        runtime_blocks = self.best_runtime_blocks

        if launcher.store_cubin and (not benchmark_run or not self.cuda_kernel_saved):
            self.save_gpu_kernel(stream, launcher)

        launch_args = self._build_runtime_launch_args(args, runtime_blocks)
        if self.dump_launch_params:
            dump_cfg = self.best_candidate_config or launcher.config
            _, grid = self._interpret_args_grid(args, dump_cfg, runtime_blocks)
            orig_cfg_kwargs = launcher.config.kwargs
            if hasattr(self.fn, "arg_names"):
                valid_kwargs = set(self.fn.arg_names) - set(
                    getattr(self, "runtime_block_arg_names", ())
                )
                launcher.config.kwargs = {
                    k: v for k, v in orig_cfg_kwargs.items() if k in valid_kwargs
                }
            try:
                _dump_launch_params(
                    launch_args, kwargs, launcher, self.fn.__name__, grid
                )
            finally:
                launcher.config.kwargs = orig_cfg_kwargs

        # Dispatch-point guards, evaluated at dispatch time:
        # 1) benchmark_run=True is autotune candidate timing, not a real forward
        #    — dumping would spam "no valid dump_path" warnings and compare
        #    against uninitialized buffers, so it is skipped;
        # 2) suspend_check_accuracy is set during the tool's own internal timing
        #    (fusion decisions / candidate benchmarking), which is issued through
        #    generated code and cannot carry the benchmark_run flag.
        # Not folded into is_run_debug(): it is lru_cache'd per instance, so a
        # suspend decision cached there would leak into later real forwards.
        if (
                not npu_config.suspend_check_accuracy
                and self.is_run_debug()
                and not benchmark_run
                and not self.heuristic_type == HeuristicType.USER_AUTOTUNE
        ):
            debug_cfg = self.best_candidate_config or launcher.config
            _, grid = self._interpret_args_grid(args, debug_cfg, runtime_blocks)
            debug_mode = self.maybe_run_debug(*launch_args, grid_=grid, stream=stream, launcher=launcher, **kwargs)
            if debug_mode:
                log.info("Kernel %s goes into %s and return.", self.get_fn_name(), debug_mode)
                return

        # it is faster than entering and exiting a context manager, even if the context
        # manager is a nullcontext.
        if autograd_profiler._is_profiler_enabled:
            with torch._C._profiler._RecordFunctionFast(
                    self.inductor_meta.get("kernel_name", "triton kernel"),
                    args,
                    {
                        "kernel_file": (self.filename or ""),
                        "kernel_hash": self.kernel_hash,
                        "kernel_backend": "triton",
                        "stream": stream,
                    },
            ):
                return launcher(
                    *launch_args,
                    **kwargs,
                    stream=stream,
                )
        else:
            return launcher(
                *launch_args,
                **kwargs,
                stream=stream,
            )

    def autotuner(self, *args, stream, benchmark_run=False, **kwargs):
        if self.best_launcher is not None:
            return
        if self.candidate_plan is None:
            self.candidate_plan = build_candidate_plan(
                self.configs, self.runtime_block_arg_names
            )
        autotune_start_time = time.perf_counter()
        if len(self.launchers) == 0:
            self._save_precompile_runtime_inputs(args, kwargs)
            start_time = time.time_ns()
            self.precompile()
            self.precompile_time_taken_ns = time.time_ns() - start_time

        candidate_count = len(self.candidate_plan["candidate_entries"])
        if not self.variant_launcher_map:
            self._refresh_variant_launchers()

        if candidate_count == 1:
            entry = self._first_compiled_candidate_entry()
            candidate = entry["candidate"]
            launcher = entry["launcher"]
            self._set_best_candidate(candidate, launcher)
            self.launchers = [launcher]
            log.info("%s benchmark elapsed time %ss", self.get_fn_name(), time.perf_counter() - autotune_start_time)
            return

        # Only deterministic reductions bypass timing here.
        if self._should_skip_autotune_for_determinism():
            self._pick_largest_compiled_candidate("deterministic")
        else:
            self.autotune_to_one_config(*args, **kwargs)
            log.info("[%s] picked=benchmark", self.get_fn_name())
        log.info("%s benchmark elapsed time %ss", self.get_fn_name(), time.perf_counter() - autotune_start_time)

    def _interpret_args_grid(
            self, args: tuple[Any, ...], cfg: Config, runtime_blocks=None
    ) -> tuple[tuple[Any, ...], tuple[int, int, int]]:

        numels = [
            arg
            for arg in self.fn.arg_names
            if "_numel" in arg
        ]
        # Constexpr args are passed as kwargs (e.g. BLOCK_SIZE=16) and take no
        # positional slot. Keeping them in the name list would shift every
        # following name and bind the trailing grid extras (_grid_0 ...) to the
        # wrong values, leaving _grid_2 undefined. Use triton's own constexpr
        # indices first so the filtering matches make_launcher's def_args, and
        # merge the declared_constexpr_names metadata as a complement. Args kept
        # in def_args as runtime blocks must stay positional.
        constexpr_names = {
            self.fn.arg_names[i]
            for i in getattr(self.fn, "constexprs", ())
            if i < len(self.fn.arg_names)
        }
        constexpr_names.update(self.inductor_meta.get("declared_constexpr_names", ()))
        constexpr_names.difference_update(self.runtime_block_arg_names)
        positional_arg_names = [
            arg for arg in self.fn.arg_names if arg not in constexpr_names
        ]
        runtime_blocks = runtime_blocks or ()
        if self.inductor_meta.get("group_enabled", False):
            runtime_block_names = tuple(
                self.inductor_meta.get("runtime_block_arg_names", ())
            )
            grid = GridExprNpu.from_grouped_meta_and_numel(
                self.inductor_meta,
                cfg,
                numels,
                runtime_block_names=runtime_block_names,
            ).eval_slow(
                dict(
                    zip(
                        [
                            *positional_arg_names,
                            *self.inductor_meta.get("extra_launcher_args", ()),
                            *runtime_block_names,
                        ],
                        (*args, *runtime_blocks),
                    )
                )
            )
        elif self.runtime_block_arg_names:
            grid = GridExprNpu.from_meta_and_set_numel(
                self.inductor_meta, cfg, numels
            ).eval_slow(
                dict(
                    zip(
                        [
                            *positional_arg_names,
                            *self.inductor_meta.get("extra_launcher_args", ()),
                            *self.runtime_block_arg_names,
                        ],
                        (*args, *runtime_blocks),
                    )
                )
            )
        else:
            grid = GridExprNpu.from_meta_and_set_numel(self.inductor_meta, cfg, numels).eval_slow(
                dict(
                    zip(
                        [
                            *positional_arg_names,
                            *self.inductor_meta.get("extra_launcher_args", ()),
                        ],
                        args,
                    )
                )
            )
        if self.inductor_meta.get("extra_launcher_args"):
            args = args[: -len(self.inductor_meta["extra_launcher_args"])]
        return args, grid


class NPUCostModelAutotuner(NPUCachingAutotuner):
    def __init__(
            self,
            fn,
            triton_meta,
            configs,
            save_cache_hook,
            mutated_arg_names: List[str],
            optimize_mem,
            heuristic_type,
            size_hints=None,
            inductor_meta=None,
            custom_kernel=False,
            filename: Optional[str] = None,
            reset_to_zero_arg_names: Optional[List[str]] = None,
            autotune_cache_info: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            fn,
            triton_meta,
            configs,
            save_cache_hook,
            mutated_arg_names,
            optimize_mem,
            heuristic_type,
            size_hints,
            inductor_meta,
            custom_kernel,
            filename,
            reset_to_zero_arg_names,
            autotune_cache_info,
        )
        self._costmodel_runtime_args = ()
        self._costmodel_runtime_kwargs = {}
        self._costmodel_fallback_configs = None

    def _prepare_configs_for_precompile(self):
        # Costmodel rebuilds TTIR in the parent after AsyncCompile has cleared
        # the Python function for pickling.
        self._ensure_kernel_loaded()
        runtime_args, runtime_kwargs = self._resolve_costmodel_runtime_inputs()
        self._apply_costmodel_to_configs(*runtime_args, **runtime_kwargs)

    def _save_precompile_runtime_inputs(self, args, kwargs):
        self._costmodel_runtime_args = args
        self._costmodel_runtime_kwargs = kwargs

    def _build_costmodel_runtime_args_from_size_hints(self):
        """Best-effort fallback runtime args when precompile is called without run()."""
        size_hints = getattr(self, "size_hints", None)
        if size_hints is None:
            return ()

        hint_map = {}
        if isinstance(size_hints, dict):
            hint_map.update(size_hints)
        elif isinstance(size_hints, (list, tuple)):
            axis_names = []
            if isinstance(getattr(self, "inductor_meta", None), dict):
                axis_names = list(self.inductor_meta.get("axis_names", []) or [])
            if axis_names and len(axis_names) == len(size_hints):
                for axis, val in zip(axis_names, size_hints):
                    hint_map[axis] = val
                    hint_map[f"{axis}_numel"] = val

        signature_names = list(self.triton_meta.get("signature", {}).keys())
        if not signature_names:
            return ()

        runtime_args = []
        for name in signature_names:
            key = str(name)
            if key.endswith("_numel"):
                val = hint_map.get(key)
                if val is None:
                    val = hint_map.get(key[:-6])
                int_val = self._try_parse_int_like(val)
                runtime_args.append(int_val if int_val is not None else 1)
            else:
                runtime_args.append(object())
        return tuple(runtime_args)

    def _resolve_costmodel_runtime_inputs(self):
        runtime_args = getattr(self, "_costmodel_runtime_args", ())
        runtime_kwargs = getattr(self, "_costmodel_runtime_kwargs", {})
        if runtime_args or runtime_kwargs:
            return runtime_args, runtime_kwargs

        fallback_args = self._build_costmodel_runtime_args_from_size_hints()
        if fallback_args:
            return fallback_args, {}
        return (), {}

    def _try_parse_int_like(self, value):
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        try:
            return int(value)
        except Exception:
            return None

    def _build_ttir_arg_value_map(self, ttir_text, runtime_args, runtime_kwargs=None, cfg=None):
        """Map TTIR arg id -> runtime value.

        Primary mapping uses frontend signature names (positional + kwargs) so callers
        can pass named args without relying on positional order only.
        """
        if runtime_kwargs is None:
            runtime_kwargs = {}
        cfg_kwargs = getattr(cfg, "kwargs", {}) if cfg is not None else {}

        m = re.search(r"tt\.func\s+public\s+@\w+\((.*?)\)\s+attributes", ttir_text, re.S)
        if m is None:
            return {}

        # Triton used to print function arguments as ``%arg0``, ``%arg1``,
        # etc.  Newer Triton-Ascend preserves frontend argument names (for
        # example ``%x0_numel`` and ``%X0BLOCK``).  Costmodel's
        # ``--arg-bindings`` interface is positional regardless of the SSA
        # spelling, so keep the TTIR position while also retaining the name
        # for a more reliable match against the frontend signature.
        ttir_arg_names = re.findall(
            r"%([A-Za-z_.$][\w.$-]*|arg\d+)\s*:", m.group(1)
        )
        if not ttir_arg_names:
            return {}

        signature_names = list(self.triton_meta.get("signature", {}).keys())
        name_to_value = {}
        for idx, name in enumerate(signature_names):
            if idx < len(runtime_args):
                name_to_value[name] = runtime_args[idx]
        for name, value in runtime_kwargs.items():
            if name in name_to_value or name in signature_names:
                name_to_value[name] = value
        for name, value in cfg_kwargs.items():
            if name not in signature_names:
                continue
            current_value = name_to_value.get(name)
            if name not in name_to_value or self._try_parse_int_like(current_value) is None:
                name_to_value[name] = value

        arg_value_map = {}
        for pos, ttir_name in enumerate(ttir_arg_names):
            # Prefer the preserved TTIR name.  Fall back to signature order
            # for legacy ``%argN`` TTIR and for any renamed/sanitized value.
            if ttir_name in name_to_value:
                arg_value_map[pos] = name_to_value[ttir_name]
                continue
            if pos < len(signature_names):
                signature_name = signature_names[pos]
                if signature_name in name_to_value:
                    arg_value_map[pos] = name_to_value[signature_name]
                    continue
            if pos < len(runtime_args):
                arg_value_map[pos] = runtime_args[pos]
        return arg_value_map

    def _build_costmodel_arg_bindings(self, ttir_text, runtime_args, runtime_kwargs=None, cfg=None):
        """Build costmodel arg-bindings string from TTIR arg ids and runtime values."""
        try:
            arg_value_map = self._build_ttir_arg_value_map(ttir_text, runtime_args, runtime_kwargs, cfg)
            if not arg_value_map:
                return ""

            bindings = []
            for arg_id in sorted(arg_value_map.keys()):
                int_value = self._try_parse_int_like(arg_value_map[arg_id])
                if int_value is None:
                    continue
                bindings.append(f"arg{arg_id}={int_value}")

            bindings.append("pid_x=0")
            if "tt.get_num_programs x" in ttir_text:
                num_programs_x = None
                if runtime_kwargs:
                    if "num_programs_x" in runtime_kwargs:
                        num_programs_x = self._try_parse_int_like(runtime_kwargs.get("num_programs_x"))
                    elif "grid" in runtime_kwargs:
                        grid = runtime_kwargs.get("grid")
                        if isinstance(grid, (tuple, list)) and len(grid) > 0:
                            num_programs_x = self._try_parse_int_like(grid[0])
                if num_programs_x is None:
                    num_programs_x = 1
                bindings.append(f"num_programs_x={num_programs_x}")

            return ",".join(bindings)
        except Exception:
            return ""

    def _build_costmodel_items(self, runtime_args, runtime_kwargs=None):
        """Build config->TTIR payloads for costmodel evaluation."""
        if runtime_kwargs is None:
            runtime_kwargs = {}
        items = []
        plan = build_candidate_plan(self.configs, self.runtime_block_arg_names)
        ttir_text_by_variant = {}

        candidate_entries = tuple(plan.get("candidate_entries", ()))
        for cfg, candidate in zip(self.configs, candidate_entries):
            variant_id = candidate["variant_id"]
            ttir_text = ttir_text_by_variant.get(variant_id)
            try:
                if ttir_text is None:
                    variant_cfg = config_from_dict(
                        plan["variants"][variant_id]["config"]
                    )
                    ttir_module = self._make_ttir_module_from_cfg(variant_cfg)
                    ttir_text = str(ttir_module)
                    ttir_text_by_variant[variant_id] = ttir_text
                candidate_runtime_kwargs = dict(runtime_kwargs)
                candidate_runtime_kwargs.update(dict(candidate["runtime_blocks"]))
                arg_bindings = self._build_costmodel_arg_bindings(
                    ttir_text, runtime_args, candidate_runtime_kwargs, cfg
                )
                items.append(
                    {
                        "config": cfg,
                        "ttir": ttir_text,
                        "arg_bindings": arg_bindings,
                    }
                )
            except Exception:
                items.append({"config": cfg, "ttir": "", "arg_bindings": ""})
        return items

    def _apply_costmodel_to_configs(self, *args, **kwargs):
        """Use triton-ascend costmodel path to prefilter configs before full compile."""
        self._costmodel_fallback_configs = None
        if self.heuristic_type == HeuristicType.USER_AUTOTUNE:
            return

        if not self.configs or len(self.configs) <= 1:
            return

        if not bool(npu_config.enable_costmodel_prefilter):
            return

        costmodel_ratio = float(getattr(npu_config, "costmodel_ratio", 0.25))
        if costmodel_ratio <= 0.0 or costmodel_ratio >= 1.0:
            return

        try:
            from triton.backends.ascend.runtime.costmodel_runtime import costmodel_bench
            costmodel_items = self._build_costmodel_items(args, kwargs)
            costmodel_start_time = time.perf_counter()
            costmodel_map = {}
            if npu_config.precompile_thread_num > 1 and len(costmodel_items) > 1:
                futures = [compile_thread_pool.submit(costmodel_bench, item) for item in costmodel_items]
                for future in futures:
                    cfg, latency = future.result()
                    if cfg is not None:
                        costmodel_map[cfg] = latency
            else:
                for item in costmodel_items:
                    cfg, latency = costmodel_bench(item)
                    if cfg is not None:
                        costmodel_map[cfg] = latency
            costmodel_elapsed = time.perf_counter() - costmodel_start_time
            log.debug("costmodel_bench elapsed time: %.6fs", costmodel_elapsed)
            log.debug("costmodel_bench result: %s", costmodel_map)
        except Exception as exc:
            log.warning("Skip costmodel prefilter because costmodel path is unavailable: %s", exc)  # noqa: G200
            return

        if not isinstance(costmodel_map, dict):
            return

        ranked_cfgs = [
            cfg for cfg, t in sorted(costmodel_map.items(), key=lambda kv: kv[1])
            if t != float("inf")
        ]
        target_count = max(1, math.ceil(len(self.configs) * costmodel_ratio))
        if len(ranked_cfgs) < target_count:
            log.warning("Config count filtered by costmodel is less than target count")
        if ranked_cfgs:
            selected_count = min(target_count, len(ranked_cfgs))
            filtered_win_configs = ranked_cfgs[:selected_count]
            filtered_out_configs = ranked_cfgs[selected_count:]
            self.configs = filtered_win_configs
            self._costmodel_fallback_configs = filtered_out_configs or None

    def _precompile_with_costmodel_fallback(self, compile_fn):
        primary_configs = self.configs
        primary_plan = self.candidate_plan
        if primary_plan is None:
            primary_plan = build_candidate_plan(
                primary_configs, self.runtime_block_arg_names
            )
        primary_compile_configs = self._precompile_variant_configs(primary_configs)
        try:
            compile_results = compile_fn(primary_compile_configs)
            self.compile_results = compile_results
            self.configs = primary_configs
            self.candidate_plan = primary_plan
            return
        except NoTritonConfigsError as primary_exc:
            fallback_configs = getattr(self, "_costmodel_fallback_configs", None)
            if not fallback_configs:
                raise
            log.warning(
                "No valid triton configs from costmodel-selected configs for kernel %s; "
                "retrying %d costmodel-filtered configs.",
                self.get_fn_name(),
                len(fallback_configs),
            )
            fallback_plan = build_candidate_plan(
                fallback_configs, self.runtime_block_arg_names
            )
            fallback_compile_configs = self._precompile_variant_configs(fallback_configs)
            try:
                compile_results = compile_fn(fallback_compile_configs)
                self.compile_results = compile_results
                self.configs = fallback_configs
                self.candidate_plan = fallback_plan
                return
            except NoTritonConfigsError as fallback_exc:
                raise NoTritonConfigsError(
                    f"No valid triton configs from costmodel-selected or fallback configs. "
                    f"Primary error: {primary_exc}. Fallback error: {fallback_exc}"
                ) from fallback_exc

    def _precompile_current_configs(self, compile_fn):
        self._precompile_with_costmodel_fallback(compile_fn)
        self._costmodel_fallback_configs = None


class NPUSymbolicGroupedAutotuner(NPUCachingAutotuner):
    def __init__(
            self,
            fn,
            triton_meta,
            configs,
            save_cache_hook,
            mutated_arg_names: List[str],
            optimize_mem,
            heuristic_type,
            size_hints=None,
            inductor_meta=None,
            custom_kernel=False,
            filename: Optional[str] = None,
            reset_to_zero_arg_names: Optional[List[str]] = None,
            autotune_cache_info: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            fn,
            triton_meta,
            configs,
            save_cache_hook,
            mutated_arg_names,
            optimize_mem,
            heuristic_type,
            size_hints,
            inductor_meta,
            custom_kernel,
            filename,
            reset_to_zero_arg_names,
            autotune_cache_info,
        )
        self.candidate_plan = self.inductor_meta["grouped_candidate_plan"]
        self.reachable_selection_keys = tuple(
            self.candidate_plan.get(
                "reachable_group_ids",
                range(self.candidate_plan["group_id_count"]),
            )
        )
        self.best_candidate_map = {}
        self.best_launcher_map = {}
        self._grouped_runtime_args_snapshot = ()
        self._grouped_variant_launchers_initialized = False

    def _build_candidate_plan(self, configs):
        return self.candidate_plan

    @staticmethod
    def _grouped_variant_load_meta(launcher) -> dict[str, Any]:
        if not hasattr(launcher, "bin") or not hasattr(launcher.bin, "asm"):
            raise RuntimeError("grouped cpp wrapper variant has no compiled binary")
        metadata = launcher.bin.metadata
        binary_path = launcher.bin.asm.get("cubin_path")
        if not binary_path:
            binary = launcher.bin.asm.get("npubin")
            if binary is None:
                raise RuntimeError("grouped cpp wrapper variant is missing npubin")
            _, binary_path = write(
                binary,
                "cubin",
                hash_type="cubin",
                specified_dir=split_aot_inductor_output_path(
                    config.aot_inductor.output_path
                )[0],
            )
        return {
            "mangled_name": (
                metadata.name
                if hasattr(metadata, "name")
                else metadata["name"]
            ),
            "shared_mem": (
                launcher.bin.shared
                if hasattr(launcher.bin, "shared")
                else metadata.shared
            ),
            "mix_mode": _metadata_value(metadata, "mix_mode", ""),
            "parallel_mode": _metadata_value(metadata, "parallel_mode", ""),
            # Triton-Ascend <= 3.2 exposes force_simt_only instead of is_pure_simt
            # (see static_launcher/adapter.py); mirror save_npu_kernel so a missing
            # field degrades to the same fallback instead of silently reading False.
            "is_pure_simt": bool(
                _metadata_value(
                    metadata,
                    "is_pure_simt",
                    _metadata_value(metadata, "force_simt_only", False),
                )
            ),
            "shared_mem_dynamic_size": _metadata_value(metadata, "shared_mem_dynamic_size", 0),
            "has_auto_blockify_blacklist_op": _metadata_value(metadata, "has_auto_blockify_blacklist_op", False),
            "auto_blockify_enabled": _metadata_value(metadata, "auto_blockify_enabled", None),
            "lock_num": _get_sync_block_lock_num(metadata),
            "sync_block_lock_layout": _get_sync_block_lock_layout(metadata),
            "auto_tile_and_bind_subblock": bool(
                _metadata_value(metadata, "auto_tile_and_bind_subblock", False)
            ),
            "lock_init_val": int(
                _metadata_value(metadata, "lock_init_val", 0) or 0
            ),
            "workspace_size": int(
                _metadata_value(metadata, "workspace_size", 0) or 0
            ),
            "cubin_path": binary_path,
        }

    def _record_grouped_cpp_wrapper_plan(self) -> None:
        best_by_group = {}
        selected_variant_ids = OrderedSet()
        for group_id in self.reachable_selection_keys:
            candidate = self.best_candidate_map.get(group_id)
            launcher = self.best_launcher_map.get(group_id)
            if candidate is None or launcher is None:
                raise RuntimeError(
                    f"grouped cpp wrapper is missing winner for group {group_id}"
                )
            variant_id = candidate["variant_id"]
            best_by_group[str(group_id)] = {
                "variant_id": variant_id,
                "policy_id": candidate["policy_id"],
            }
            selected_variant_ids.add(variant_id)

        for variant_id in selected_variant_ids:
            launcher = self.variant_launcher_map.get(variant_id)
            if launcher is None:
                raise RuntimeError(
                    f"grouped cpp wrapper is missing launcher for variant {variant_id}"
                )
            self.candidate_plan["variants"][variant_id]["load_meta"] = (
                self._grouped_variant_load_meta(launcher)
            )

        self.candidate_plan["best_by_group"] = best_by_group

    def save_npu_kernel(self, input_stream, input_launcher):
        self._record_grouped_cpp_wrapper_plan()
        super().save_npu_kernel(input_stream, input_launcher)

    def _set_group_best_candidate(self, group_id, candidate, launcher):
        self.best_candidate_map[group_id] = candidate
        self.best_launcher_map[group_id] = launcher

    def _pick_largest_compiled_candidate_per_group(self, reason):
        """Prefer each group's largest runnable tile, then multibuffer."""
        launchers_by_candidate_id = {
            entry["candidate"]["candidate_id"]: entry["launcher"]
            for entry in self.compiled_candidate_entries
        }
        for group_id in self.reachable_selection_keys:
            entries = []
            for candidate in self.candidate_plan["group_to_candidates"][group_id]:
                launcher = launchers_by_candidate_id.get(candidate["candidate_id"])
                if launcher is None or not launcher.runnable:
                    continue
                entries.append({"candidate": candidate, "launcher": launcher})
            if not entries:
                raise RuntimeError(
                    f"No compiled runtime block candidates are available for "
                    f"[{self.get_fn_name()}], group {group_id}."
                )
            entry = builtins.max(entries, key=self._deterministic_candidate_key)
            candidate, launcher = entry["candidate"], entry["launcher"]
            self._set_group_best_candidate(group_id, candidate, launcher)
            log.info(
                "[%s] group=%s picked=largest_tile(%s) config=%s",
                self.get_fn_name(),
                group_id,
                reason,
                candidate.get("full_config", launcher.config),
            )

    def _precompile_variants(self):
        if self._grouped_variant_launchers_initialized:
            return
        with self.lock:
            if self._grouped_variant_launchers_initialized:
                return
            if len(self.launchers) == 0:
                start_time = time.time_ns()
                self.kernel_name = self.get_fn_name()
                self._precompile_worker()
                self._make_launchers()
                self.precompile_time_taken_ns = time.time_ns() - start_time
            else:
                self._refresh_variant_launchers()
            self._grouped_variant_launchers_initialized = True

    def _runtime_feature_inputs(self, args) -> tuple[int, ...]:
        if "feature_arg_indices" not in self.candidate_plan:
            raise RuntimeError("grouped plan is missing feature_arg_indices")
        feature_arg_indices = tuple(self.candidate_plan["feature_arg_indices"])
        feature_sources = tuple(self.candidate_plan.get("feature_sources", ()))
        if feature_sources and len(feature_sources) != len(feature_arg_indices):
            raise RuntimeError("feature_sources and feature_arg_indices must match")
        runtime_feature_inputs = []
        for idxs, feature_source in zip(
            feature_arg_indices,
            feature_sources or ({},) * len(feature_arg_indices),
        ):
            values = tuple(int(args[idx]) for idx in idxs)
            source = feature_source.get("source")
            if source in ("outer_product", "reduction_product"):
                product = 1
                for value in values:
                    product *= value
                runtime_feature_inputs.append(product)
            else:
                if len(values) != 1:
                    raise RuntimeError(
                        f"feature source {source} expects one axis, got {values}"
                    )
                runtime_feature_inputs.append(values[0])
        return tuple(runtime_feature_inputs)

    def _resolve_group_id(self, runtime_feature_inputs: tuple[int, ...]) -> int:
        feature_specs = tuple(self.candidate_plan.get("group_features", ()))
        if len(runtime_feature_inputs) != len(feature_specs):
            raise RuntimeError(
                "runtime_feature_inputs and group_features must have the same length"
            )
        group_id = 0
        stride = 1
        for value, spec in zip(runtime_feature_inputs, feature_specs):
            buckets = tuple(spec["buckets"])
            group_id += bucketize(value, buckets) * stride
            stride *= len(buckets) + 1
        group_id_count = self.candidate_plan.get("group_id_count")
        if group_id_count is not None and group_id >= group_id_count:
            raise RuntimeError(
                f"group_id {group_id} is out of range for group_id_count {group_id_count}"
            )
        return group_id

    def _materialize_runtime_blocks(self, candidate, args) -> tuple[int, ...]:
        runtime_block_names = tuple(self.candidate_plan.get("runtime_block_append_order", ()))
        policy = self.candidate_plan["policies"][candidate["policy_id"]]
        runtime_block_rules = tuple(policy.get("runtime_block_rules", ()))
        primary_group_axis = self.inductor_meta.get("primary_group_axis")
        if primary_group_axis is not None:
            primary_block_name = f"{primary_group_axis.upper()}BLOCK"
            if len(runtime_block_rules) > 1:
                raise RuntimeError(
                    "grouped autotune V1 only supports one runtime block rule"
                )
            if runtime_block_rules and runtime_block_rules[0][0] != primary_block_name:
                raise RuntimeError(
                    "grouped autotune V1 runtime block rule must target primary block "
                    f"{primary_block_name}"
                )
        static_blocks = dict(policy.get("static_blocks", ()))
        resolved_blocks = dict(static_blocks)
        axis_arg_indices = dict(self.candidate_plan.get("axis_arg_indices", {}))
        grid_target = int(policy["grid_target"])
        for block_name, rule_items in runtime_block_rules:
            rule = dict(rule_items)
            if rule.get("op") != "ceildiv":
                raise RuntimeError(
                    f"runtime block rule op {rule.get('op')} is not supported"
                )
            axis_name = rule["axis_name"]
            if axis_name not in axis_arg_indices:
                raise RuntimeError(f"axis_arg_indices is missing axis {axis_name}")
            axis_numel = int(args[axis_arg_indices[axis_name]])
            resolved_blocks[block_name] = resolve_grouped_runtime_block(
                axis_numel=axis_numel,
                expected_grid=grid_target,
                block_sub=int(rule["block_sub"]),
                representative_numel=rule.get("representative_numel"),
                max_grid=rule.get("max_grid"),
            )
        missing_runtime_block_names = [
            name for name in runtime_block_names if name not in resolved_blocks
        ]
        if missing_runtime_block_names:
            raise RuntimeError(
                "runtime blocks are missing values for "
                f"{missing_runtime_block_names}"
            )
        return tuple(resolved_blocks[name] for name in runtime_block_names)

    def _diagnostic_runtime_blocks(self, candidate, args) -> tuple[int, ...]:
        return self._materialize_runtime_blocks(candidate, args)

    def _benchmark_feature_inputs_for_group(self, group_id: int) -> tuple[int, ...]:
        if "benchmark_feature_inputs_by_group" not in self.candidate_plan:
            raise RuntimeError(
                "grouped plan is missing benchmark_feature_inputs_by_group"
            )
        benchmark_inputs = self.candidate_plan["benchmark_feature_inputs_by_group"]
        if group_id >= len(benchmark_inputs):
            raise RuntimeError(
                f"group_id {group_id} is out of range for benchmark_feature_inputs_by_group"
            )
        return tuple(benchmark_inputs[group_id])

    def _materialize_benchmark_args(self, group_id: int):
        if "benchmark_axis_values_by_group" not in self.candidate_plan:
            raise RuntimeError(
                "grouped plan is missing benchmark_axis_values_by_group"
            )

        benchmark_axis_values = self.candidate_plan["benchmark_axis_values_by_group"]
        if group_id >= len(benchmark_axis_values):
            raise RuntimeError(
                f"group_id {group_id} is out of range for benchmark_axis_values_by_group"
            )

        axis_env = {
            axis_name: int(axis_value)
            for axis_name, axis_value in benchmark_axis_values[group_id]
        }

        def eval_expr(expr):
            if isinstance(expr, int):
                return expr
            if not isinstance(expr, dict):
                raise RuntimeError(f"unsupported benchmark expr payload: {expr}")
            if "const" in expr:
                return int(expr["const"])
            if "runtime_arg_index" in expr:
                runtime_arg_index = int(expr["runtime_arg_index"])
                if runtime_arg_index >= len(self._grouped_runtime_args_snapshot):
                    raise RuntimeError(
                        "benchmark expr runtime_arg_index is out of range: "
                        f"{runtime_arg_index}"
                    )
                return self._grouped_runtime_args_snapshot[runtime_arg_index]
            if "axis_name" in expr:
                axis_name = expr["axis_name"]
                if axis_name not in axis_env:
                    raise RuntimeError(
                        f"benchmark axis env is missing axis {axis_name}"
                    )
                return axis_env[axis_name]
            if "mul" in expr:
                product = 1
                for operand in expr["mul"]:
                    product *= eval_expr(operand)
                return product
            if "add" in expr:
                total = 0
                for operand in expr["add"]:
                    total += eval_expr(operand)
                return total
            if "floordiv" in expr:
                operands = tuple(eval_expr(operand) for operand in expr["floordiv"])
                if len(operands) != 2:
                    raise RuntimeError(
                        f"floordiv benchmark expr expects 2 operands: {expr}"
                    )
                return operands[0] // operands[1]
            raise RuntimeError(f"unsupported benchmark expr payload: {expr}")

        def materialize_dtype(dtype):
            if isinstance(dtype, str):
                dtype_name = dtype.removeprefix("torch.")
                return getattr(torch, dtype_name)
            return dtype

        def workspace_factory(count, device, dtype, zero_mode):
            if hasattr(self, "_benchmark_workspace_factory"):
                return self._benchmark_workspace_factory(count, device, dtype, zero_mode)
            if zero_mode == "ZERO_ON_CALL":
                return torch.zeros(count, device=device, dtype=dtype)
            return torch.empty(count, device=device, dtype=dtype)

        def integer_benchmark_range(spec_index):
            """Value range the real argument at this position actually spans.

            rand_strided zero-fills integer tensors, so every indirect load in
            the benchmark resolves to the same element and the gather costs
            nothing. A gather kernel is then ranked on memory behaviour it will
            never see: for an embedding reduction the candidates that handle
            scattered rows well and the ones that do not land within a few
            percent of each other, while differing by an order of magnitude on
            real data. Sampling the range the real argument spans restores the
            divergence, and cannot go out of bounds because the real launch
            already indexes with exactly these values.

            Restricted to reduction kernels so that every other grouped
            heuristic keeps benchmarking on byte-identical inputs to today.
            """
            if self.heuristic_type not in (
                HeuristicType.REDUCTION,
                HeuristicType.PERSISTENT_REDUCTION,
            ):
                return None
            if spec_index >= len(self._grouped_runtime_args_snapshot):
                return None
            real_arg = self._grouped_runtime_args_snapshot[spec_index]
            if not isinstance(real_arg, torch.Tensor) or real_arg.numel() == 0:
                return None
            if real_arg.dtype.is_floating_point or real_arg.dtype == torch.bool:
                return None
            return int(real_arg.min()), int(real_arg.max())

        def fill_integer_range(tensor, low, high):
            """Draw from an inclusive range without overflowing its bound.

            random_ takes an exclusive upper bound, which cannot be reached by
            adding one once the inclusive bound already sits at the dtype
            maximum, and a real argument does reach it: this reduction's input
            carries an int64 sentinel at exactly that maximum. Drop that single
            value from the draw rather than overflow computing the bound. Every
            value drawn still lies within the range the real argument spans,
            which is what keeps an indirect load in bounds.
            """
            info = torch.iinfo(tensor.dtype)
            low = max(int(low), info.min)
            high = min(int(high), info.max)
            upper_exclusive = high + 1 if high < info.max else info.max
            if upper_exclusive <= low:
                tensor.fill_(low)
                return
            tensor.random_(low, upper_exclusive)

        def materialize_spec(spec, kind, spec_index=-1):
            spec_kind = spec.get("kind")
            source = spec.get("source")
            if source == "runtime_arg":
                runtime_arg_index = int(spec["index"])
                if runtime_arg_index >= len(self._grouped_runtime_args_snapshot):
                    raise RuntimeError(
                        f"{kind} runtime_arg index {runtime_arg_index} is out of range"
                    )
                return self._grouped_runtime_args_snapshot[runtime_arg_index]
            if source == "axis_expr":
                return eval_expr(spec["expr"])
            if spec_kind == "tensor" and source in ("buffer", "constant"):
                size = tuple(eval_expr(expr) for expr in spec["size_exprs"])
                stride = tuple(eval_expr(expr) for expr in spec["stride_exprs"])
                dtype = materialize_dtype(spec["dtype"])
                tensor_factory = getattr(self, "_benchmark_tensor_factory", None)
                if tensor_factory is None:
                    tensor_factory = rand_strided
                tensor = tensor_factory(size, stride, dtype, spec["device"])
                if not dtype.is_floating_point and dtype != torch.bool:
                    value_range = integer_benchmark_range(spec_index)
                    if value_range is not None:
                        fill_integer_range(tensor, *value_range)
                return tensor
            if spec_kind == "workspace" and source == "workspace":
                count = eval_expr(spec["count_expr"])
                return workspace_factory(
                    count,
                    spec["device"],
                    materialize_dtype(spec["dtype"]),
                    spec["zero_mode"],
                )
            raise RuntimeError(f"{kind} spec source {source} is not supported")

        return tuple(
            materialize_spec(spec, f"{spec.get('kind', 'unknown')} arg", spec_index)
            for spec_index, spec in enumerate(
                self.candidate_plan.get("ordered_arg_specs", ())
            )
        )

    def _build_grouped_benchmark_entries(self):
        entries = []
        compiled_launcher_by_candidate_id = {
            entry["candidate"]["candidate_id"]: entry["launcher"]
            for entry in self.compiled_candidate_entries
        }
        for group_id, candidates in enumerate(self.candidate_plan["group_to_candidates"]):
            if not candidates:
                continue
            benchmark_args = self._materialize_benchmark_args(group_id)
            for candidate in candidates:
                launcher = compiled_launcher_by_candidate_id.get(
                    candidate["candidate_id"]
                )
                if launcher is None or not launcher.runnable:
                    continue
                runtime_blocks = self._materialize_runtime_blocks(candidate, benchmark_args)
                launch_args = self._build_runtime_launch_args(
                    benchmark_args, runtime_blocks
                )
                entries.append(
                    {
                        "group_id": group_id,
                        "candidate": candidate,
                        "launcher": launcher,
                        "runtime_blocks": runtime_blocks,
                        "launch_args": launch_args,
                    }
                )
        return tuple(entries)

    def _grouped_kernel_args_prefix(self, launch_args):
        return launch_args[: len(self.fn.arg_names)]

    def _benchmark_grouped_entries(self, entries, **kwargs):
        if not entries:
            return ()
        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())
        kernel_funcs = []
        kernel_entry_indices = []
        timings = [None] * len(entries)

        def kernel_call(entry):
            launcher = entry["launcher"]
            launch_args = entry["launch_args"]
            kernel_args_prefix = self._grouped_kernel_args_prefix(launch_args)

            def call_kernel():
                if not launcher.runnable:
                    return
                if launcher.config.pre_hook is not None:
                    pre_hook_args = {
                        **dict(zip(self.arg_names, launch_args)),
                        **launcher.config.kwargs,
                    }
                    launcher.config.pre_hook(
                        pre_hook_args
                    )
                cloned_args, cloned_kwargs = self.clone_args(*launch_args, **kwargs)
                self.reset_to_zero_args(*kernel_args_prefix, **kwargs)
                launcher(
                    *cloned_args,
                    **cloned_kwargs,
                    stream=stream,
                )

            return call_kernel

        for entry_idx, entry in enumerate(entries):
            launcher = entry["launcher"]
            n_spills = launcher.n_spills
            if not self.custom_kernel and n_spills > self.inductor_meta.get(
                "spill_threshold", 16
            ):
                timings[entry_idx] = float("inf")
                continue
            kernel_funcs.append(kernel_call(entry))
            kernel_entry_indices.append(entry_idx)

        if not kernel_funcs:
            return tuple(timings)

        batch_timings = self._benchmark_kernel_funcs_batch(kernel_funcs, "grouped")
        if batch_timings is not None:
            for entry_idx, timing in zip(kernel_entry_indices, batch_timings):
                timings[entry_idx] = timing
            return tuple(timings)

        # Leaves only the candidates that can still win this group as None, so the
        # full measurement below runs on those alone.
        self._screen_grouped_entries(
            entries, kernel_funcs, kernel_entry_indices, timings
        )

        return tuple(
            timing
            if timing is not None
            else self._bench_with_launch_args(
                entry["launcher"],
                entry["launch_args"],
                self._grouped_kernel_args_prefix(entry["launch_args"]),
                **kwargs,
            )
            for entry, timing in zip(entries, timings)
        )

    # Screening pays for itself only above the selector's own ceiling: below it the
    # screen would time every candidate and then keep them all anyway.
    _GROUPED_SCREEN_MIN_CANDIDATES = 200

    def _screen_grouped_entries(
        self, entries, kernel_funcs, kernel_entry_indices, timings
    ):
        """Rank a group's candidates by one launch each, keeping only contenders.

        The non-grouped sweep already works this way (see the prerun block in
        _benchmark_candidate_entries); the grouped sweep never picked it up and so
        pays the full repeated measurement for every candidate. A specialized
        compile can afford that, but a grouped reduction benchmarks a bucket
        representative rather than a real shape: the pool is an order of magnitude
        larger, and it holds configs whose loop count explodes at the
        representative's reduction length. Measuring those to full precision only
        establishes how badly they lose.

        Candidates that are screened out keep their single-launch time as their
        timing. That is a fair ranking for them because they are not going to be
        the group's winner, and the winner itself is still chosen by the same full
        measurement as before.

        Mutates `timings` in place; entries left at None are the ones to measure.
        """
        if self.heuristic_type not in (
            HeuristicType.REDUCTION,
            HeuristicType.PERSISTENT_REDUCTION,
        ):
            return
        if len(kernel_entry_indices) <= self._GROUPED_SCREEN_MIN_CANDIDATES:
            return

        screened_ms = {}
        by_group = {}
        for kernel_func, entry_idx in zip(kernel_funcs, kernel_entry_indices):
            try:
                elapsed_ms = _measure_prerun_ms(kernel_func)
            except Exception as exc:
                screen_log_str = (
                    f"PreRun [{self.fn.__name__}], grouped candidate: "
                    f"{entries[entry_idx]['candidate']['candidate_id']}\n err: {exc}"
                )
                if not autotune_continue_on_failure:
                    raise RuntimeError(screen_log_str) from exc
                log.warning(screen_log_str)
                timings[entry_idx] = float("inf")
                continue
            screened_ms[entry_idx] = elapsed_ms
            by_group.setdefault(entries[entry_idx]["group_id"], []).append(
                (entry_idx, elapsed_ms)
            )

        # Each group picks its own winner, so each group keeps its own contenders.
        selected = set()
        for group_timings in by_group.values():
            selected |= set(_select_prerun_top_candidates(group_timings))

        for entry_idx, elapsed_ms in screened_ms.items():
            if entry_idx not in selected:
                timings[entry_idx] = elapsed_ms

        log.info(
            "%s grouped screen kept %s of %s candidates across %s groups",
            self.get_fn_name(),
            len(selected),
            len(screened_ms),
            len(by_group),
        )

    def _autotune_all_groups(self, *args, **kwargs):
        self._grouped_runtime_args_snapshot = args
        try:
            entries = self._build_grouped_benchmark_entries()
            entry_group_ids = {entry["group_id"] for entry in entries}
            missing_entry_groups = tuple(
                group_id
                for group_id in self.reachable_selection_keys
                if group_id not in entry_group_ids
            )
            if missing_entry_groups:
                raise RuntimeError(
                    "reachable grouped autotune groups have no benchmark entries after "
                    "precompile/make_launcher filtering: "
                    f"{missing_entry_groups}"
                )
            timings = self._benchmark_grouped_entries(entries, **kwargs)
            if len(timings) != len(entries):
                raise RuntimeError(
                    "grouped benchmark timing count does not match benchmark entries"
                )
            best_by_group = {}
            for entry, timing in zip(entries, timings):
                group_id = entry["group_id"]
                if group_id not in best_by_group or timing < best_by_group[group_id][0]:
                    best_by_group[group_id] = (timing, entry)
            missing_best_groups = tuple(
                group_id
                for group_id in self.reachable_selection_keys
                if group_id not in best_by_group
            )
            if missing_best_groups:
                raise RuntimeError(
                    "reachable grouped autotune groups failed to select a best candidate: "
                    f"{missing_best_groups}"
                )
            for group_id, (_, best_entry) in best_by_group.items():
                self._set_group_best_candidate(
                    group_id,
                    best_entry["candidate"],
                    best_entry["launcher"],
                )
                log.info(
                    "[%s] group=%s picked=benchmark config=%s",
                    self.get_fn_name(),
                    group_id,
                    best_entry["candidate"].get(
                        "full_config", best_entry["launcher"].config
                    ),
                )
        finally:
            self._grouped_runtime_args_snapshot = ()

    def _all_reachable_groups_tuned(self):
        return all(
            group_id in self.best_launcher_map
            for group_id in self.reachable_selection_keys
        )

    def ensure_grouped_autotune_ready(self, *args, **kwargs):
        self._precompile_variants()
        with self.lock:
            if self._all_reachable_groups_tuned():
                return
            if self._should_skip_autotune_for_determinism():
                self._pick_largest_compiled_candidate_per_group("deterministic")
                return
            self._autotune_all_groups(*args, **kwargs)

    def run(
        self, *args, stream, benchmark_run=False, **kwargs
    ):  # type:ignore[override]
        _install_npu_tma_runtime_allocator()
        self.ensure_grouped_autotune_ready(*args, **kwargs)
        runtime_feature_inputs = self._runtime_feature_inputs(args)
        group_id = self._resolve_group_id(runtime_feature_inputs)
        # Grouped autotune reuses the same keyed winner caches, indexed by group_id.
        candidate = self.best_candidate_map.get(group_id)
        launcher = self.best_launcher_map.get(group_id)
        if candidate is None or launcher is None:
            raise RuntimeError(
                f"runtime inputs resolved to unreachable grouped autotune group {group_id}"
            )
        runtime_blocks = self._materialize_runtime_blocks(
            candidate,
            args,
        )
        selected_config = candidate.get(
            "full_config",
            self.candidate_plan["variants"][candidate["variant_id"]]["config"],
        )
        log.info(
            "grouped dispatch group: kernel=%s feature_inputs=%s group_id=%s selected_config=%s runtime_blocks=%s",
            self.inductor_meta.get("kernel_name", self.fn.__name__),
            runtime_feature_inputs,
            group_id,
            selected_config,
            runtime_blocks,
        )
        if launcher.store_cubin and (
            not benchmark_run or not self.cuda_kernel_saved
        ):
            self.save_gpu_kernel(stream, launcher)
        return launcher(
            *self._build_runtime_launch_args(args, runtime_blocks),
            stream=stream,
            **kwargs,
        )

class NPUDebugAutotuner(NPUCostModelAutotuner):
    def __init__(
        self,
        *args,
        regex_filter="",
        with_profiler=False,
        with_bandwidth_info=True,
        **kwargs,
    ):
        # Mirror upstream DebugAutotuner: with_profiler / with_bandwidth_info are
        # consumed here instead of being forwarded to the base autotuner, which
        # does not accept them.
        self.regex_filter = regex_filter
        self.with_profiler = with_profiler
        self.with_bandwidth_info = with_bandwidth_info
        super().__init__(*args, **kwargs)
        self.cached = None

    def run(self, *args, stream, **kwargs):
        # Mirror upstream DebugAutotuner.run(): the generated wrapper only passes
        # the kernel arguments plus `stream`, and the NPU launcher derives its own
        # grid, so there is no `input_grid` to forward here.
        if not self.with_bandwidth_info:
            kwargs.setdefault("benchmark_run", True)
            super().run(*args, stream=stream, **kwargs)
            return
        possible_names = _find_names(self)
        if possible_names:
            kernel_name = f"{max(possible_names, key=len)}"
        else:
            kernel_name = self.inductor_meta.get("kernel_name") or self.fn.__name__
        if not re.match(self.regex_filter, kernel_name):
            return
        super().run(*args, stream=stream, **kwargs)
        (launcher,) = self.launchers

        if self.cached is None:
            ms = self.bench(launcher, *args, with_profiler=self.with_profiler)
            num_in_out_ptrs = len(
                [
                    arg_name
                    for arg_name in self.fn.arg_names
                    if arg_name.startswith("in_out_ptr")
                ]
            )
            num_gb = get_num_bytes(*args, num_in_out_args=num_in_out_ptrs) / 1e9
            gb_per_s = num_gb / (ms / 1e3)
            self.cached = (ms, num_gb, gb_per_s, kernel_name)
        else:
            ms, num_gb, gb_per_s, kernel_name = self.cached
        collected_calls.append((ms, num_gb, gb_per_s, kernel_name))
        print(
            create_bandwidth_info_str(ms, num_gb, gb_per_s, suffix=f" \t {kernel_name}")
        )

def _use_fasta_autotune(inductor_meta, is_reduction=False):
    # FASTAUTOTUNE independently enables FastA, irrespective of the upstream
    # max-autotune flags. Use the standard tuner for grouped selection and
    # deterministic reductions, whose selection contracts FastA does not implement.
    return (
        npu_config.fasta_autotune
        and not inductor_meta.get("group_enabled", False)
        and not (
            is_reduction
            and (
                inductor_meta.get("deterministic")
                or inductor_meta.get("are_deterministic_algorithms_enabled")
            )
        )
    )


def cached_autotune(
    size_hints: Optional[List[int]],
    configs: List[Config],
    triton_meta,
    heuristic_type,
    filename=None,
    inductor_meta=None,
    custom_kernel=False,
    caching_autotuner_cls=None,
    debug_autotuner_cls=NPUDebugAutotuner,
    pinnable: bool = True,
):
    """
    A copy of triton.autotune that calls our subclass.  Our subclass
    has additional debugging, error handling, and on-disk caching.

    ``pinnable`` matches upstream ``user_autotune``. NPU does not read the
    KERNEL_CONFIGS pin table, so the flag does not change config selection.
    """
    del pinnable
    inductor_meta = {} if inductor_meta is None else inductor_meta
    if size_hints is not None and heuristic_type in (
        HeuristicType.REDUCTION,
        HeuristicType.PERSISTENT_REDUCTION,
    ):
        configs = _enforce_reduction_config_block_minimums(
            configs, size_hints, inductor_meta
        )
    configs = unique_configs(configs)
    if not (len(configs) == 1 or filename):
        raise RuntimeError("assert len(configs) == 1 or filename")

    disabled = inductor_meta.get("force_disable_caches", False)

    # on disk caching logic and/or remote caching
    autotune_cache = None
    if (
            not disabled
            and filename is not None
            and (len(configs) > 1 or inductor_meta.get("coordinate_descent_tuning") or inductor_meta.get("npu_combo_groups"))
            and not os.environ.get("TRITON_INTERPRET", "0") == "1"
    ):
        configs_hash = hash_configs(configs)
        if inductor_meta.get("npu_combo_groups"):
            import hashlib
            import json
            configs_hash = hashlib.sha256((configs_hash + json.dumps((
                inductor_meta.get("npu_combo_strategy"),
                inductor_meta["npu_combo_groups"],
                inductor_meta.get("npu_combo_shared_seeds"),
            ), sort_keys=True)).encode()).hexdigest()

        autotune_cache = AutotuneCache.create(inductor_meta, filename, configs_hash)
        if autotune_cache:
            best_config = autotune_cache.read_best(inductor_meta, configs)
            if best_config:
                configs = [best_config]
                if inductor_meta.get("npu_combo_groups"):
                    inductor_meta["npu_combo_cache_hit"] = True
    else:
        if disabled:
            log.debug("autotune caching is disabled by config.force_disable_caches")

    mutated_arg_names = inductor_meta.pop("mutated_arg_names", ())
    optimize_mem = inductor_meta.pop("optimize_mem", True)

    if "restore_value" in triton_meta:
        mutated_arg_names += triton_meta.pop("restore_value")

    reset_to_zero_arg_names: List[str] = []
    if "reset_to_zero" in triton_meta:
        reset_to_zero_arg_names.extend(triton_meta.pop("reset_to_zero"))

    def decorator(fn):

        if inductor_meta.get("profile_bandwidth"):
            return debug_autotuner_cls(
                fn,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                regex_filter=inductor_meta["profile_bandwidth_regex"],
                with_profiler=inductor_meta[
                    "profile_bandwidth_with_do_bench_using_profiling"
                ],
                configs=configs,
                save_cache_hook=autotune_cache and autotune_cache.save,
                mutated_arg_names=mutated_arg_names,
                reset_to_zero_arg_names=reset_to_zero_arg_names,
                optimize_mem=optimize_mem,
                heuristic_type=heuristic_type,
                size_hints=size_hints,
                custom_kernel=custom_kernel,
                filename=filename,
                with_bandwidth_info=True,
            )

        if caching_autotuner_cls is None and _use_fasta_autotune(
            inductor_meta,
            heuristic_type in (HeuristicType.REDUCTION, HeuristicType.PERSISTENT_REDUCTION),
        ):
            from .fasta_autotune import NPUFastAutotuner
            return NPUFastAutotuner(
                fn,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                configs=configs,
                save_cache_hook=autotune_cache and autotune_cache.save,
                mutated_arg_names=mutated_arg_names,
                reset_to_zero_arg_names=reset_to_zero_arg_names,
                optimize_mem=optimize_mem,
                heuristic_type=heuristic_type,
                size_hints=size_hints,
                custom_kernel=custom_kernel,
                filename=filename,
            )

        if caching_autotuner_cls is None and inductor_meta.get("group_enabled", False):
            return NPUSymbolicGroupedAutotuner(
                fn,
                triton_meta=triton_meta,
                inductor_meta=inductor_meta,
                configs=configs,
                save_cache_hook=autotune_cache and autotune_cache.save,
                mutated_arg_names=mutated_arg_names,
                reset_to_zero_arg_names=reset_to_zero_arg_names,
                optimize_mem=optimize_mem,
                heuristic_type=heuristic_type,
                size_hints=size_hints,
                custom_kernel=custom_kernel,
                filename=filename,
            )

        combo_autotuner_cls = None
        if inductor_meta.get("npu_combo_groups") and caching_autotuner_cls is None:
            from .combo_subkernel_autotune import NPUComboSubkernelAutotuner
            combo_autotuner_cls = NPUComboSubkernelAutotuner
        autotuner_cls = caching_autotuner_cls or combo_autotuner_cls or (
            NPUCostModelAutotuner
            if npu_config.enable_costmodel_prefilter
            else NPUCachingAutotuner
        )
        return autotuner_cls(
            fn,
            triton_meta=triton_meta,
            inductor_meta=inductor_meta,
            configs=configs,
            save_cache_hook=autotune_cache and autotune_cache.save,
            mutated_arg_names=mutated_arg_names,
            reset_to_zero_arg_names=reset_to_zero_arg_names,
            optimize_mem=optimize_mem,
            heuristic_type=heuristic_type,
            size_hints=size_hints,
            custom_kernel=custom_kernel,
            filename=filename,
        )

    return decorator

def patch_triton_heuristics_cached_autotune():
    torch._inductor.runtime.triton_heuristics.cached_autotune = cached_autotune

def brutal_prune_tiling_configs_if_fast_run(configs, inductor_meta) -> List[Config]:
    import os
    max_num_str = os.environ.get("FAST_RUN_WITH_MAX_TILING_NUM", "-1")
    try:
        max_num = int(max_num_str)
    except ValueError:
        max_num = -1

    if max_num > 0 and len(configs) > max_num:
        configs = configs[-1 * max_num:]
        logging.debug("[%s], prune tiling configs to [%s]",
                      inductor_meta["kernel_name"],
                      len(configs))
    return configs

def set_reduction_runtime_blocks_to_numel(configs, split_axis, axis_names, size_hints, runtime_block_arg_names):
    runtime_block_arg_names = set(runtime_block_arg_names)
    if not runtime_block_arg_names:
        return

    for cfg in configs:
        for axis in split_axis:
            axis_name = axis_names[axis]
            if not axis_name.startswith("r"):
                continue
            block_name = f"{axis_name.upper()}BLOCK"
            if block_name not in runtime_block_arg_names:
                continue
            cfg.kwargs[block_name] = size_hints[axis]

        if "split_blocks" in cfg.kwargs:
            cfg.kwargs["split_blocks"] = tuple(
                cfg.kwargs[f"{axis_names[axis].upper()}BLOCK"]
                for axis in split_axis
            )

# split:sizeof split, xblock:axis1 length, rblock:axis2 length
def triton_config_npu_index(
    size_hints,
    inductor_meta,
    triton_meta=None,
    is_reduction=False,
    is_persistent_reduction=False,

) -> List[Config]:
    if inductor_meta.get("combo_subkernel_meta"):
        return _triton_config_npu_index_combo(size_hints, inductor_meta, triton_meta)
    if inductor_meta.get("group_enabled", False):
        if inductor_meta.get("extra_launcher_args"):
            raise RuntimeError(
                "grouped autotune reached runtime config with extra_launcher_args; "
                "this path is not supported for the current autogenerated Triton grouped autotune flow"
            )
        return _triton_config_npu_index_grouped(
            size_hints,
            inductor_meta,
            triton_meta=triton_meta,
            is_reduction=is_reduction,
            is_persistent_reduction=is_persistent_reduction,
        )
    return _triton_config_npu_index_legacy(
        size_hints,
        inductor_meta,
        triton_meta=triton_meta,
        is_reduction=is_reduction,
        is_persistent_reduction=is_persistent_reduction,
    )


def _triton_config_npu_index_combo(size_hints, inductor_meta, triton_meta):
    """Generate candidates for one launch containing all combo subkernels."""
    if inductor_meta.get("npu_combo_per_subkernel"):
        from .combo_subkernel_autotune import make_subkernel_configs
        return make_subkernel_configs(inductor_meta, triton_meta)
    subkernels = inductor_meta["combo_subkernel_meta"]
    axis_names = inductor_meta["axis_names"]
    input_signature = (triton_meta or {}).get("signature", {})
    input_ptr_num = sum("ptr" in name for name in input_signature)
    kernel_type = NPUKernelType(inductor_meta.get("npu_kernel_type", "simd"))
    generator = ComboTileGenerator(
        subkernels,
        input_ptr_num=input_ptr_num,
        npu_kernel_type=kernel_type,
    )
    if kernel_type == NPUKernelType.SIMD_SIMT_MIX:
        configs = []
        for mode in (NPUKernelType.SIMT_ONLY, NPUKernelType.SIMT_TEMPLATE):
            generator.set_kernel_type(mode)
            configs.extend(generator.descend_split_tiling())
    else:
        configs = generator.descend_split_tiling()
    if not configs:
        raise RuntimeError("No legal shared tiling for the complete combo kernel")

    for candidate in configs:
        candidate.kwargs["split_axis"] = tuple(generator.split_axis)
        candidate.kwargs["split_blocks"] = tuple(
            candidate.kwargs[f"{axis_names[axis].upper()}BLOCK"]
            for axis in generator.split_axis
        )
    logging.debug(
        "[%s], combo candidate tiling count: [%s]",
        inductor_meta["kernel_name"], len(configs),
    )
    return brutal_prune_tiling_configs_if_fast_run(configs, inductor_meta)


def _triton_config_npu_index_grouped(
    size_hints,
    inductor_meta,
    triton_meta=None,
    is_reduction=False,
    is_persistent_reduction=False,
) -> List[Config]:
    group_features = tuple(inductor_meta.get("group_features", ()))
    signature_names = tuple((triton_meta or {}).get("signature", {}).keys())
    axis_names = tuple(inductor_meta.get("axis_names", ()))
    axis_static_values = tuple(inductor_meta.get("axis_static_values", ()))

    axis_arg_indices = {}
    for axis_name in axis_names:
        arg_name = f"{axis_name}_numel"
        if arg_name in signature_names:
            axis_arg_indices[axis_name] = signature_names.index(arg_name)

    def resolve_feature_arg_indices(feature_spec) -> tuple[int, ...]:
        source = feature_spec["source"]
        axis_names = tuple(feature_spec["axis_names"])
        if source in ("primary_axis", "axis") and len(axis_names) != 1:
            raise RuntimeError(
                f"group feature {feature_spec['name']} expects exactly one axis, got {axis_names}"
            )
        if source not in ("primary_axis", "axis", "outer_product", "reduction_product"):
            raise RuntimeError(
                f"group feature source {source} is not supported by feature_arg_indices v1"
            )
        indices = []
        for axis_name in axis_names:
            arg_name = f"{axis_name}_numel"
            if arg_name not in signature_names:
                raise RuntimeError(
                    f"group feature {feature_spec['name']} arg {arg_name} is missing from signature"
                )
            indices.append(signature_names.index(arg_name))
        return tuple(indices)

    feature_arg_indices = tuple(
        resolve_feature_arg_indices(feature_spec) for feature_spec in group_features
    )

    try:
        group_representatives = build_group_representatives(
            group_features,
            axis_names,
            axis_static_values,
        )
    except UnsupportedGroupedPlan as exc:
        raise RuntimeError(
            "invalid grouped autotune plan reached runtime config; "
            "the current grouped codegen guard should have rejected this plan earlier"
        ) from exc
    group_id_count = group_representatives["group_id_count"]
    reachable_group_ids = set(group_representatives["reachable_group_ids"])
    runtime_block_arg_names = tuple(inductor_meta.get("runtime_block_arg_names", ()))
    primary_group_axis = inductor_meta.get("primary_group_axis")
    if primary_group_axis is None:
        raise RuntimeError("grouped autotune plan is missing primary_group_axis")
    primary_block_name = f"{primary_group_axis.upper()}BLOCK"
    # primary_block_name may legitimately be absent from runtime_block_arg_names
    # when the primary group axis is a reduction TILING axis (bucketed via
    # R0BLOCK_SUB per variant, no grid block); in that case any grid comes from
    # the static non-reduction split axes. build_grouped_launch_policy handles
    # both shapes, so no guard is needed here.

    def benchmark_axis_env(group_id: int) -> dict[str, int]:
        axis_values = group_representatives["benchmark_axis_values_by_group"][group_id]
        return {axis_name: int(axis_value) for axis_name, axis_value in axis_values}

    primary_feature_index = find_primary_feature_index(
        group_features, primary_group_axis
    )
    base_size_hints = {
        axis_name: int(size_hints.get(axis_name, 1))
        for axis_name in axis_names
    }

    def representative_size_hints(group_id: int) -> dict[str, int]:
        representative = dict(base_size_hints)
        representative.update(benchmark_axis_env(group_id))
        return representative

    variant_configs = []
    variant_key_to_id = {}
    policies = {}
    group_to_candidates = []
    candidate_entries = []
    for group_id in range(group_id_count):
        if group_id not in reachable_group_ids:
            group_to_candidates.append(())
            continue
        legacy_configs = _triton_config_npu_index_legacy(
            representative_size_hints(group_id),
            inductor_meta,
            triton_meta=triton_meta,
            is_reduction=is_reduction,
            is_persistent_reduction=is_persistent_reduction,
        )
        group_candidates = []
        group_candidate_keys = set()
        for variant_idx, legacy_cfg in enumerate(legacy_configs):
            variant_cfg = strip_runtime_blocks_from_cfg(
                legacy_cfg, runtime_block_arg_names
            )
            variant_key = repr(config_to_dict(variant_cfg))
            variant_id = variant_key_to_id.get(variant_key)
            if variant_id is None:
                variant_id = f"v{len(variant_configs)}"
                variant_key_to_id[variant_key] = variant_id
                variant_configs.append(variant_cfg)
            policy_id = f"p{group_id}_{variant_id}"
            if len(legacy_configs) > 1:
                policy_id = f"{policy_id}_{variant_idx}"
            policy = build_grouped_launch_policy(
                group_id=group_id,
                cfg=legacy_cfg,
                runtime_block_arg_names=runtime_block_arg_names,
                group_features=group_features,
                primary_group_axis=primary_group_axis,
                primary_feature_index=primary_feature_index,
                axis_env=benchmark_axis_env(group_id),
                npu_num_vector_core=npu_config.num_vector_core,
            )
            candidate_key = (
                variant_id,
                tuple(policy.get("static_blocks", ())),
                tuple(policy.get("runtime_block_rules", ())),
                int(policy.get("grid_target", 1)),
            )
            if candidate_key in group_candidate_keys:
                continue
            group_candidate_keys.add(candidate_key)
            policies[policy_id] = policy
            candidate = {
                "candidate_id": f"g{group_id}_c{len(group_candidates)}",
                "selection_key": group_id,
                "variant_id": variant_id,
                "policy_id": policy_id,
                "full_config": config_to_dict(legacy_cfg),
                "runtime_blocks": tuple(policy.get("static_blocks", ())),
            }
            group_candidates.append(candidate)
            candidate_entries.append(candidate)
        group_to_candidates.append(tuple(group_candidates))

    variant_order = tuple(f"v{idx}" for idx in range(len(variant_configs)))
    ordered_arg_specs = tuple(inductor_meta.get("ordered_arg_specs", ()))
    tensor_arg_specs = tuple(inductor_meta.get("tensor_arg_specs", ()))
    size_arg_specs = tuple(inductor_meta.get("size_arg_specs", ()))
    workspace_arg_specs = tuple(inductor_meta.get("workspace_arg_specs", ()))
    extra_launcher_arg_specs = tuple(inductor_meta.get("extra_launcher_arg_specs", ()))
    grouped_candidate_plan = {
        "variants": {
            f"v{idx}": {"config": config_to_dict(cfg)}
            for idx, cfg in enumerate(variant_configs)
        },
        "variant_order": variant_order,
        "candidate_entries": tuple(candidate_entries),
        "group_to_candidates": tuple(group_to_candidates),
        "policies": policies,
        "runtime_block_arg_count": len(runtime_block_arg_names),
        "runtime_block_append_order": runtime_block_arg_names,
        "group_id_count": group_id_count,
        "reachable_group_ids": tuple(group_representatives["reachable_group_ids"]),
        "unreachable_group_ids": tuple(group_representatives["unreachable_group_ids"]),
        "group_features": tuple(group_features),
        "axis_arg_indices": axis_arg_indices,
        "feature_arg_indices": feature_arg_indices,
        "feature_sources": tuple(
            {
                "name": feature_spec["name"],
                "source": feature_spec["source"],
                "axis_names": tuple(feature_spec["axis_names"]),
            }
            for feature_spec in group_features
        ),
        "benchmark_feature_inputs_by_group": tuple(
            group_representatives["benchmark_feature_inputs_by_group"]
        ),
        "benchmark_axis_values_by_group": tuple(
            group_representatives["benchmark_axis_values_by_group"]
        ),
        "ordered_arg_specs": ordered_arg_specs,
        "tensor_arg_specs": tensor_arg_specs,
        "size_arg_specs": size_arg_specs,
        "workspace_arg_specs": workspace_arg_specs,
        "extra_launcher_arg_specs": extra_launcher_arg_specs,
    }
    inductor_meta["grouped_candidate_plan"] = grouped_candidate_plan
    candidate_count_by_group = tuple(
        (group_id, len(candidates))
        for group_id, candidates in enumerate(grouped_candidate_plan["group_to_candidates"])
        if candidates
    )
    log.info(
        "grouped codegen groups: kernel=%s group_id_count=%s "
        "reachable_group_count=%s total_candidate_count=%s candidate_count_by_group=%s",
        inductor_meta.get("kernel_name", "triton_"),
        group_id_count,
        len(grouped_candidate_plan["reachable_group_ids"]),
        sum(len(candidates) for candidates in grouped_candidate_plan["group_to_candidates"]),
        candidate_count_by_group,
    )
    return variant_configs

def extract_runtime_blocks_from_cfg(
    cfg,
    runtime_block_arg_names: tuple[str, ...],
) -> dict[str, int]:
    cfg_dict = config_to_dict(cfg)
    if isinstance(cfg_dict, dict) and "kwargs" in cfg_dict:
        kwargs = dict(cfg_dict["kwargs"])
    else:
        kwargs = dict(cfg_dict)
    return {
        block_name: int(kwargs[block_name])
        for block_name in runtime_block_arg_names
        if block_name in kwargs
    }

def filter_launcher_def_args(
    fn_arg_names,
    cfg_dict,
    none_args,
    runtime_block_arg_names: tuple[str, ...],
):
    runtime_block_names = set(runtime_block_arg_names)
    if isinstance(cfg_dict, dict) and "kwargs" in cfg_dict:
        cfg_names = set(cfg_dict["kwargs"])
    else:
        cfg_names = set(cfg_dict)
    return [
        name
        for name in fn_arg_names
        if (name not in cfg_names or name in runtime_block_names) and name not in none_args
    ]

def build_candidate_plan(
    configs,
    runtime_block_arg_names: tuple[str, ...],
):
    runtime_block_arg_names = tuple(runtime_block_arg_names)
    variant_configs = []
    variant_key_to_id = {}
    candidate_entries = []

    for idx, full_cfg in enumerate(configs):
        compile_variant = strip_runtime_blocks_from_cfg(
            full_cfg, runtime_block_arg_names
        )
        runtime_blocks = extract_runtime_blocks_from_cfg(
            full_cfg, runtime_block_arg_names
        )
        variant_key = repr(config_to_dict(compile_variant))
        variant_id = variant_key_to_id.get(variant_key)
        if variant_id is None:
            variant_id = f"v{len(variant_configs)}"
            variant_key_to_id[variant_key] = variant_id
            variant_configs.append(compile_variant)
        candidate_entries.append(
            {
                "candidate_id": f"c{idx}",
                "variant_id": variant_id,
                "full_config": config_to_dict(full_cfg),
                "runtime_blocks": tuple(
                    (name, int(runtime_blocks[name]))
                    for name in runtime_block_arg_names
                    if name in runtime_blocks
                ),
            }
        )

    return {
        "variant_order": tuple(f"v{idx}" for idx in range(len(variant_configs))),
        "variants": {
            f"v{idx}": {"config": config_to_dict(cfg)}
            for idx, cfg in enumerate(variant_configs)
        },
        "candidate_entries": tuple(candidate_entries),
        "runtime_block_append_order": runtime_block_arg_names,
    }

def build_grouped_launch_policy(
    group_id: int,
    cfg,
    runtime_block_arg_names: tuple[str, ...],
    group_features,
    primary_group_axis: str,
    primary_feature_index: int,
    axis_env: dict[str, int],
    npu_num_vector_core: int,
) -> dict[str, object]:
    primary_block_name = f"{primary_group_axis.upper()}BLOCK"
    runtime_blocks = extract_runtime_blocks_from_cfg(cfg, runtime_block_arg_names)
    if primary_block_name not in runtime_block_arg_names:
        # Primary is a reduction TILING axis (bucketed via R0BLOCK_SUB per variant),
        # not a grid split axis, so it has no grid block. Grid==1 over it; any grid
        # parallelism comes from the STATIC non-reduction split axes, whose blocks
        # are emitted as static_blocks (no runtime rule for the absent primary
        # block). Covers both the pure scalar reduction (no split axes -> empty
        # static_blocks) and the partial reduction (static split axes present).
        return {
            "group_id": group_id,
            "static_blocks": tuple(
                (block_name, runtime_blocks[block_name])
                for block_name in runtime_block_arg_names
                if block_name in runtime_blocks
            ),
            "runtime_block_rules": (),
            "grid_target": 1,
        }
    static_blocks = []
    prior_programs = 1
    for block_name in runtime_block_arg_names:
        if block_name not in runtime_blocks:
            continue
        axis_name = block_name.removesuffix("BLOCK").lower()
        if axis_name == primary_group_axis:
            continue
        static_block = int(runtime_blocks[block_name])
        static_blocks.append((block_name, static_block))
        if axis_name not in axis_env:
            raise RuntimeError(
                f"benchmark axis env is missing split axis {axis_name}"
            )
        prior_programs *= (
            int(axis_env[axis_name]) + static_block - 1
        ) // static_block

    if primary_block_name not in runtime_blocks:
        raise RuntimeError(
            f"grouped launch policy is missing primary block {primary_block_name}"
        )
    if primary_group_axis not in axis_env:
        raise RuntimeError(
            f"benchmark axis env is missing primary split axis {primary_group_axis}"
        )
    primary_static_block = int(runtime_blocks[primary_block_name])
    if primary_static_block <= 0:
        raise RuntimeError(
            f"primary block {primary_block_name} must be positive, got {primary_static_block}"
        )
    cfg_dict = config_to_dict(cfg)
    if isinstance(cfg_dict, dict) and "kwargs" in cfg_dict:
        cfg_kwargs = cfg_dict["kwargs"]
    else:
        cfg_kwargs = cfg_dict
    primary_subblock_name = f"{primary_block_name}_SUB"
    if primary_subblock_name not in cfg_kwargs:
        raise RuntimeError(
            f"grouped launch policy is missing primary subblock {primary_subblock_name}"
        )
    primary_block_sub = int(cfg_kwargs[primary_subblock_name])
    if primary_block_sub <= 0:
        raise RuntimeError(
            f"primary subblock {primary_subblock_name} must be positive, got {primary_block_sub}"
        )
    if is_open_bucket_group(group_features, primary_feature_index, group_id):
        primary_program_target = max(1, npu_num_vector_core // prior_programs)
    else:
        primary_axis_numel = int(axis_env[primary_group_axis])
        primary_program_target = max(
            1,
            (primary_axis_numel + primary_static_block - 1)
            // primary_static_block,
        )

    primary_feature = group_features[primary_feature_index]
    if isinstance(primary_feature, dict):
        primary_feature_name = primary_feature.get("name")
    else:
        primary_feature_name = getattr(primary_feature, "name", None)
    runtime_rule = [
        ("op", "ceildiv"),
        ("axis_name", primary_group_axis),
        ("block_sub", primary_block_sub),
    ]
    if primary_feature_name in (
        "pointwise",
        "elementwise_numel",
        # Reduction grouping needs this just as much: the primary axis is the
        # only source of grid parallelism, so without it every shape below the
        # representative inherits the representative's grid and each program
        # loops over the representative's rows instead of its own.
        "outer",
        "reduction",
    ):
        runtime_rule.extend(
            (
                ("representative_numel", int(axis_env[primary_group_axis])),
                ("max_grid", max(1, npu_num_vector_core // prior_programs)),
            )
        )

    return {
        "group_id": group_id,
        "static_blocks": tuple(static_blocks),
        "runtime_block_rules": (
            (
                primary_block_name,
                tuple(runtime_rule),
            ),
        ),
        "grid_target": primary_program_target,
    }


def resolve_grouped_runtime_block(
    axis_numel: int,
    expected_grid: int,
    block_sub: int,
    representative_numel: int | None = None,
    max_grid: int | None = None,
) -> int:
    axis_numel = int(axis_numel)
    expected_grid = int(expected_grid)
    block_sub = int(block_sub)
    if expected_grid <= 0:
        raise ValueError(f"expected_grid must be positive, got {expected_grid}")
    if block_sub <= 0:
        raise ValueError(f"block_sub must be positive, got {block_sub}")
    if axis_numel <= 0:
        return 1

    total_subblock_num = (axis_numel + block_sub - 1) // block_sub
    if (
        representative_numel is not None
        and max_grid is not None
        and axis_numel < int(representative_numel)
    ):
        # Smaller shapes may use more programs than the representative while
        # keeping BLOCK aligned to the compile-time BLOCK_SUB.
        max_grid = max(1, int(max_grid))
        program_subblock_num = (
            total_subblock_num + max_grid - 1
        ) // max_grid
        return program_subblock_num * block_sub

    program_subblock_num = (
        total_subblock_num + expected_grid - 1
    ) // expected_grid
    effective_grid = (
        total_subblock_num + program_subblock_num - 1
    ) // program_subblock_num
    return (axis_numel + effective_grid - 1) // effective_grid


def _triton_config_npu_index_legacy(
    size_hints,
    inductor_meta,
    triton_meta=None,
    is_reduction=False,
    is_persistent_reduction=False,
) -> List[Config]:
    num_warps = 1
    num_stages = 2
    configs = []
    split_axis = inductor_meta["split_axis"]
    tiling_axis = inductor_meta["tiling_axis"]
    no_loop_axis = inductor_meta.get("no_loop_axis", [])
    low_dims = inductor_meta["low_dims"]
    split_axis_dtype = inductor_meta["split_axis_dtype"]
    axis_names = inductor_meta["axis_names"]
    dual_reduction = inductor_meta["dual_reduction"]
    input_signature = triton_meta["signature"]
    input_ptr_num = len(list(filter(lambda k: 'ptr' in k, input_signature))) if triton_meta is not None else 0
    npu_kernel_type = NPUKernelType(inductor_meta.get("npu_kernel_type", "simd"))
    size_hints = [size_hints.get(axis_name, 1) for axis_name in axis_names]

    if _use_fasta_autotune(inductor_meta, is_reduction or is_persistent_reduction):
        from .fasta_autotune import FastATileGenerator
        tile_generator = FastATileGenerator(size_hints, axis_names, tiling_axis, no_loop_axis, split_axis, low_dims,
                                            persistent_reduction=is_persistent_reduction,
                                            dtype=split_axis_dtype,
                                            npu_kernel_type=npu_kernel_type,
                                            input_ptr_num=input_ptr_num, dual_reduction=dual_reduction)
        configs = tile_generator.descend_split_tiling()
    else:
        tile_generator = TileGenerator(size_hints, axis_names, tiling_axis, no_loop_axis, split_axis, low_dims,
                                       persistent_reduction=is_persistent_reduction,
                                       dtype=split_axis_dtype,
                                       npu_kernel_type=npu_kernel_type,
                                       input_ptr_num=input_ptr_num, dual_reduction=dual_reduction)
        if npu_kernel_type == NPUKernelType.SIMD_SIMT_MIX:
            tile_generator.set_kernel_type(NPUKernelType.SIMT_ONLY)
            configs.extend(tile_generator.descend_split_tiling())
            tile_generator.set_kernel_type(NPUKernelType.SIMT_TEMPLATE)
            configs.extend(tile_generator.descend_split_tiling())
        else:
            configs = tile_generator.descend_split_tiling()

    if not configs:
        cfg = {}
        for x in split_axis:
            cfg[f"{axis_names[x].upper()}BLOCK"] = size_hints[x]
        for x in tiling_axis:
            cfg[f"{axis_names[x].upper()}BLOCK_SUB"] = size_hints[x]
        if not cfg:
            cfg["dummy"] = 1
        tmp = Config(cfg, num_warps=num_warps, num_stages=num_stages)
        configs.append(tmp)

    for cfg in configs:
        split_blocks = [None for x in split_axis]
        for i, axis in enumerate(split_axis):
            name = axis_names[axis]
            block_name = f"{name.upper()}BLOCK"
            split_blocks[i] = cfg.kwargs[block_name]
        cfg.kwargs["split_axis"] = tuple(split_axis)
        cfg.kwargs["split_blocks"] = tuple(split_blocks)

    _remap_fallback_block_subs(configs, inductor_meta)

    set_reduction_runtime_blocks_to_numel(configs, split_axis, axis_names, size_hints,
                                          inductor_meta.get("runtime_block_arg_names", ()))

    logging.debug("[%s], generate candidate tiling count: [%s]",
                  inductor_meta["kernel_name"],
                  len(configs))

    # if fast run, we prune the configs to the last max_num configs
    configs = brutal_prune_tiling_configs_if_fast_run(configs, inductor_meta)
    return configs

def _remap_fallback_block_subs(configs, inductor_meta):
    if inductor_meta.get("requires_no_linear_block_remap") is not True:
        return
    for tiling_cfg in configs:
        for name, value in list(tiling_cfg.kwargs.items()):
            if isinstance(name, str) and name.endswith("_SUB"):
                tiling_cfg.kwargs[name.removesuffix("_SUB")] = value
                tiling_cfg.kwargs.pop(name)


def strip_runtime_blocks_from_cfg(
    cfg: Config,
    runtime_block_arg_names: tuple[str, ...],
) -> Config:
    cfg_dict = config_to_dict(cfg)
    if isinstance(cfg_dict, dict) and "kwargs" in cfg_dict:
        normalized = copy.deepcopy(cfg_dict["kwargs"])
        for key in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
            if key in cfg_dict:
                normalized[key] = cfg_dict[key]
    else:
        normalized = copy.deepcopy(cfg_dict)
    for name in runtime_block_arg_names:
        normalized.pop(name, None)
    if runtime_block_arg_names:
        # legacy tiling configs mirror runtime BLOCK values in split_blocks
        normalized.pop("split_blocks", None)
    return config_from_dict(normalized)

def pointwise(
    size_hints,
    triton_meta,
    tile_hint=None,
    filename=None,
    min_elem_per_thread=0,
    inductor_meta=None,
):
    inductor_meta = {} if inductor_meta is None else inductor_meta
    configs = triton_config_npu_index(size_hints, inductor_meta, triton_meta)

    return cached_autotune(
        size_hints,
        [*configs],
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=HeuristicType.POINTWISE,
        filename=filename,
    )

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
    if triton_meta is None:
        raise RuntimeError("assert triton_meta is not None")

    configs = triton_config_npu_index(
        size_hints,
        inductor_meta=inductor_meta,
        triton_meta=triton_meta,
        is_reduction=True,
    )

    return cached_autotune(
        size_hints,
        [
            *configs,
        ],
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        filename=filename,
        heuristic_type=HeuristicType.REDUCTION,
    )

def persistent_reduction(
    size_hints,
    reduction_hint=False,
    triton_meta=None,
    filename=None,
    inductor_meta=None,
):
    inductor_meta = {} if inductor_meta is None else inductor_meta
    inductor_meta["reduction_hint"] = reduction_hint

    configs = triton_config_npu_index(
        size_hints,
        inductor_meta=inductor_meta,
        is_reduction=True,
        triton_meta=triton_meta,
        is_persistent_reduction=True,
    )

    return cached_autotune(
        size_hints,
        configs,
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        filename=filename,
        heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
    )


def template(
    num_stages,
    num_warps,
    triton_meta,
    num_consumer_groups=0,
    num_buffers_warp_spec=0,
    filename=None,
    inductor_meta=None,
    **kwargs,
):
    """
    Compile a triton template
    """
    # Prepare the base configuration
    config_args = {
        "num_stages": num_stages,
        "num_warps": num_warps,
    }

    return cached_autotune(
        None,
        [triton.Config({}, **config_args)],
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=HeuristicType.TEMPLATE,
        filename=filename,
    )


def foreach(size_hints, triton_meta, num_warps, filename=None, inductor_meta=None):
    """
    Compile a triton foreach kernel
    """
    inductor_meta = {} if inductor_meta is None else inductor_meta

    configs = triton_config_npu_index(
        size_hints,
        inductor_meta=inductor_meta,
        is_reduction=True,
        triton_meta=triton_meta,
        is_persistent_reduction=True,
    )

    return cached_autotune(
        size_hints,
        configs,
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=HeuristicType.TEMPLATE,
        filename=filename,
    )

def _measure_prerun_ms(kernel_call_fn):
    start_event = torch.npu.Event(enable_timing=True)
    end_event = torch.npu.Event(enable_timing=True)
    start_event.record()
    kernel_call_fn()
    end_event.record()
    torch.npu.synchronize()
    return start_event.elapsed_time(end_event)

def _ub_overflow_failures(configs, exceptions):
    """Return compiler feedback only when every variant failed with UB overflow."""
    failures = []
    for cfg, error in zip(configs, exceptions):
        match = re.search(
            r"ub overflow.*?requires (\d+) bits while (\d+) bits available",
            str(error), re.IGNORECASE,
        )
        if match is None:
            return ()
        required, available = map(int, match.groups())
        if not required > available > 0:
            return ()
        failures.append((cfg, required, available))
    return tuple(failures)


def _select_prerun_top_candidates(
    prerun_timings,
    min_k=10,
    max_k=200,
    max_total_ms=50.0,
):
    if not prerun_timings:
        return []

    ranked = sorted(prerun_timings, key=lambda item: item[1])
    tunner_min_k = min(min_k, len(ranked))

    selected = {candidate_id for candidate_id, _ in ranked[:tunner_min_k]}
    total_ms = sum(time_cost for _, time_cost in ranked[:tunner_min_k])

    for candidate_id, cost_ms in ranked[tunner_min_k:]:
        if len(selected) >= max_k or total_ms >= max_total_ms:
            break
        selected.add(candidate_id)
        total_ms += cost_ms

    return selected
