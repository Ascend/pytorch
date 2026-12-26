import logging
import os

log = logging.getLogger(__name__)

ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
from torch._inductor.async_compile import AsyncCompile


def _configure_dvm_compile_threads():
    if os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default") == "dvm":
        import torch

        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        torch._inductor.config.compile_threads = 1


_configure_dvm_compile_threads()
if os.environ.get("TORCH_WARM_POOL", "1") == "1":
    AsyncCompile.warm_pool()
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD

from torch_npu.utils._dynamo import (
    _dynamo_register_interface_for_device,
    _inject_inductor_npu_backend_config,
    _register_inductor_fxrt_config,
)
from .utils import patch_cse_rand_ops, patch_device_supports_tma, patch_is_gpu
# All backends need npu/cpu/mps device_op_overrides.
from .codegen.common import register_device_op_overrides_npu
from torch_npu._compat.inductor import (
    patch_cache_base_get_system,
    patch_codegen_with_cpp_wrapper,
    patch_create_device_properties,
    patch_device_to_aten,
    patch_inductor_has_triton_bindings,
)
from ._npu_meta_registration import npu_patch_meta
from .shape_handling import NPUShapeHandling, patch_shape_handling
from .lowering_common import run_once
# 顶层 patch：所有 inductor backend（triton / mlir / dvm / ascendc）都需要的 NPU 设备级patch，
# 与 codegen 后端选择无关，在任何 backend loader 之前无条件执行
npu_patch_meta()
_dynamo_register_interface_for_device()
register_device_op_overrides_npu()
patch_cse_rand_ops()

@run_once
def _apply_common_patches():
    # triton / mlir 后端共用的 patch
    from .triton_compat import patch_triton_extension_cxx_standard

    patch_triton_extension_cxx_standard()
    _warm_triton_npu_utils_cache()
    patch_inductor_has_triton_bindings()
    patch_is_gpu()
    patch_device_supports_tma()
    patch_codegen_with_cpp_wrapper()
    patch_cache_base_get_system()


def _warm_triton_npu_utils_cache():
    """Build triton-ascend's ``npu_utils`` host extension now, with C++20.

    ``patch_triton_extension_cxx_standard()`` above makes the builder emit
    ``-std=c++20``; building right away puts ``npu_utils.so`` into Triton's
    on-disk cache.  The Inductor compile sidecar is a separate process (spawned
    with ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``) that never loads a backend, so the
    monkey-patch cannot reach it -- but it reads this cache, so it finds a ready
    ``.so`` and never invokes a compiler.  Without this the sidecar builds with
    triton-ascend's hard-coded ``-std=c++17``, which fails against torch >= 2.15's
    C++20-only ATen headers and kills the sidecar (every later compile in that
    process then fails with "Attempting to use a closed pool").

    Best effort: a read-only cache or a missing compiler just leaves it cold.
    """
    try:
        from triton.backends.ascend import driver
    except ImportError:
        return
    try:
        # NPUUtils is a singleton; get_so_path() builds on a cache miss and only
        # returns the path on a hit.  No NPU context is required to compile.
        driver.NPUUtils().get_so_path()
    except Exception:
        pass

def _get_backend() -> str:
    return os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default")

def _load_ascendc_backend():
    # Formerly applied per compile by the wrapper scope; now applied as part
    # of backend activation.
    from .deterministic_cache import patch_npu_deterministic_level_cache_keys

    patch_npu_deterministic_level_cache_keys()
    from . import ascendc


def _apply_common_npu_triton_patches():
    """Apply NPU Triton patches shared by the Triton and DVM backends."""
    from .autotune_process import patch_tuning_process
    from .runtime import (
        patch_load_cached_autotuning,
        patch_triton_config_to_hashable,
        patch_triton_heuristics_cached_autotune,
    )
    from .select_algorithm import patch_algorithm_selector

    patch_triton_config_to_hashable()
    patch_triton_heuristics_cached_autotune()
    patch_create_device_properties()
    patch_load_cached_autotuning()
    patch_algorithm_selector()
    patch_tuning_process()


def _load_mlir_backend():
    import warnings

    warnings.warn(
        "npu_backend='mlir' is deprecated and will be removed in a future version. "
        "Please switch to other npu_backend.",
        FutureWarning,
    )
    log.info("Running MLIR backend")
    _apply_common_patches()
    try:
        import torch_mlir
        from torch_mlir import ir
    except ImportError as e:
        raise ImportError("torch_mlir is not installed, install it first.") from e
    from .ascend_npu_ir.ascend_npu_ir.npu import torch_mlir_patch
    from .lowering_patch import apply_mlir_inductor_patch
    from .ascend_npu_ir.ascend_npu_ir.npu.npu_inductor_plugin import (
        register_mlir_codegen_backend,
    )
    apply_mlir_inductor_patch()
    register_mlir_codegen_backend()


def _load_dvm_backend():
    log.info("Running DVM backend")
    _apply_common_patches()
    import torch
    import torch_npu.utils._dynamo

    # DVM kernels and the Triton templates delegated by this backend share
    # process-local lowering, autotuning, and runtime state.  Keep compilation
    # in the main process so the hybrid path observes one consistent state.
    _configure_dvm_compile_threads()

    from .dvm.initialization import _initialize_dvm

    _initialize_dvm()
    from .dvm import mlir_fusion

    # Imports are cached across backend switches; publish the DVM codegen and its
    # cache UUID on every activation, not only on the first module import.
    mlir_fusion.register_dvm_codegen_backend()
    has_triton = torch_npu.utils._dynamo.has_triton()
    if has_triton:
        from torch.nn.attention import flex_attention

        from .kernel import (
            _register_npu_inductor_flex_attention,
            _validate_device,
            patch_flex_attention,
        )

        # Use the existing NPU Triton FlexAttention templates under the DVM
        # backend.  The MLIR wrapper does not yet implement the mask-out
        # task-list dispatcher; the lowering detects DVM and keeps the fused
        # mask-in template path automatically.
        patch_flex_attention()
        flex_attention._validate_device = _validate_device

        _apply_common_npu_triton_patches()
        _register_npu_inductor_flex_attention()

def _load_triton_backend():
    _apply_common_patches()

    import torch
    import torch_npu.utils._dynamo
    torch._inductor.runtime.benchmarking.GPU_BENCHMARK_DEVICE_TYPES = ("cuda", "xpu", "mtia", "npu")
    has_triton = torch_npu.utils._dynamo.has_triton()
    if not has_triton:
        import warnings
        warnings.warn("triton-ascend is not installed. Please install it first.")
        return
    import logging
    log = logging.getLogger(__name__)

    from torch._dynamo.device_interface import get_interface_for_device
    from torch._inductor import lowering as inductor_lowering
    from torch.nn.attention import flex_attention

    from . import config as npu_config
    from .async_compile import patch_async_compile
    from .codecache import (
        patch_aot_kernel_objects_collector,
        patch_aoti_load_package_persistent,
        patch_get_cpp_wrapper_header,
    )
    from .choices import patch_inductor_choices
    from .export import patch_aot_load
    from .codegen._sizevars import patch_simplify
    from .codegen.ir import patch_fixed_indexer
    from .codegen.triton import patch_triton_get_block_shape
    from .decomposition import _register_triton_decompositions
    from .fx_passes import patch_pattern_mm_plus_mm, register_fav3_partition_pass
    from .fx_passes.graph_match_pass import (
        post_grad_custom_pass_fuc,
        pre_grad_custom_pass_fuc,
    )
    from .fx_passes.joint_graph import patch_constant_fold_uniform_value
    from .experimental.python_wrapper_fast_launch.patch import patch_fast_launch
    from .ir import patch_num_splits
    from .kernel import (
        _register_npu_inductor_addmm,
        _register_npu_inductor_bmm,
        _register_npu_inductor_flex_attention,
        _register_npu_inductor_grouped_mm,
        _register_npu_inductor_mm,
        _register_npu_inductor_multi_slice_concat,
        patch_flex_attention,
    )
    from .lowering import make_reduction
    from .runtime import (
        patch_load_cached_autotuning,
        patch_triton_heuristics_cached_autotune,
    )
    from .scheduler import patch_scheduler
    from .npu_template_fx import patch_npu_template_fx
    from .select_algorithm import patch_algorithm_selector

    from .graph import patch_count_bytes, patch_propagate_mutation
    from .autotune_process import patch_tuning_process

    patch_propagate_mutation()
    patch_flex_attention()

    def _patch_flex_attention_singleton_sort():
        original = getattr(flex_attention, "_dense_to_ordered", None)
        if original is None or getattr(original, "_torch_npu_singleton_sort_patch", False):
            return

        def _dense_to_ordered_npu_safe(dense_mask):
            if dense_mask.ndim > 0 and dense_mask.size(-1) == 1:
                dense_mask = dense_mask.to(dtype=torch.int32)
                # Reduce with an explicit int32 accumulator so the result keeps
                # upstream's (int32, int32) return contract: an int32 input's
                # default sum promotes to int64, and re-casting afterwards via
                # ``.to(torch.int32, memory_format=torch.contiguous_format)`` is
                # what tripped GuardOnDataDependentSymNode on unbacked shapes.
                # Choosing the accumulator dtype here avoids both problems.
                num_blocks_in_row = dense_mask.sum(dim=-1, dtype=torch.int32)
                # ``zeros_like`` with an explicit contiguous memory_format builds
                # a fresh dense buffer, so col_indices stays contiguous even
                # when dense_mask arrives as a non-contiguous view.
                col_indices = torch.zeros_like(
                    dense_mask, dtype=torch.int32, memory_format=torch.contiguous_format
                )
                return num_blocks_in_row, col_indices
            return original(dense_mask)

        _dense_to_ordered_npu_safe._torch_npu_singleton_sort_patch = True
        flex_attention._dense_to_ordered = _dense_to_ordered_npu_safe

    _patch_flex_attention_singleton_sort()

    def _inductor_register_backend_for_device():
        from .codegen.cpp_wrapper_npu import CppWrapperNpu
        from .codegen.npu_combined_scheduling import NPUCombinedScheduling
        from .codegen.wrapper import NPUPythonWrapperCodeGen

        from .compile_options import register_npu_backend

        register_npu_backend(
            NPUCombinedScheduling, NPUPythonWrapperCodeGen, CppWrapperNpu
        )

    _inductor_register_backend_for_device()

    get_interface_for_device("npu")

    inductor_lowering.make_reduction = make_reduction

    patch_get_cpp_wrapper_header()
    patch_aot_load()
    from torch_npu._compat.inductor import patch_npu_cpp_device_options
    patch_npu_cpp_device_options()
    patch_constant_fold_uniform_value()
    _apply_common_npu_triton_patches()
    if npu_config.dump_fx_graph:
        from .codegen.ir_fx import _patch_npu_inductor_ir

        _patch_npu_inductor_ir()

    from .lowering import (
        LOWERING_OVERRIDE_OP,
        _enable_full_lowering_fallback,
        _register_npu_inductor_fallbacks,
    )
    from .lowering_patch import install_device_lowering_dispatch

    _register_triton_decompositions()

    if npu_config.enable_full_lowering_fallback.strip() == "allfallback":
        _enable_full_lowering_fallback()
    else:
        _register_npu_inductor_fallbacks()
        _register_npu_inductor_mm()
        _register_npu_inductor_addmm()
        _register_npu_inductor_bmm()
        from .kernel.index_reshape_index import (
            _register_npu_inductor_index_reshape_index,
        )

        # These lowerings back operators that only exist on Ascend950, and the
        # passes that emit them are registered there only; see
        # ASCEND950_ONLY_PASSES in register_custom_pass.
        if npu_config.is_ascend950:
            _register_npu_inductor_grouped_mm()
            _register_npu_inductor_multi_slice_concat()
            _register_npu_inductor_index_reshape_index()

    _register_npu_inductor_flex_attention()
    install_device_lowering_dispatch(LOWERING_OVERRIDE_OP)

    patch_pattern_mm_plus_mm()
    patch_inductor_choices()
    patch_algorithm_selector()
    patch_async_compile()
    patch_aot_kernel_objects_collector()
    patch_aoti_load_package_persistent()
    patch_scheduler()
    patch_npu_template_fx()
    patch_simplify()
    patch_num_splits()
    patch_fixed_indexer()
    patch_triton_get_block_shape()

    patch_fast_launch()
    pre_grad_custom_pass_fuc()
    post_grad_custom_pass_fuc()
    register_fav3_partition_pass()
    if os.environ.get("ENABLE_PARALLEL_SCHEDULER", "false").lower() == "true":
        from .fx_passes.parallel_scheduler_pass import parallel_scheduler

        parallel_scheduler()

    patch_count_bytes()

    torch._inductor.config.comprehensive_padding = False
    torch._inductor.config.layout_optimization = False

    _fasta_autotune = os.environ.get("FASTAUTOTUNE", "0") == "1"
    _fasta_autotune_method = os.getenv("AUTOTUNE_METHOD", "Expert")
    if _fasta_autotune:
        if os.environ.get("ENABLE_PRINT_UB_BITS", "0") == "0":
            log.warning(
                "Please set ENABLE_PRINT_UB_BITS to 1. Fasta autotune need to know real ub usage."
            )
            os.environ["ENABLE_PRINT_UB_BITS"] = "1"

        if (
            _fasta_autotune_method == "SampleStack"
            and torch._inductor.config.compile_threads != 1
        ):
            log.warning(
                "fasta SampleStack method is not temporarily compatible with multi-process compile, "
                "fasta_autotune set TORCHINDUCTOR_COMPILE_THREADS "
                "from %s to 1.",
                torch._inductor.config.compile_threads,
            )
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            torch._inductor.config.compile_threads = 1

def _load_triton_experimental_backend():
    # Physically-isolated experimental Triton backend (own codegen + heuristics).
    # Its activation is deferred behind triton_experimental._activate() so importing
    # the subpackage (e.g. when a generated kernel imports its npu_triton_heuristics)
    # does not re-register the backend or re-apply monkeypatches.
    _apply_common_patches()
    import torch
    import torch_npu.utils._dynamo

    has_triton = torch_npu.utils._dynamo.has_triton()
    if not has_triton:
        import warnings
        warnings.warn("triton-ascend is not installed. Please install it first.")
        return
    # Decomposition / dispatcher overrides live in the shared
    # decomposition.py alongside the other backends' registrars; call it directly
    # (mirrors _load_triton_backend -> _register_triton_decompositions). Must run
    # after restore_inductor_baseline() (done by _load_backend before this loader)
    # and can precede _activate(): is_a5() only queries soc version, and decomp
    # registration is independent of backend/codegen registration order.
    from .decomposition import _register_triton_experimental_decompositions
    _register_triton_experimental_decompositions()
    from .triton_experimental import _activate
    _activate()

_BACKEND_LOADERS = {
    "mlir": _load_mlir_backend,
    "dvm": _load_dvm_backend,
    "ascendc": _load_ascendc_backend,
    "default": _load_triton_backend,
    "triton_experimental": _load_triton_experimental_backend,
}

def _apply_npu_cpp_march_default() -> None:
    """Default `config.cpp.march` to "" on NPU unless the user set it.

    Inductor's C++ wrapper is host-side control code. Ascend deployments mix
    host CPU models and GCC toolchains, where `-march=native` /
    `-march=armv8.x-a+...` can fail on older cross toolchains or break shared
    compile caches across heterogeneous nodes. `config.cpp.march` is
    PyTorch's official switch for the architecture flag (env
    `TORCHINDUCTOR_CPP_MARCH`); an explicit user value always wins.
    """
    from torch._inductor import config

    if config.cpp.march is None:
        config.cpp.march = ""


def _load_backend():
    from ..utils._dynamo import _InductorNpuRegistry, has_triton
    from .lowering_patch import restore_inductor_baseline

    backend = _get_backend()
    # Idempotency guard (#5681): if we've already loaded this backend,
    # re-entering would re-run the per-backend decomposition
    # registrars and hit `RuntimeError: duplicate registrations` in
    # torch._decomp._add_op_to_registry. Backend *switches* still
    # work because the new backend value differs from the cached one.
    if _InductorNpuRegistry._loaded_backend == backend:
        return

    # Reset Inductor globals before each backend switch (mlir <-> triton in one process).
    restore_inductor_baseline()
    _apply_npu_cpp_march_default()
    # All backends need the NPU ATen device mapping on torch < 2.15.
    patch_device_to_aten()

    loader = _BACKEND_LOADERS.get(backend, _load_triton_backend)
    loader()
    if (
        backend == "triton_experimental"
        or _InductorNpuRegistry._loaded_backend == "triton_experimental"
    ) and has_triton():
        from .runtime.triton_heuristics import _patch_triton_compile_result_metadata

        _patch_triton_compile_result_metadata(enabled=backend == "triton_experimental")
    from .fx_passes.overlap_scheduling import patch_overlap_scheduling

    patch_overlap_scheduling()
    # The c10d wait pass is only needed where collectives stay in the TE
    # lowering fallback list (make_fallback); triton/dvm route them through
    # upstream comm_lowering which already models the async wait.
    if backend == "triton_experimental":
        from .fx_passes.c10d_wait import patch_c10d_wait_pass

        patch_c10d_wait_pass()
    # Invalidate cached decompositions after loading the selected backend.
    from torch._inductor.decomposition import fast_random_decomps
    fast_random_decomps.cache_clear()
    _InductorNpuRegistry._loaded_backend = backend
    # Record the just-loaded backend's fallbacks as the lowering-snapshot
    # baseline (review rmch): the snapshot must only carry the DYNAMIC
    # force_fallback delta -- the worker loads torch_npu._inductor itself on
    # torch >= 2.15, and shipping the baseline would make each job's
    # ExitStack restore unwind the persistent worker's own lowering table.
    from .fx_compile_context import note_backend_baseline_fallbacks

    note_backend_baseline_fallbacks()

_load_backend()
_inject_inductor_npu_backend_config()
_register_inductor_fxrt_config()

# Compile-subprocess wire guards (RFC #6082).  The parent-side patches
# live in fx_compile_context, the module that owns the versioned NPU
# compile-context model:
#   * patch_wire_config()       -> strips parent-consumed keys and
#                                  torch_npu-only post-grad pass names from
#                                  the outbound _WireProtocolInput config;
#                                  the portable dump that feeds the
#                                  FX-graph-cache hash stays intact.
#   * patch_lowering_snapshot() -> keeps the _LoweringSerializer fallback
#                                  snapshot OpOverload-only; HOP fallback
#                                  choices stay process-local.
#   * patch_fav3_bypass()       -> routes graphs that actually carry fav3
#                                  targets back to the in-process compile;
#                                  the worker cannot re-register the
#                                  torch_npu-only partition pass.
# All three are parent-side only: the compile worker never imports
# torch_npu._inductor.
from torch_npu._inductor.fx_compile_context import install_compile_subprocess_guards

# The wire strip installs first and gates the remaining guards (see
# install_compile_subprocess_guards): a torch build without the subprocess
# protocol degrades the whole guard family with one warning instead of
# leaving a fav3 bypass armed without its strip.
install_compile_subprocess_guards()
