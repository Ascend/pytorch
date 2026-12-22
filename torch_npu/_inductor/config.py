import functools
import logging
import os  # noqa: C101
import re
import sys

import torch
import torch._inductor.config as inductor_config
import torch_npu

from .utils import classproperty
from .codegen.triton_utils import NPUKernelType

# init inductor log
def _init_inductor_log():
    log_level_env = os.getenv("INDUCTOR_ASCEND_LOG_LEVEL", "WARNING").upper()
    log_level_mapping = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    log_level = log_level_mapping.get(log_level_env, logging.INFO)
    logging.basicConfig(level=log_level, format="%(asctime)s - %(levelname)s - %(message)s")
    return logging.getLogger(__name__)

log = _init_inductor_log()


Ascend910B1 = 220
Ascend310B1 = 240
Ascend910_9391 = 250
Ascend950 = 260
# Direct C-level soc query: it is a driver-read-only lookup needing no device
# context (verified to return the same value from an uninitialized process and
# from a forked child of an initialized one).  get_soc_version()'s
# _lazy_init() would initialize the device at import time and kill Inductor
# forked compile workers ("Cannot re-initialize NPU in forked subprocess");
# the public API itself is left untouched.
is_ascend950 = torch_npu._C._npu_get_soc_version() >= Ascend950

ub_size = 192 * 1024
if is_ascend950:
    ub_size = 256 * 1024


def _obtain_and_limit_cube_vector_core_num():
    # by default, obtain cube and vector core num from device properties
    device = torch.npu.current_device()
    prop = torch.npu.get_device_properties(device)
    cube_core_num, vector_core_num = prop.cube_core_num, prop.vector_core_num
    vector_cube_ratio = vector_core_num // cube_core_num
    log.info(
        "[_obtain_and_limit_cube_vector_core_num] obtain from device properties, "
        "cube_core_num=%s, vector_core_num=%s",
        cube_core_num, vector_core_num,
    )

    # obtain cube and vector core num from env (if env is set)
    npu_device_limit = os.environ.get("NPU_DEVICE_LIMIT", "")
    orig_npu_device_limit = npu_device_limit
    if npu_device_limit.strip():
        parts = [p.strip() for p in npu_device_limit.split(",") if p.strip()]
        if len(parts) != 2:
            log.error(
                "NPU_DEVICE_LIMIT=%r, which has invalid format:, "
                "It should be like '14,28' (cube_core_num,vector_core_num)",
                orig_npu_device_limit,
            )
            sys.exit(1)
        else:
            cube_str, vector_str = parts
            try:
                parsed_cube = int(cube_str)
                parsed_vector = int(vector_str)
            except ValueError:
                log.exception(
                    "NPU_DEVICE_LIMIT=%r, which has invalid value, "
                    "Both cube_core_num and vector_core_num must be integers.",
                    orig_npu_device_limit,
                )
                sys.exit(1)
            else:
                if parsed_cube <= 0 or parsed_vector <= 0:
                    log.error(
                        "NPU_DEVICE_LIMIT=%r, which has non-positive value, "
                        "Both cube_core_num and vector_core_num must be positive value.",
                        orig_npu_device_limit,
                    )
                    sys.exit(1)
                if parsed_cube > cube_core_num or parsed_vector > vector_core_num:
                    log.error(
                        "NPU_DEVICE_LIMIT=%r, both cube_core_num and vector_core_num must "
                        "be less than or equal to device properties (%s, %s).",
                        orig_npu_device_limit, cube_core_num, vector_core_num,
                    )
                    sys.exit(1)
                if parsed_vector != parsed_cube * vector_cube_ratio:
                    log.error(
                        "NPU_DEVICE_LIMIT=%r, vector_core_num should be cube_core_num * %s",
                        orig_npu_device_limit, vector_cube_ratio,
                    )
                    sys.exit(1)

                cube_core_num = parsed_cube
                vector_core_num = parsed_vector
                log.info(
                    "[_obtain_and_limit_cube_vector_core_num] NPU_DEVICE_LIMIT from env: "
                    "cube_core_num=%s, vector_core_num=%s.",
                    cube_core_num, vector_core_num,
                )

    log.info(
        "[_obtain_and_limit_cube_vector_core_num] finished, "
        "cube_core_num=%s, vector_core_num=%s",
        cube_core_num, vector_core_num,
    )
    return prop, cube_core_num, vector_core_num

# Core-count queries are resolved lazily: evaluating them at import time
# initializes NPU (current_device/get_device_properties -> _lazy_init),
# which kills every >=2-kernel compilation inside Inductor forked compile
# workers ("Cannot re-initialize NPU in forked subprocess").  All
# cross-module consumers access these as module attributes, so PEP 562
# module __getattr__ keeps the lazy contract.
@functools.lru_cache(maxsize=1)
def _get_core_nums():
    return _obtain_and_limit_cube_vector_core_num()


def __getattr__(name):
    if name in ("prop", "num_cube_core", "num_vector_core"):
        prop, cube, vec = _get_core_nums()
        return {"prop": prop, "num_cube_core": cube, "num_vector_core": vec}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


combo_kernel_max_waves = 8

# Change the NPU default without overriding an explicit Inductor setting.
inductor_config._config["combo_kernel_per_subkernel_blocks"].default = True


def _obtain_precompile_thread_num() -> int:
    """
    in torch/inductor/config.py, compile_threads is introduced with default value or
    by env TORCHINDUCTOR_COMPILE_THREADS; here, we obtain precompile_thread_num
    via default_value or env TORCHNPU_PRECOMPILE_THREADS.
    """
    # by default, inductor_config.compile_threads = 32 in torch/inductor/config.py
    precompile_thread_num = os.cpu_count() // max(inductor_config.compile_threads, 2)
    # by default, we set maximum of precompile_thread_num = 32
    precompile_thread_num = max(precompile_thread_num, 32)

    thread_num_str = os.environ.get("TORCHNPU_PRECOMPILE_THREADS", "")
    if thread_num_str.strip():
        try:
            precompile_thread_num = int(thread_num_str.strip())
        except ValueError as e:
            log.exception(
                "TORCHNPU_PRECOMPILE_THREADS=%s with wrong value", thread_num_str
            )
            sys.exit(1)

    log.info(
        "for torch/inductor, compile_threads=%s; "
        "for torch_npu/inductor, precompile_thread_num=%s",
        inductor_config.compile_threads, precompile_thread_num,
    )
    return precompile_thread_num

precompile_thread_num = _obtain_precompile_thread_num()


# By default, native Torch/inductor set 'inplace_buffers = True', while it will disable NPU-IR's multi-buffer.
# Here, we add this env variable as a switch to decide whether or not to reuse a kernel input as its output.
enable_inplace_buffers = os.environ.get("ENABLE_INPLACE_BUFFERS", "1").lower() in (
    "1",
    "true",
    "yes",
)
if not enable_inplace_buffers:
    inductor_config.inplace_buffers = False

inductor_config.triton.coalesce_tiling_analysis = False
inductor_config.triton.mix_order_reduction = False
inductor_config.loop_reindexing_after_fusion = False

# cat lowering decision chain (see lowering.py). Torch core has no fallback
# knob and defaults max_pointwise_cat_inputs to 8, so both NPU-side values live
# here instead of torch/_inductor/config.py.
# Segments above this skip the decision chain and go straight to ATen.
max_cat_fallback_inputs = 20
# pointwise_cat inlines every segment into a single kernel; past 4 segments the
# per-element segment dispatch costs more than the saved intermediate write.
max_pointwise_cat_inputs = 4


def _read_env_bool(name: str, default: str = "False") -> bool:
    value = os.environ.get(name, default)
    return value.strip().lower() in ("1", "true", "yes", "on")


# Enable the SIMT Welford lowering for variance and layer normalization.
# Keep it disabled by default while the new path is being rolled out.
enable_welford = os.getenv("TORCHINDUCTOR_ENABLE_WELFORD", "0") == "1"

# Base reduction size limit for A5 INNER/DEFAULT persistent kernels and LayerNorm.
a5_persistent_reduction_threshold = 4096

# Enable native LayerNorm for large static reductions, unbacked shapes and the
# known width-512 / transpose-chain width-640 cases on A5 with Welford enabled.
enable_layernorm_v4 = _read_env_bool("TORCHINDUCTOR_ENABLE_LAYERNORM_V4", "1")

# Reuse the pre-reduction compute inside the post-reduction epilogue of
# full-static Welford kernels.  When the whole reduction extent fits one
# static SIMD tile there is no reduction loop, so the epilogue is emitted in
# the same loop iteration scope as the pre-reduction code and can reference
# the already-computed producer chain (e.g. an inlined producer LayerNorm)
# instead of replaying it operator by operator.  Set to False to restore the
# replay behaviour.
enable_welford_post_reduction_reuse = True

# Welford variance algorithm switch. The two-pass algorithm computes the mean
# first and then sums squared deviations, which removes the cancellation of
# sum(x**2) - sum(x)**2/N when mean**2 >> var, so it is the default. The legacy
# raw-moment algorithm keeps that closed form and needs fewer elementwise ops,
# and can still be selected with TORCHINDUCTOR_ASCEND_WELFORD_TWO_PASS=0.
enable_welford_two_pass = _read_env_bool("TORCHINDUCTOR_ASCEND_WELFORD_TWO_PASS", "1")


class catlass:
    # Whether to enable debug info, e.g., line number
    enable_debug_info: bool = False

    @classproperty
    def catlass_dir(self) -> str:
        return os.environ.get(
            "TORCHINDUCTOR_NPU_CATLASS_DIR",
            os.path.abspath(
                os.path.join(os.path.dirname(torch.__file__), "../third_party/catlass")
            ),
        )

    # Configures the maximum number of CATLASS configs to profile in max_autotune.
    # By default it's None, so that all CATLASS configs are tuned.
    # This is mainly used to reduce test time in CI.
    catlass_max_profiling_configs: int | None = None

    catlass_backend_min_gemm_size: int = 1

    # Whether to ignore GEMM template for standard matmul
    catlass_ignore_gemm_in_standard_mm: bool = True

    catlass_epilogue_fusion_enable = (
        os.environ.get("CATLASS_EPILOGUE_FUSION", "0") == "1"
    )

    catlass_bench_use_profiling: bool = (
        os.environ.get("TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING", "0")
        == "1"
    )

    # Note: This function is not implemented yet.
    # enable generation of inline standalone runner in CATLASS CPP generated code
    # which allows to compile the generated code into a standalone executable.
    generate_test_runner: bool = (
        os.environ.get("INDUCTOR_NPU_BACKEND_GENERATE_TEST_RUNNER_CODE", "0") == "1"
    )

    catlass_enabled_ops: str = os.environ.get(
        "TORCHINDUCTOR_CATLASS_ENABLED_OPS", "mm,addmm,bmm"
    )


class _npugraph_trees:
    def __init__(self):
        # skip cpu node check, eg: npu_fusion_attention_v3
        self._disable_cpu_input_check = False

    @property
    def disable_cpu_input_check(self):
        return self._disable_cpu_input_check

    @disable_cpu_input_check.setter
    def disable_cpu_input_check(self, value):
        self._disable_cpu_input_check = bool(value)
        # When disable_cpu_input_check is True, set slow_path_cudagraph_asserts to True to skip the CPU check.
        if value:
            torch._inductor.config.triton.slow_path_cudagraph_asserts = False


npugraph_trees = _npugraph_trees()

# NPU_INDUCTOR_FALLBACK_ALL=1 forces ops entering the NPU inductor lowering
# path to register fallback lowerings, so optimized/fused lowerings are not
# used. User-defined Triton kernel wrappers are still allowed to keep
# handwritten kernels runnable.
enable_full_lowering_fallback = os.environ.get("NPU_INDUCTOR_FALLBACK_LIST", "")
traced_fx_graph_cache = os.environ.get("INDUCTOR_ASCEND_FX_GRAPH_CACHE", None)
check_accuracy = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY", False)
auto_fallback = os.environ.get("INDUCTOR_ASCEND_AUTO_FALLBACK", True)
fallback_warning = os.environ.get("INDUCTOR_ASCEND_FALLBACK_WARNING", False)

# Trace fx graph when lowering and dump.
dump_fx_graph = os.environ.get("INDUCTOR_ASCEND_DUMP_FX_GRAPH", False) or check_accuracy

# Internal accuracy-tool flag (not an env option, defaults to False). Set to
# True around the tool's own internal timing (fusion decisions via
# benchmark_fused_nodes, autotune candidate benchmarking); the debug dispatch
# in runtime/triton_heuristics.py run() reads it at the dispatch point so
# timed calls neither dump nor compare. Real forwards are unaffected, and no
# reader exists when the tool is off.
suspend_check_accuracy = False


def parse_rtol_atol(env_str: str):
    rtol, atol = None, None
    if not env_str.strip():
        return rtol, atol

    parts = [p.strip() for p in env_str.split(",") if p.strip()]
    for part in parts:
        match = re.match(r"^(rtol|atol)\s*=\s*([0-9.eE+-]+)$", part, re.IGNORECASE)
        if not match:
            log.warning(
                "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL environment variable has invalid format: %s. "
                "It should be like 'rtol=1e-6,atol=1e-5'.",
                part,
            )
            continue

        key, value_str = match.groups()
        try:
            value = float(value_str)
            if key.lower() == "rtol":
                rtol = value
            elif key.lower() == "atol":
                atol = value
        except ValueError:
            log.warning(
                "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL environment variable has invalid value for %s: %s. "
                "It should be a float number.",
                key,
                value_str,
            )
            continue

    return rtol, atol


# Default threshold
rtol_f32 = 1.3e-6
rtol_f16 = 1e-3
rtol_bf16 = 1.6e-2
rtol_default = 1.3e-6
atol_default = 1e-5

if dump_fx_graph:
    torch._inductor.config.split_reductions = False
    # Configure accuracy comparison thresholds when check_accuracy is enabled
    ENV_TOL_STR = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL", "")
    rtol_custom, atol_custom = parse_rtol_atol(ENV_TOL_STR)

    if rtol_custom is not None:
        rtol_f32 = rtol_f16 = rtol_bf16 = rtol_default = rtol_custom
    if atol_custom is not None:
        atol_default = atol_custom

acc_comp_tol = {
    torch.float32: {"rtol": rtol_f32, "atol": atol_default},
    torch.float16: {"rtol": rtol_f16, "atol": atol_default},
    torch.bfloat16: {"rtol": rtol_bf16, "atol": atol_default},
    "default": {"rtol": rtol_default, "atol": atol_default},
}

inductor_indirect_memory_mode = None
if is_ascend950:
    inductor_indirect_memory_mode = str(NPUKernelType.SIMD_SIMT_MIX)

# nddma switch
default_nddma_switch = "1" if is_ascend950 else "0"
nddma_switch = os.getenv("TORCHINDUCTOR_NDDMA", default_nddma_switch) == "1"
enable_fast_gelu = os.getenv("TORCHINDUCTOR_ENABLE_FAST_GELU", "0") == "1"
allow_embedding_dense_backward_lowering = os.getenv(
    "TORCHINDUCTOR_ENABLE_EMBEDDING_DENSE_BACKWARD_LOWERING", "0"
) == "1"
allow_embedding_lowering = os.getenv("TORCHINDUCTOR_ENABLE_EMBEDDING_LOWERING", "1") == "1"
enable_flex_attention_dq_before_scale_materialize = os.environ.get(
    "FLEX_ATTENTION_DQ_BEFORE_SCALE_MATERIALIZE", "1"
).lower() in ("1", "true", "yes")

aggresive_autotune = os.getenv("INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE", "0").lower() in (
    "1",
    "true",
)
enable_symbolic_shape_group_autotune = os.getenv(
    "INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE", "0"
).lower() in ("1", "true", "yes")

# Temporary rollout-only switch. Remove after grouped autotune is fully enabled.
symbolic_group_allow_templates = tuple(
    x.strip()
    for x in os.getenv(
        "INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES",
        "pointwise,reduction,persistent_reduction",
    ).split(",")
    if x.strip()
)

profile_path = "./profile_result/"

fasta_autotune = os.environ.get("FASTAUTOTUNE", "0") == "1"
fasta_autotune_method = os.getenv("AUTOTUNE_METHOD", "Expert")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on", "y")


def _parse_float_env(name: str, default: float = 0.25, min_value: float = 0.0, max_value: float = 1.0) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        log.warning("Invalid %s=%r, fallback to %s", name, val, default)
        return default
    if parsed <= min_value or parsed > max_value:
        log.warning("Invalid %s=%r (must be in (%s, %s]), fallback to %s", name, val, min_value, max_value, default)
        return default
    return parsed


# Frontend -> inductor controls (env-driven)
# - TORCHINDUCTOR_NPU_FAST_LAUNCH: enable planned fast launch for NPU Python Wrapper
# - INDUCTOR_ASCEND_ENABLE_COSTMODEL: whether to enable costmodel config prefilter
# - INDUCTOR_ASCEND_COSTMODEL_RATIO: select the shortest-latency top ratio of configs
enable_fast_launch = _parse_bool_env(
    "TORCHINDUCTOR_NPU_FAST_LAUNCH",
    False,
)
enable_costmodel_prefilter = _parse_bool_env("INDUCTOR_ASCEND_ENABLE_COSTMODEL", False)
costmodel_ratio = _parse_float_env("INDUCTOR_ASCEND_COSTMODEL_RATIO", 0.25, 0.0, 1.0)
symbolic_group_max_benchmark_memory_ratio = _parse_float_env(
    "INDUCTOR_ASCEND_SYMBOLIC_GROUP_MAX_BENCHMARK_MEMORY_RATIO",
    0.25,
    0.0,
    1.0,
)

lowering_axis_count = None

autotune_continue_on_failure = os.environ.get('TORCHINDUCTOR_NPU_BACKEND') == "default"

# fused_matmul_relu_pass: fuse relu(addmm) into npu_fused_matmul (A5-only op).
# Still under validation, so it is off by default; set the env var to 1 to enable.
enable_fused_matmul_relu = _parse_bool_env(
    "TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU", False
)

# Rewrite square backward-output transpose(mm(lhs, rhs)) as mm(rhs.T, lhs.T)
# so parameter gradients are produced directly in contiguous layout.
enable_grad_matmul_transpose_opt = _parse_bool_env(
    "TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT", False
)

# Extend ND x 2D MM folding to padded row-major NPU inputs. Keep it off by
# default while the supported non-contiguous layouts are validated across models.
enable_matmul_triton = _parse_bool_env("TORCHINDUCTOR_ENABLE_MATMUL_TRITON", False)

# Compile generated Triton kernels to TTIR before publication.
enable_ttir_check = True


class flex_attention:
    """Configuration for the NPU FlexAttention lowering."""

    # Enable outer-loop scheduling for the forward and dQ compute templates.
    enable_outer_main_loop = False

    # Maximum byte-mask workspace per forward. Zero uses exact-capacity allocation.
    fwd_mask_workspace_bytes = 256 * 1024 * 1024
    flexattention_dispatch_strategy = None


flex_attention.fwd_mask_workspace_bytes = max(
    0, int(os.environ.get(
        "TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_FWD_MASK_WORKSPACE_BYTES",
        str(flex_attention.fwd_mask_workspace_bytes),
    ))
)
flex_attention.flexattention_dispatch_strategy = os.environ.get(
    "TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_DISPATCH_STRATEGY",
    flex_attention.flexattention_dispatch_strategy,
)
