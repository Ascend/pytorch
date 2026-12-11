# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Physically-isolated triton_experimental Inductor backend for NPU.

Importing this package is deliberately cheap: it only re-exports
``get_current_raw_stream`` (generated kernels import it by this path) and defines
``_activate``. All backend registration / monkeypatching runs lazily in
``_activate`` — invoked by ``torch_npu._inductor._load_triton_experimental_backend``
when the backend is selected — so that importing submodules (e.g. from a generated
kernel at runtime) never re-triggers registration.
"""
import logging
import os

from torch._inductor import config as inductor_config

from . import config as ncfg
# Re-exported here because generated kernels import it as
# ``from torch_npu._inductor.triton_experimental import get_current_raw_stream``.
from .device import get_current_raw_stream  # noqa: F401


def _route_worker_logs_for_debug():
    """Under debug, raise the inductor log level and route worker stdout to the terminal.

    The backend logs through ``logging.getLogger("torch._inductor")``; that logger
    stays at the root default (WARNING) unless raised, so DEBUG/INFO messages are
    dropped. Under ``config.debug`` we set it to DEBUG here (equivalent to
    ``TORCH_LOGS="+inductor"`` for this logger, but without requiring a shell var).

    Inductor also compiles each kernel in a subprocess worker whose stdout/stderr
    goes to a log file or /dev/null, so NPU debug prints only reach the terminal for
    the one kernel compiled in-process. Point worker logging at /dev/stdout instead;
    multi-process compilation is preserved and each "[AUTOTUNE] <kernel>:" line is
    self-identifying (lines from 32 workers may interleave).
    """
    if not ncfg.debug:
        return
    logging.getLogger("torch._inductor").setLevel(logging.DEBUG)
    if os.getenv("TORCHINDUCTOR_WORKER_SUPPRESS_LOGGING") is None:
        inductor_config.worker_suppress_logging = False
    if not os.getenv("TORCHINDUCTOR_WORKER_LOGPATH"):
        inductor_config.torchinductor_worker_logpath = ncfg.worker_log_path


def _activate():
    """Activate the triton_experimental Inductor backend.

    Invoked by ``torch_npu._inductor._load_triton_experimental_backend`` when this
    backend is selected (env ``TORCHINDUCTOR_NPU_BACKEND=triton_experimental`` or
    ``torch.compile(options={"npu_backend": "triton_experimental"})``). The work is
    deliberately NOT run at package import: generated kernels import submodules of
    this package (e.g. ``npu_triton_heuristics``) at runtime, and importing the
    package must not re-trigger backend registration / monkeypatching.

    Statement order mirrors the original standalone package's import-time sequence.
    """
    from . import device
    from .npu_triton_heuristics import enable_mspti_autotune
    # overrides' module body has an import-time side effect (size_asserts off);
    # importing it here fires it at activation. The aten Library + dispatcher impls
    # and the rest of the decomposition overrides now live in
    # torch_npu._inductor.decomposition and are applied by the loader
    # (_load_triton_experimental_backend) before this _activate() runs.
    from .overrides import apply_npu_overrides

    from torch_npu._inductor.codecache import patch_get_cpp_wrapper_header
    from torch_npu._compat.inductor import patch_npu_cpp_device_options

    patch_get_cpp_wrapper_header()
    patch_npu_cpp_device_options()
    inductor_config.layout_optimization = False
    # Keep coordinate descent under the caller's configuration.
    inductor_config.split_reductions = False

    # Keep the npu num_splits active here too. torch_npu/_inductor/__init__.py
    # applies patch_num_splits() when it loads the triton backend; this
    # triton_experimental loader never did, so an explicit
    # split_reductions=True fell through to upstream's multi-layer split:
    # Reduction.num_splits splits wide outer reductions and the resulting
    # two-stage partial+combine form sets _split_size, which makes
    # MixOrderReduction reject the fusion (the whole split_reductions=True
    # parameterization of test_mix_order_reduction failed).
    from torch_npu._inductor.ir import patch_num_splits

    patch_num_splits()

    device.register_backend_for_npu()

    from torch_npu._inductor import _apply_common_npu_triton_patches
    from torch.nn.attention import flex_attention
    from .flex_attention import (
        _register_npu_inductor_flex_attention,
        _validate_device,
        patch_flex_attention,
    )
    from torch_npu._inductor import select_algorithm as npu_select_algorithm
    from .codegen.triton import NPUTritonKernel as experimental_kernel

    _apply_common_npu_triton_patches()
    npu_select_algorithm.NPUTritonKernel = experimental_kernel

    patch_flex_attention()
    flex_attention._validate_device = _validate_device

    _route_worker_logs_for_debug()

    # Giant fused kernels make the bishengir/MLIR compiler explode: T5 backward
    # horizontally fuses many layers' softmax-backward (shared operands, one output
    # buffer) into ONE pointwise kernel with 70+ input pointers / ~290 loads, ~12 min
    # device compile. The upstream fusion caps measure node count or a single node's
    # reads, not the fused kernel's load count, so none fire here. NPUTritonScheduling.
    # can_fuse gates on combined load count via config.max_fused_reads (default 24):
    # the monster splits into several <=15-load kernels, ~45s, bit-exact.
    apply_npu_overrides()

    # NPU GEMM template heuristics (triton::mm/bmm @ npu) + the "npu" entry in
    # the benchmarker dispatch registry; both register at module import.
    from . import npu_template_heuristics  # noqa: F401

    device.register_device_op_overrides_for_npu()

    # Keep Inductor's AOTI fallback-op registry in sync with the NPU shim.
    from .aoti_fallbacks import register_npu_aoti_fallbacks

    register_npu_aoti_fallbacks()

    from .lowering import (
        _register_npu_inductor_fallbacks,
        _register_softmax_aclnn_fallback,
    )
    _register_npu_inductor_fallbacks()
    _register_softmax_aclnn_fallback()
    _register_npu_inductor_flex_attention()

    # The online softmax pattern gate is captured by value at pattern
    # registration time. Widen it for npu graphs before the first compile;
    # the widened check still requires config.online_softmax and the
    # request-published TORCHINDUCTOR_NPU_BACKEND env, so only compiles
    # resolved to triton_experimental enter the online softmax forms.
    from ..fx_passes import patch_pattern_online_softmax

    patch_pattern_online_softmax()

    device.register_interface_for_npu()

    enable_mspti_autotune()
