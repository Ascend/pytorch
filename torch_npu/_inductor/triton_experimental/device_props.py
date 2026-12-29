# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Runtime NPU device-capability probes for the triton_experimental backend.

These are NOT static config (see config.py) -- they query the *live* NPU via
``torch.npu.get_device_properties`` / ``get_soc_version`` and are cached with
``functools.lru_cache``. They live outside config.py on purpose:
``install_config_module`` cannot host an ``lru_cache`` wrapper -- its config
walker rejects the ``functools._lru_cache_wrapper`` type -- and, more to the
point, hardware probes are not tunable configuration.
"""

import functools as _functools
import logging as _logging
import os
import re
from typing import NamedTuple

import torch_npu

_log = _logging.getLogger(__name__)

# Matches c10_npu::SocVersion (torch_npu/csrc/core/npu/NpuVariables.h) and
# torch_npu/_inductor/config.py. Note: 250..256 are Ascend910_93xx (A3).
_SOC_ASCEND_910B1 = 220
_SOC_ASCEND_910B4 = 224
_SOC_ASCEND_310B1 = 240
_SOC_ASCEND_910_9391 = 250
_SOC_ASCEND_950 = 260

# Explicit UB budget for the one verified A2 SoC (Ascend910B4 raw 224).
# `torch_npu.npu.get_device_properties().ubuf_size` is None on A2 because
# torch_npu/csrc/npu/Module.cpp exposes ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE only
# on A5, and get_npu_ub_size_bytes() falls back to 192 KiB for every soc < 950.
# That fallback is not a hardware capability proof. The explicit 192 KiB
# budget below matches triton-ascend's backend arch table
# (third_party/ascend/backend/utils.py: `_ARCH_TABLE` legacy Ascend910B* raw
# UB = 192 KiB, consumed by `ub_size_in_kbytes_for_arch`). Unknown/unverified
# SoCs (A3/B3/B4_1 etc.) are intentionally not admitted here.
_KNOWN_ASCEND_910B4_UB_BYTES = 192 * 1024


class PersistentReductionCapability(NamedTuple):
    """Verified explicit-MultiKernel persistent-reduction capability."""

    supported: bool
    ub_bytes: int | None = None


_NPU_DEVICE_LIMIT_RE = re.compile(r"^\d+ *, *\d+$")


@_functools.lru_cache(maxsize=None)
def _soc_version_no_init():
    """Driver-level read-only soc lookup that must not initialize the device.

    Verified to return the same value from an uninitialized process and from
    a forked child of an initialized one.  The public get_soc_version()
    triggers _lazy_init(), which at import time (these probes are reached
    from module-level calls in config.py / npu_triton_heuristics.py, also
    inside Inductor forked compile workers) raises "Cannot re-initialize NPU
    in forked subprocess" and kills every >=2-kernel compilation.
    """
    return torch_npu._C._npu_get_soc_version()


@_functools.lru_cache(maxsize=None)
def get_npu_vector_core_count() -> int:
    """AI-vector core count for the current NPU (kernel total_thread, dispatch
    grid, multi_processor_count). Prefer prop.vector_core_num, else 2*cube_core_num
    for Ascend910B / 910_9391+; falls back to 40 (Ascend910B3)."""
    try:
        import torch
        prop = torch.npu.get_device_properties(torch.npu.current_device())
        vector = getattr(prop, "vector_core_num", None)
        if vector:
            return int(vector)
        cube = getattr(prop, "cube_core_num", None)
        try:
            soc = _soc_version_no_init()
        except Exception:
            soc = None
        if cube and soc is not None and (
            _SOC_ASCEND_910B1 <= soc < _SOC_ASCEND_310B1 or soc >= _SOC_ASCEND_910_9391
        ):
            return int(cube) * 2
        mpc = getattr(prop, "multi_processor_count", None)
        if mpc:
            return int(mpc)
    except Exception:
        pass
    return 40


def get_npu_ub_size_bytes() -> int:
    """Unified Buffer capacity in bytes: 192 KiB (< Ascend950), 256 KiB (>= Ascend950)."""
    try:
        soc = _soc_version_no_init()
        if soc is not None and soc >= _SOC_ASCEND_950:
            return 256 * 1024
    except Exception:
        _log.warning("Failed to query NPU SoC version for UB size; defaulting to 192 KiB", exc_info=True)
    return 192 * 1024


get_npu_ub_size_bytes.cache_clear = _soc_version_no_init.cache_clear


def get_known_persistent_reduction_capability() -> PersistentReductionCapability:
    """Return the verified A2 persistent-reduction capability, else unsupported.

    Only the exact Ascend910B4 identity (raw driver SoC version 224) is
    admitted, with its explicit 192 KiB UB budget. Unknown, malformed,
    probe-error and unverified SoC families (A3/B3/910B4_1/etc.) fail closed
    with ``supported=False``; ``get_npu_ub_size_bytes()``'s generic fallback is
    never used as capability proof here. The probe uses the driver-level
    no-init ``_soc_version_no_init`` so forked compile workers do not trigger
    device lazy initialization. ``ncfg.force_is_a5`` is a debug switch for
    ``is_a5()`` only and is intentionally not consulted here: it cannot certify
    A2 hardware, so an A5 host with ``force_is_a5=False`` fails closed as
    unsupported instead of impersonating a verified A2 SoC.
    """
    try:
        soc = _soc_version_no_init()
    except Exception:
        return PersistentReductionCapability(False)
    if (
        isinstance(soc, bool)
        or not isinstance(soc, int)
        or soc != _SOC_ASCEND_910B4
    ):
        return PersistentReductionCapability(False)
    return PersistentReductionCapability(True, _KNOWN_ASCEND_910B4_UB_BYTES)


def is_a5() -> bool:
    """Return whether the target SoC is >= Ascend950, honoring ``ncfg.force_is_a5``."""
    from . import config as ncfg
    if ncfg.force_is_a5 is not None:
        return bool(ncfg.force_is_a5)
    try:
        soc = _soc_version_no_init()
        return soc is not None and soc >= _SOC_ASCEND_950
    except Exception:
        _log.warning("Failed to query NPU SoC version; treating as < Ascend950", exc_info=True)
        return False


is_a5.cache_clear = _soc_version_no_init.cache_clear


def get_npu_physical_core_counts(device: int | None = None) -> tuple[int, int]:
    """Return hardware ``(cube_core_num, vector_core_num)`` for ``device``."""
    try:
        import torch

        target_device = torch.npu.current_device() if device is None else int(device)
        prop = torch.npu.get_device_properties(target_device)
        cube = getattr(prop, "cube_core_num", None)
        vector = getattr(prop, "vector_core_num", None)
        if cube and vector:
            return int(cube), int(vector)
        if cube:
            num_aic = int(cube)
            try:
                soc = _soc_version_no_init()
            except Exception:
                soc = None
            if soc is not None and (
                _SOC_ASCEND_910B1 <= soc < _SOC_ASCEND_310B1 or soc >= _SOC_ASCEND_910_9391
            ):
                return num_aic, num_aic * 2
            mpc = getattr(prop, "multi_processor_count", None)
            return num_aic, int(mpc) if mpc else num_aic
        if vector:
            num_aiv = int(vector)
            return max(1, num_aiv // 2), num_aiv
        mpc = getattr(prop, "multi_processor_count", None)
        if mpc:
            num_cores = int(mpc)
            return max(1, num_cores // 2), num_cores
    except Exception:
        pass
    num_aiv = get_npu_vector_core_count()
    return max(1, num_aiv // 2), num_aiv


def apply_npu_device_limit(
    num_aic: int,
    num_aiv: int,
    raw_limit: str | None = None,
) -> tuple[int, int]:
    """Apply Triton-Ascend's ``NPU_DEVICE_LIMIT`` validation and core capping rules."""
    limit_str = os.getenv("NPU_DEVICE_LIMIT") if raw_limit is None else raw_limit
    if limit_str is None:
        return num_aic, num_aiv

    if not _NPU_DEVICE_LIMIT_RE.match(limit_str.strip()):
        raise ValueError(
            f"[ERROR]NPU_DEVICE_LIMIT={limit_str}, which has invalid format: "
            "It should be like '14,28' (cube_core_num,vector_core_num) "
            "and it must be a positive number."
        )

    parts = [part.strip() for part in limit_str.split(",")]
    num_aic_env = int(parts[0])
    num_aiv_env = int(parts[1])

    if num_aic_env <= 0 or num_aiv_env <= 0:
        raise ValueError(
            f"[ERROR]NPU_DEVICE_LIMIT={limit_str}, which has non-positive value, "
            "both cube_core_num and vector_core_num must be positive."
        )
    if num_aic_env > num_aic or num_aiv_env > num_aiv:
        raise ValueError(
            f"[ERROR]NPU_DEVICE_LIMIT={limit_str}, both cube_core_num and vector_core_num "
            f"must be less than or equal to device properties ({num_aic},{num_aiv})."
        )
    if num_aic_env * num_aiv != num_aiv_env * num_aic:
        env_ratio = round(num_aiv_env / num_aic_env, 1)
        hw_ratio = round(num_aiv / num_aic, 1)
        raise ValueError(
            f"[ERROR]NPU_DEVICE_LIMIT={limit_str}; expected ratio is consistent, actual, "
            f"the ratio of vector_core_num/cube_core_num({num_aiv_env}/{num_aic_env}={env_ratio}) "
            f"does not equal device properties vector_core_num/cube_core_num({num_aiv}/{num_aic}={hw_ratio}) ratio."
        )
    return num_aic_env, num_aiv_env


def resolve_npu_physical_block_limit(mix_mode: str, device: int | None = None) -> int:
    """Resolve runtime physical launch block limit matching Triton-Ascend driver rules."""
    normalized = str(mix_mode).lower()
    if normalized not in ("aiv", "aic"):
        raise RuntimeError(f"Unsupported NPU static launcher mix mode: {mix_mode}")
    num_aic, num_aiv = apply_npu_device_limit(*get_npu_physical_core_counts(device))
    return num_aiv if normalized == "aiv" else num_aic
