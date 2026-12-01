# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from __future__ import annotations

import os
from typing import Any

from torch._inductor.runtime.triton_helpers import get_constexprs

from ..compat import IS_TRITON_36_PLUS
from .kernel import NPUStaticallyLaunchedTritonKernel
from .metadata import (
    NPUHostArgsLayout,
    NPULaunchMetadata,
    NPU_STATIC_LAUNCH_SCHEMA_VERSION,
)


_TYPE_TO_ARG_KIND = {
    "i1": "bool",
    "i8": "i8",
    "i16": "i16",
    "i32": "i32",
    "i64": "i64",
    "u1": "u32",
    "u8": "u8",
    "u16": "u16",
    "u32": "u32",
    "u64": "u64",
    "fp16": "f32",
    "bf16": "f32",
    "fp32": "f32",
    "f32": "f32",
    "fp64": "f64",
}


class NPUStaticArtifactError(RuntimeError):
    pass


_MISSING = object()


def _metadata_value(metadata: Any, name: str, default: Any) -> Any:
    if isinstance(metadata, dict):
        return metadata.get(name, default)
    return getattr(metadata, name, default)


def _required_metadata_value(metadata: Any, name: str) -> Any:
    value = _metadata_value(metadata, name, _MISSING)
    if value is _MISSING or value is None:
        raise NPUStaticArtifactError(
            f"Compiled kernel metadata field {name!r} is missing"
        )
    return value


def _signature_index(arg_names: tuple[str, ...], key: Any) -> int:
    if isinstance(key, str):
        try:
            return arg_names.index(key)
        except ValueError as exc:
            raise NPUStaticArtifactError(f"Unknown signature argument: {key}") from exc
    if isinstance(key, tuple):
        if not key:
            raise NPUStaticArtifactError("Empty tuple is not a signature key")
        key = key[0]
    if not isinstance(key, int):
        raise NPUStaticArtifactError(f"Unsupported signature key: {key!r}")
    if key < 0 or key >= len(arg_names):
        raise NPUStaticArtifactError(f"Signature index is out of range: {key}")
    return key


def _arg_kind(signature: Any) -> str:
    text = str(signature)
    if text.startswith("*"):
        return "tensor"
    if text.startswith("tensordesc"):
        raise NPUStaticArtifactError("Tensor descriptor arguments are unsupported")
    try:
        return _TYPE_TO_ARG_KIND[text]
    except KeyError as exc:
        raise NPUStaticArtifactError(
            f"Unsupported NPU static launcher argument type: {text}"
        ) from exc


def _npubin_artifact(binary: Any) -> tuple[str, str | None]:
    metadata_group = getattr(binary, "metadata_group", None)
    if metadata_group is not None:
        for filename, path in metadata_group.items():
            if str(filename).endswith(".npubin"):
                # The artifact name remains usable without a producer-local path.
                return os.path.basename(str(filename)), str(path) if path else None
    else:
        # CompiledKernel may not retain the cache manifest. Match the compiler's
        # source-name limit for cache basenames; the entry symbol is independent.
        cache_basename_limit = 150
        source_name = getattr(getattr(binary, "src", None), "name", None)
        if isinstance(source_name, str) and source_name:
            return f"{source_name[:cache_basename_limit]}.npubin", None
    raise NPUStaticArtifactError("Compiled kernel has no npubin artifact name")


def _target_supports_ffts(arch: str) -> bool:
    try:
        from triton.backends.ascend.utils import (
            force_disable_ffts,
            is_ffts_supported,
        )

        try:
            disabled = force_disable_ffts(arch)
        except TypeError:
            # Compatibility with Triton-Ascend releases where the helper read
            # the active target internally and accepted no explicit arch.
            disabled = force_disable_ffts()
        return bool(is_ffts_supported(arch) and not disabled)
    except (ImportError, TypeError, ValueError) as exc:
        raise NPUStaticArtifactError(
            f"Unable to determine the FFTS ABI for target {arch!r}"
        ) from exc


def _optional_bool_metadata(metadata: Any, name: str) -> bool | None:
    value = _metadata_value(metadata, name, _MISSING)
    if value is _MISSING:
        return None
    if not isinstance(value, bool):
        raise NPUStaticArtifactError(
            f"Compiled kernel metadata field {name!r} must be a bool, got {value!r}"
        )
    return value


def _validate_launch_grid_contract(
    metadata: Any,
    host_args_layout: NPUHostArgsLayout,
) -> bool:
    """Validate Triton-Ascend grid-transform / auto-blockify launch contract.

    Returns normalized ``auto_blockify_enabled`` and rejects host-side grid
    transform ABIs (``program_grid_transforms`` / ``ptsm_cap_authorized`` /
    row or chunk coalescing) that alter packed arguments or pre-launch grids
    beyond what the static C++ launcher currently implements.
    """
    mapping_applied = _optional_bool_metadata(metadata, "program_grid_mapping_applied")
    row_coalescing_applied = _optional_bool_metadata(metadata, "row_coalescing_applied")
    ptsm_cap_authorized = _optional_bool_metadata(metadata, "ptsm_cap_authorized")
    auto_blockify_enabled = _optional_bool_metadata(metadata, "auto_blockify_enabled")
    raw_transforms = _metadata_value(metadata, "program_grid_transforms", _MISSING)
    has_transforms = raw_transforms is not _MISSING and raw_transforms is not None

    modern_grid_contract = any(
        val is not None
        for val in (mapping_applied, row_coalescing_applied, ptsm_cap_authorized)
    ) or raw_transforms is not _MISSING

    if modern_grid_contract and auto_blockify_enabled is None:
        raise NPUStaticArtifactError(
            "Compiled kernel metadata field 'auto_blockify_enabled' is missing"
        )

    if mapping_applied is not None:
        if mapping_applied and not has_transforms:
            raise NPUStaticArtifactError(
                "program_grid_mapping_applied is True without program_grid_transforms"
            )
        if not mapping_applied and has_transforms:
            raise NPUStaticArtifactError(
                "program_grid_mapping_applied disagrees with program_grid_transforms"
            )

    if mapping_applied or has_transforms or ptsm_cap_authorized:
        raise NPUStaticArtifactError(
            "program_grid_transforms / PTSM cap ABI is unsupported by NPU static launcher"
        )

    raw_coalesce_factor = _metadata_value(metadata, "coalesce_factor", _MISSING)
    if raw_coalesce_factor is not _MISSING and raw_coalesce_factor is not None:
        if isinstance(raw_coalesce_factor, bool) or not isinstance(
            raw_coalesce_factor, int
        ):
            raise NPUStaticArtifactError(
                "Compiled kernel metadata field 'coalesce_factor' must be an int"
            )
        coalesce_factor = raw_coalesce_factor
    else:
        coalesce_factor = 1

    if row_coalescing_applied or coalesce_factor > 1:
        raise NPUStaticArtifactError(
            "row/chunk coalescing grid transform is unsupported by NPU static launcher"
        )

    if auto_blockify_enabled is None:
        # Legacy Triton-Ascend 3.2 (or minimal test fixtures without the modern
        # grid-contract fields) has no auto_blockify_enabled metadata.
        return False
    return auto_blockify_enabled


class NPUStaticArtifactAdapter:
    @staticmethod
    def from_compiled_kernel(
        binary: Any,
        compile_meta: dict[str, Any],
        inductor_meta: dict[str, Any],
    ) -> NPUStaticallyLaunchedTritonKernel:
        asm = getattr(binary, "asm", {}) or {}
        npubin_raw = asm.get("npubin")
        if not isinstance(npubin_raw, bytes) or not npubin_raw:
            raise NPUStaticArtifactError("Compiled kernel has no npubin binary")

        # The loader needs the full entry symbol, not a display name with a
        # mode suffix or the ordinary launcher's truncated packed metadata.
        metadata = getattr(binary, "metadata", None)
        kernel_name = _required_metadata_value(metadata, "kernel_name")
        if not isinstance(kernel_name, str) or not kernel_name:
            raise NPUStaticArtifactError("Compiled kernel runtime name must be a non-empty string")

        src = getattr(binary, "src", None)
        fn = getattr(src, "fn", None)
        raw_arg_names = getattr(fn, "arg_names", None)
        if raw_arg_names is None:
            raise NPUStaticArtifactError("Compiled kernel argument names are missing")
        arg_names = tuple(raw_arg_names)

        signature = getattr(src, "signature", None)
        if not isinstance(signature, dict):
            raise NPUStaticArtifactError("Compiled kernel signature is missing")
        constants = getattr(src, "constants", {}) or {}
        constant_indices = {
            _signature_index(arg_names, key) for key in constants.keys()
        }
        indexed_signature = {
            _signature_index(arg_names, key): value
            for key, value in signature.items()
        }
        runtime_arg_indices = tuple(
            index
            for index in sorted(indexed_signature)
            if indexed_signature[index] != "constexpr" and index not in constant_indices
        )
        arg_kinds = tuple(
            _arg_kind(indexed_signature[index]) for index in runtime_arg_indices
        )

        declared_constexprs = tuple(get_constexprs(fn))
        if IS_TRITON_36_PLUS:
            implicit_constants = {
                arg_names[index] for index in declared_constexprs
            } | {"num_warps", "num_stages"}
            implicit_constants &= set(compile_meta.get("constants", {}).keys())
            launcher_arg_names = tuple(
                name for name in arg_names if name not in implicit_constants
            )
        else:
            known_constants = {
                arg_names[index] for index in declared_constexprs
            }
            none_args = {
                name
                for name, value in compile_meta.get("constants", {}).items()
                if value is None and name not in known_constants
            }
            none_args -= set(compile_meta.get("signature", {}).keys())
            launcher_arg_names = tuple(
                name
                for index, name in enumerate(arg_names)
                if index not in declared_constexprs and name not in none_args
            )

        target = _metadata_value(metadata, "target", None)
        target_arch = str(getattr(target, "arch", "") or "")
        if not target_arch:
            raise NPUStaticArtifactError("Compiled kernel target arch is missing")

        # Keep the metadata-name translation beside the host ABI selection.
        # Sources:
        #   3.2.2: third_party/ascend/backend/compiler.py::NPUOptions and
        #          third_party/ascend/backend/driver.py::generate_npu_wrapper_src
        #   3.6.0: third_party/ascend/backend/compiler.py::NPUOptions and
        #          third_party/ascend/backend/driver.py::make_launcher
        # C++ receives only normalized values; it must not inspect the Triton
        # version or these version-specific metadata names.
        if IS_TRITON_36_PLUS:
            host_args_layout = NPUHostArgsLayout.TRITON_ASCEND_3_6
            pure_simt_field = "is_pure_simt"
            lock_num = _metadata_value(metadata, "sync_block_lock_layout", 0)
        else:
            host_args_layout = NPUHostArgsLayout.TRITON_ASCEND_3_2
            pure_simt_field = "force_simt_only"
            lock_num = _metadata_value(metadata, "lock_num", 0)

        mix_mode = str(_required_metadata_value(metadata, "mix_mode")).lower()
        parallel_mode = str(
            _required_metadata_value(metadata, "parallel_mode")
        ).lower()
        is_pure_simt = bool(_required_metadata_value(metadata, pure_simt_field))
        # Zero-sized scratch still has pointer slots in the 3.6 host ABI, but
        # this launcher does not allocate storage for an active requirement.
        for scratch_size_field in (
            "global_scratch_size",
            "profile_scratch_size",
        ):
            scratch_size = int(_metadata_value(metadata, scratch_size_field, 0) or 0)
            if scratch_size > 0:
                raise NPUStaticArtifactError(
                    f"{scratch_size_field} is required but unsupported"
                )
        auto_blockify_enabled = _validate_launch_grid_contract(
            metadata, host_args_layout
        )
        launch_metadata = NPULaunchMetadata(
            schema_version=NPU_STATIC_LAUNCH_SCHEMA_VERSION,
            host_args_layout=host_args_layout,
            target_arch=target_arch,
            mix_mode=mix_mode,
            parallel_mode=parallel_mode,
            enable_simt="simt" in parallel_mode or is_pure_simt,
            shared_mem_dynamic_size=int(
                _required_metadata_value(metadata, "shared_mem_dynamic_size")
            ),
            is_pure_simt=is_pure_simt,
            target_support_ffts=_target_supports_ffts(target_arch),
            num_ctas=int(_metadata_value(metadata, "num_ctas", 1) or 1),
            cluster_dims=tuple(
                _metadata_value(metadata, "cluster_dims", (1, 1, 1))
                or (1, 1, 1)
            ),
            workspace_size=int(_metadata_value(metadata, "workspace_size", 0) or 0),
            lock_num=int(lock_num or 0),
            device_print_enabled=os.getenv(
                "TRITON_DEVICE_PRINT", "false"
            ).lower()
            in ("true", "1"),
            auto_blockify_enabled=auto_blockify_enabled,
        )
        launch_metadata.validate()

        # The cache artifact name may differ from the entry symbol, for example
        # when the kernel uses a custom repr.
        npubin_filename, npubin_path = _npubin_artifact(binary)
        return NPUStaticallyLaunchedTritonKernel(
            name=kernel_name,
            npubin_raw=npubin_raw,
            npubin_path=npubin_path,
            npubin_filename=npubin_filename,
            kernel_hash=str(getattr(binary, "hash", "")),
            arg_names=arg_names,
            launcher_arg_names=launcher_arg_names,
            runtime_arg_names=tuple(arg_names[index] for index in runtime_arg_indices),
            declared_constexprs=declared_constexprs,
            full_constexprs=tuple(sorted(constant_indices)),
            arg_kinds=arg_kinds,
            launch_metadata=launch_metadata,
            device=int(compile_meta.get("device", 0) or 0),
            num_warps=int(_metadata_value(metadata, "num_warps", 1) or 1),
            shared=int(
                getattr(binary, "shared", _metadata_value(metadata, "shared", 0)) or 0
            ),
            n_regs=getattr(binary, "n_regs", None),
            n_spills=getattr(binary, "n_spills", None),
        )


__all__ = ["NPUStaticArtifactAdapter", "NPUStaticArtifactError"]
