# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

# Mirrored from: pytorch/torch/_inductor/runtime/static_triton_launcher.py
# Upstream commit: b62a09d1dd4d337a7d41b73a5c2e38744f9d5ddc
# Local differences: NPU binary format, metadata, CANN execution and ownership.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..device_props import resolve_npu_physical_block_limit
from .metadata import NPULaunchMetadata


@dataclass
class _StaticFunction:
    arg_names: tuple[str, ...]
    constexprs: tuple[int, ...]


@dataclass
class _StaticSource:
    fn: _StaticFunction


class NPUStaticallyLaunchedTritonKernel:
    launch_enter_hook = None
    launch_exit_hook = None

    def __init__(
        self,
        *,
        name: str,
        npubin_raw: bytes | None,
        npubin_path: str | None,
        kernel_hash: str,
        arg_names: tuple[str, ...],
        launcher_arg_names: tuple[str, ...],
        runtime_arg_names: tuple[str, ...],
        declared_constexprs: tuple[int, ...],
        full_constexprs: tuple[int, ...],
        arg_kinds: tuple[str, ...],
        launch_metadata: NPULaunchMetadata,
        physical_block_limit: int | None = None,
        device: int,
        num_warps: int,
        shared: int,
        n_regs: int | None,
        n_spills: int | None,
        npubin_filename: str | None = None,
    ) -> None:
        if not name:
            raise RuntimeError("NPU static launcher kernel name is missing")
        if not kernel_hash:
            raise RuntimeError("NPU static launcher kernel hash is missing")
        self.name = name
        self.npubin_raw = npubin_raw
        self.npubin_path = npubin_path
        self.npubin_filename = npubin_filename or f"{name}.npubin"
        self.hash = kernel_hash
        self.arg_names = arg_names
        self.launcher_arg_names = launcher_arg_names
        self.runtime_arg_names = runtime_arg_names
        launcher_arg_positions = {
            name: index for index, name in enumerate(launcher_arg_names)
        }
        try:
            self.runtime_arg_indices = tuple(
                launcher_arg_positions[name] for name in runtime_arg_names
            )
        except KeyError as exc:
            raise RuntimeError(
                f"NPU static launcher runtime argument {exc.args[0]!r} is missing"
            ) from exc
        self.declared_constexprs = declared_constexprs
        self.full_constexprs = full_constexprs
        self.arg_kinds = arg_kinds
        self.npu_launch_metadata = launch_metadata
        self._physical_block_limit_override: int | None = None
        self._resolved_physical_block_limit: int | None = None
        if physical_block_limit is not None:
            self.physical_block_limit = physical_block_limit
        # The existing NPU launcher generator expects binary.metadata, while
        # binary.launch_metadata is reserved for Triton's callable hook API.
        self.metadata = launch_metadata
        self.device = device
        self.num_warps = num_warps
        self.shared = shared
        self.n_regs = 0 if n_regs is None else n_regs
        self.n_spills = 0 if n_spills is None else n_spills
        self.loaded_kernel: Any | None = None
        self.function: Any | None = None
        self._c_impl: Any | None = None
        self.src = _StaticSource(_StaticFunction(arg_names, declared_constexprs))

    def _C_impl(self):
        if self._c_impl is None:
            from torch_npu import _C

            self._c_impl = getattr(_C, "_StaticNpuLauncher", None)
            if self._c_impl is None:
                raise RuntimeError("torch_npu was built without the NPU static launcher")
        return self._c_impl

    # torch.compiler.precompile reads and restores device binaries through
    # the cubin attributes. Keep the npubin as the only serialized copy.
    @property
    def cubin_raw(self) -> bytes | None:
        return self.npubin_raw

    @cubin_raw.setter
    def cubin_raw(self, value: bytes | None) -> None:
        self.npubin_raw = value

    @property
    def cubin_path(self) -> str | None:
        return self.npubin_path

    @cubin_path.setter
    def cubin_path(self, value: str | None) -> None:
        self.npubin_path = value

    def reload_npubin_from_raw(self, filepath: str) -> str:
        if self.npubin_raw is None:
            raise RuntimeError("npubin_raw is unavailable")
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.npubin_raw)
        self.npubin_path = str(path)
        return self.npubin_path

    @staticmethod
    def _validate_physical_block_limit(value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFFFFFF:
            raise RuntimeError(
                "NPU static launcher physical block limit must fit uint32"
            )
        return value

    def _resolve_physical_block_limit(self, device: int | None = None) -> int:
        if self._physical_block_limit_override is not None:
            return self._physical_block_limit_override
        metadata = self.npu_launch_metadata
        if getattr(metadata, "auto_blockify_enabled", False):
            return self._validate_physical_block_limit(
                resolve_npu_physical_block_limit(metadata.mix_mode, device)
            )
        return 0

    @property
    def physical_block_limit(self) -> int:
        if self._physical_block_limit_override is not None:
            return self._physical_block_limit_override
        if self._resolved_physical_block_limit is not None:
            return self._resolved_physical_block_limit
        return self._resolve_physical_block_limit(self.device)

    @physical_block_limit.setter
    def physical_block_limit(self, value: int | None) -> None:
        if value is None:
            self._physical_block_limit_override = None
            return
        self._physical_block_limit_override = self._validate_physical_block_limit(value)

    def load_kernel(self, device: int | None = None) -> None:
        if self.loaded_kernel is not None:
            return
        self.npu_launch_metadata.validate()
        if self.npubin_raw is None:
            if not self.npubin_path:
                raise RuntimeError("NPU static launcher has no npubin source")
            self.npubin_raw = Path(self.npubin_path).read_bytes()
        target_device = self.device if device is None else int(device)
        metadata = self.npu_launch_metadata
        effective_block_limit = self._resolve_physical_block_limit(target_device)
        loaded_kernel = self._C_impl()._load_kernel(
            self.npubin_raw,
            self.name,
            target_device,
            self.arg_kinds,
            metadata.mix_mode,
            metadata.enable_simt,
            metadata.shared_mem_dynamic_size,
            metadata.is_pure_simt,
            metadata.target_support_ffts,
            metadata.trailing_pointer_count,
            effective_block_limit,
        )
        self._resolved_physical_block_limit = effective_block_limit
        self.loaded_kernel = loaded_kernel
        # Expose an opaque owning object, not a second raw handle lifetime.
        self.function = loaded_kernel
        # The bundle copy is made before launchers are materialized. Once this
        # runtime instance is loaded, release its duplicate binary bytes/path.
        self.npubin_raw = None
        self.npubin_path = None

    def _init_handles(self) -> None:
        self.load_kernel(self.device)

    def close(self) -> None:
        loaded_kernel = self.loaded_kernel
        if loaded_kernel is None:
            return
        self.loaded_kernel = None
        self.function = None
        self._resolved_physical_block_limit = None
        self._C_impl()._unload_kernel(loaded_kernel)

    def __del__(self) -> None:
        # Dropping loaded_kernel transfers final cleanup to its C++ owner.
        self.loaded_kernel = None
        self.function = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["loaded_kernel"] = None
        state["function"] = None
        state["npubin_path"] = None
        state["_c_impl"] = None
        state["_resolved_physical_block_limit"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        legacy_limit = state.pop("physical_block_limit", None)
        self.__dict__.update(state)
        if not hasattr(self, "_physical_block_limit_override"):
            if (
                legacy_limit is not None
                and legacy_limit != 0
                and not getattr(
                    getattr(self, "npu_launch_metadata", None),
                    "auto_blockify_enabled",
                    False,
                )
            ):
                self._physical_block_limit_override = self._validate_physical_block_limit(
                    legacy_limit
                )
            else:
                self._physical_block_limit_override = None
        self._resolved_physical_block_limit = None
        # Older snapshots used name for both the symbol and the artifact stem.
        if not hasattr(self, "npubin_filename"):
            self.npubin_filename = f"{self.name}.npubin"
        self._c_impl = None
        if not hasattr(self, "runtime_arg_indices"):
            launcher_arg_positions = {
                name: index for index, name in enumerate(self.launcher_arg_names)
            }
            self.runtime_arg_indices = tuple(
                launcher_arg_positions[name] for name in self.runtime_arg_names
            )

    def run(
        self,
        grid_0: int,
        grid_1: int,
        grid_2: int,
        stream: int,
        *args: object,
    ) -> None:
        if self.loaded_kernel is None:
            raise RuntimeError("load_kernel() must be called before run()")
        if len(args) != len(self.runtime_arg_names):
            raise RuntimeError(
                "NPU static launcher received an unexpected argument count: "
                f"{len(args)} vs {len(self.runtime_arg_names)}"
            )
        self._C_impl()._launch_kernel(
            self.loaded_kernel,
            int(grid_0),
            int(grid_1),
            int(grid_2),
            int(stream),
            args,
        )


__all__ = ["NPUStaticallyLaunchedTritonKernel"]
