"""Functional PrivateUse1 implementations of the unscaled symm_mem TP ops."""

import torch


# A Library unregisters its kernels when destroyed.
_lib = None


def register_npu_symm_mem_ops() -> bool:
    """Register both kernels without requiring a symmetric-memory workspace."""
    global _lib
    if _lib is not None:
        return True

    try:
        from torch.distributed._symmetric_memory import (
            _fused_all_gather_matmul_fallback,
            _fused_matmul_reduce_scatter_fallback,
        )
    except ImportError:
        return False

    # These are the upstream Meta/test-mode implementations. Reusing them
    # keeps the runtime's output layout and collective semantics in sync.
    lib = torch.library.Library("symm_mem", "IMPL", "PrivateUse1")
    for name, fallback in (
        ("fused_all_gather_matmul", _fused_all_gather_matmul_fallback),
        ("fused_matmul_reduce_scatter", _fused_matmul_reduce_scatter_fallback),
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            f"symm_mem::{name}", "PrivateUse1"
        ):
            lib.impl(name, fallback)
    _lib = lib
    return True
