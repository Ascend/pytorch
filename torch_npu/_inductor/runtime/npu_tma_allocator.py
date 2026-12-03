"""Side-effect-free TMA workspace allocator helpers for the shared runtime.

Lives in the shared runtime package so triton_heuristics.py can install the
allocator without importing the triton_experimental heuristics module, whose
top level registers templates and rebinds torch-wide capability functions;
importing it from a default-backend hot path would cross the backend boundary
and leak those overrides into the default backend.
"""


def _npu_tma_workspace_alloc(size, align, stream=None):
    """Workspace allocator for descriptor (TMA) kernels on NPU.

    Honors the requested alignment by over-allocating and slicing so the
    returned data_ptr is align-aligned. Allocations are stream-ordered on
    the current NPU stream, which matches the inductor launch stream.
    """
    import torch

    if size == 0 or align <= 1:
        return torch.empty(size, dtype=torch.int8, device="npu")
    buf = torch.empty(size + align, dtype=torch.int8, device="npu")
    off = (align - (buf.data_ptr() % align)) % align
    return buf[off : off + size]


def _install_npu_tma_runtime_allocator():
    """Register the runtime workspace allocator once TMA is confirmed usable.

    Deliberately separate from the capability probe: a caller/framework that
    already registered an allocator keeps it -- ours only fills the unset
    case. No-op on triton pins without the allocator API (the call sites run
    on every kernel launch, not just after a successful probe).
    """
    try:
        from triton.runtime._allocation import (
            _NULL_ALLOCATOR,
            _allocator as _allocator_var,
        )
    except ImportError:
        return
    import triton

    if not hasattr(triton, "set_allocator"):
        return
    if _allocator_var.get() is not _NULL_ALLOCATOR:
        return
    triton.set_allocator(_npu_tma_workspace_alloc)
