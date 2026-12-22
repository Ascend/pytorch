from enum import Enum

import torch


class NPUKernelType(Enum):
    SIMD = "simd"
    SIMT_ONLY = "simt_only"
    SIMT_TEMPLATE = "simt_template"
    SIMD_SIMT_MIX = "simd_simt_mix"

    def __str__(self):
        return self.value

    def compile_mode(self):
        if self == NPUKernelType.SIMT_TEMPLATE:
            return "simd_simt_template"
        return str(self)


def get_byte_per_numel(dtype: torch.dtype | None) -> int:
    # A kernel without a split axis has no split_axis_dtype in its metadata.
    return dtype.itemsize if dtype is not None else 1


def get_axis_dtype(nodes, axis_position: int) -> torch.dtype | None:
    """Aggregate dtypes of installed bodies that bind the logical axis."""
    dtypes = [
        node.node.get_dtype()
        for node in nodes
        if axis_position < len(node._body.var_ranges)
    ]
    if not dtypes:
        return None
    return max(
        (dtype for dtype in dtypes if dtype.itemsize != 8),
        key=lambda dtype: dtype.itemsize,
        default=torch.float32,
    )


def get_aligned_numel(dtype: torch.dtype | None) -> int:
    return 32 // dtype.itemsize if dtype is not None else 1
