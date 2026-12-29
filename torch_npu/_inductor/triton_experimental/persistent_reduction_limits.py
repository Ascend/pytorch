# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Shared static limits for TE persistent-reduction admission.

Decomposition-time plain-softmax routing and scheduler-time persistent
reduction admission must agree on these values; keeping them in one module
prevents the two gates from drifting when thresholds change.
"""

# Historical wide-row aclnn boundary for plain softmax: rows wider than this
# stay on aclnn even if ``persistent_reduction_max_rnumel`` grows beyond it.
MAX_SOFTMAX_MULTI_KERNEL_WIDTH = 1024

# UB estimate: 4-byte fp32 lanes times the live reduction buffers.
PERSISTENT_REDUCTION_ELEMENT_BYTES = 4
# Scheduler's exact live-buffer counts: 4 for a single-node reduction, 5 when
# Welford/arg-reduce or multiple reduction nodes are involved. Decomposition
# runs before the reduction node structure is known and therefore uses the
# 5-buffer upper bound.
PERSISTENT_REDUCTION_MIN_BUFFERS = 4
PERSISTENT_REDUCTION_MAX_BUFFERS = 5


def persistent_reduction_rblock(rnumel: int) -> int:
    """Static persistent RBLOCK: exact 8-aligned rnumel >= 8, else next pow2."""
    if rnumel >= 8 and rnumel % 8 == 0:
        return rnumel
    return 1 << (rnumel - 1).bit_length() if rnumel > 0 else 1


def persistent_reduction_ub_bytes(r_block: int, buffers: int) -> int:
    return r_block * PERSISTENT_REDUCTION_ELEMENT_BYTES * buffers
