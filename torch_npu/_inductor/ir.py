#!/usr/bin/env python3
import os

import torch
from sympy import Integer

from torch._inductor import config
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.ir import REDUCTION_COMBINE_FN, Reduction, ReductionHint, sympy_product
from torch._inductor.virtualized import V

def reduction_split_factor(reduction_ranges):
    def get_hint(x):
        if isinstance(x, (int, float)):
            return x
        try:
            return int(V.graph.sizevars.optimization_hint(x))
        except Exception:
            return 1

    ranges = [h for num in reduction_ranges if (h := get_hint(num)) > 1]
    if not ranges:
        return 1
    return min(ranges)


def _is_in_npu_split_range(hint, numel_hint, reduction_numel_hint):
    if hint == ReductionHint.INNER:
        return 1 <= numel_hint <= 8 and reduction_numel_hint >= 262_144
    if hint == ReductionHint.OUTER:
        return 2 <= numel_hint <= 128 and reduction_numel_hint >= 8_192
    return False


def num_splits(
    device,
    dst_dtype,
    src_dtype,
    inner_fn,
    ranges,
    reduction_ranges,
    reduction_type,
    reduction_numel,
    input_node=None,
):
    def _is_static(x: object) -> bool:
        return isinstance(x, (int, Integer))

    # Installed by both triton-family loaders, the patched num_splits is
    # process-wide once either ran; gate the delegation to compiles resolved
    # to triton_experimental (the env wrapper reflects the resolved backend
    # during compile) so other backends keep the vendor single-kernel policy.
    if (
        reduction_type == "online_softmax_reduce"
        and _orig_num_splits is not None
        and os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default") == "triton_experimental"
    ):
        return _orig_num_splits(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            reduction_numel,
            input_node,
        )

    reduction_numel_hint = V.graph.sizevars.optimization_hint(reduction_numel)
    numel_hint = V.graph.sizevars.optimization_hint(sympy_product(ranges))
    if not (_is_static(reduction_numel_hint) and _is_static(numel_hint)):
        return ReductionHint.DEFAULT, 1

    if reduction_type == "scan" and device.type == "npu":
        # Upstream SplitScan uses CUDA look-back workspace/atomics. NPU scan
        # currently carries prefixes between tiles inside a single program.
        return (ReductionHint.INNER if numel_hint == 1 else ReductionHint.DEFAULT), 1

    should_split = reduction_type == "scan" or (
        not V.graph.has_feature(device, BackendFeature.REDUCE_TO_SINGLE_ELEMENT)
        and reduction_type
        not in (
            "argmax",
            "argmin",
            "welford_reduce",
            "welford_combine",
            "argmax_value",
            "argmin_value",
            "argmax_with_value",
            "argmin_with_value",
        )
        and config.split_reductions
    )

    hint = ReductionHint.INNER if numel_hint == 1 else ReductionHint.DEFAULT
    if (
        device.type == "npu"
        and _orig_num_splits is not None
        and os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default") == "default"
        and numel_hint > 0
        and reduction_numel_hint > 1
        and reduction_type in REDUCTION_COMBINE_FN
    ):
        hint, split = _orig_num_splits(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            reduction_numel,
            input_node,
        )
        if (
            should_split
            and len(reduction_ranges) == 1
            and _is_in_npu_split_range(hint, numel_hint, reduction_numel_hint)
            and 1 <= split < reduction_numel_hint
        ):
            return hint, split

    if should_split:
        inner_reduction_splits = reduction_split_factor
    else:

        def inner_reduction_splits(reduction_ranges):
            return 1

    if numel_hint == 1:
        # A reduction whose reduction group has exactly ONE dynamic axis (any other
        # reduction axes static): keep a single Reduction node (split==1) instead of
        # a degenerate multilayer split; grid is forced to 1 in select_split_axis so
        # it loops the runtime numel with a tail mask. Covers pure 1D
        # (reduction_ranges == [n]) and full reduce with extra static reduction dims
        # (e.g. [n, 1024] -> reduction_ranges == [n, 1024]).
        num_dynamic_reduction = sum(1 for r in reduction_ranges if not _is_static(r))
        if num_dynamic_reduction == 1:
            return hint, 1
        if (
            reduction_type in ("max", "min")
            and device.type == "npu"
            and dst_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and src_dtype == dst_dtype
            and all(size == 1 for size in ranges)
            and not num_dynamic_reduction
            and _is_static(reduction_numel)
            and reduction_numel >= (1 << 22)
            and os.getenv("TORCHINDUCTOR_NPU_BACKEND") == "triton_experimental"
        ):
            from torch_npu._inductor.triton_experimental import config as npu_config

            if npu_config.rsplit_outer:
                return ReductionHint.INNER, 1024
        split = inner_reduction_splits(reduction_ranges)
        return hint, split
    return hint, 1

_orig_num_splits = None


def patch_num_splits():
    # Online softmax reductions need the upstream split heuristic (partial
    # max/sum kernels plus an online_softmax_combine_with_sum combine kernel);
    # the single-kernel policy in num_splits() below never splits. Capture the
    # upstream staticmethod once so repeated patching stays idempotent.
    global _orig_num_splits
    if _orig_num_splits is None:
        _orig_num_splits = Reduction.num_splits
    Reduction.num_splits = num_splits
