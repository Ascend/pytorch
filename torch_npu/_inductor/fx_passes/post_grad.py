import functools
import os

import torch.utils._pytree as pytree
from torch._inductor.fx_passes import post_grad
from torch._inductor.pattern_matcher import LoweringPatternEntry


def _is_npu_match(match):
    return any(
        getattr(getattr(value, "device", None), "type", None) == "npu"
        for node in pytree.tree_leaves((match.args, match.kwargs))
        for value in pytree.tree_leaves(getattr(node, "meta", {}).get("val"))
    )


def _npu_aware_extra_check(src_check):
    @functools.wraps(src_check)
    def extra_check(match):
        return not _is_npu_match(match) and src_check(match)

    return extra_check


def patch_pattern_mm_plus_mm():
    # Keep the shared pattern registered for other devices. NPU does not yet
    # support this lowering, so only narrow its applicability predicate.
    seen_entries = set()
    for entries in post_grad.pass_patterns[1].patterns.values():
        for entry in entries:
            if (
                id(entry) not in seen_entries
                and isinstance(entry, LoweringPatternEntry)
                and entry.handler is post_grad.mm_plus_mm
            ):
                seen_entries.add(id(entry))
                entry.extra_check = _npu_aware_extra_check(entry.extra_check)


_NPU_ONLINE_SOFTMAX_PATCHED = False


def patch_pattern_online_softmax():
    global _NPU_ONLINE_SOFTMAX_PATCHED
    if _NPU_ONLINE_SOFTMAX_PATCHED:
        return
    # The upstream online softmax gate hard-codes ["cuda", "xpu"] and the
    # check is captured by value when the pattern registers, so an NPU
    # triton-family backend never reaches the online softmax forms. Widen
    # both the already-registered entry checks and the module attribute
    # that late registrations capture. The widened check still requires
    # config.online_softmax and the request-scoped resolved backend, which
    # _NpuBackendScope already publishes through TORCHINDUCTOR_NPU_BACKEND
    # for the duration of each compile, so other backends are unaffected.
    orig = getattr(post_grad, "prepare_softmax_extra_check", None)
    pass_patterns = getattr(post_grad, "pass_patterns", None)
    if orig is None or pass_patterns is None:
        # Upstream removed the gate or its registry; nothing is left to
        # widen and backend activation must not depend on either symbol.
        return

    @functools.wraps(orig)
    def extra_check(match):
        if orig(match):
            return True
        if not _is_npu_match(match):
            return False
        from torch._inductor import config

        return (
            config.online_softmax
            and os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default")
            == "triton_experimental"
        )

    seen_entries = set()
    for pm_pass in pass_patterns:
        for entries in pm_pass.patterns.values():
            for entry in entries:
                if id(entry) not in seen_entries and entry.extra_check is orig:
                    seen_entries.add(id(entry))
                    entry.extra_check = extra_check
    post_grad.prepare_softmax_extra_check = extra_check
    _NPU_ONLINE_SOFTMAX_PATCHED = True
