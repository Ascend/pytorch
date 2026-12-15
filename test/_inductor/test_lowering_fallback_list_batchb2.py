# Owner(s): ["module: inductor"]

import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch  # noqa: F401

from torch.testing._internal.common_utils import run_tests, TestCase

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    is_lowering_fallback,
)

# Batch B2 (this PR) removes the 19 `symm_mem.*` entries from the TE backend
# blacklist (LOWERING_FALLBACK_NAMES). The symm_mem collectives are CUDA-only
# (NVSHMEM); torch_npu provides no NPU kernel, so both the before
# (make_fallback) and after (removed) states fail identically at eager with
# NotImplementedError. Removal is therefore behavior-neutral on NPU.
# The single `_dtensor.shard_dim_alltoall` entry is RETAINED: its compiled path
# is numerically wrong with a downstream consumer in both states (the async
# collective dependency is not modeled; the graph-boundary sync only masks it
# when the op output is the graph's final output, and an explicit wait_tensor
# does not fix it), so the <=1.10 device-time criterion has no valid compiled
# path to measure. Judgment basis and full measurements are in this batch's
# test report (kept local, not submitted).
REMOVED_19 = frozenset(
    {
        "symm_mem._low_contention_all_gather",
        "symm_mem._low_contention_reduce_scatter",
        "symm_mem.all_to_all_vdev",
        "symm_mem.all_to_all_vdev_2d",
        "symm_mem.all_to_all_vdev_2d_offset",
        "symm_mem.multi_root_tile_reduce",
        "symm_mem.multimem_all_gather_out",
        "symm_mem.multimem_all_reduce_",
        "symm_mem.multimem_one_shot_all_reduce",
        "symm_mem.multimem_one_shot_all_reduce_out",
        "symm_mem.multimem_one_shot_reduce_out",
        "symm_mem.one_shot_all_reduce",
        "symm_mem.one_shot_all_reduce_copy",
        "symm_mem.one_shot_all_reduce_copy_out",
        "symm_mem.one_shot_all_reduce_out",
        "symm_mem.reduce_scatter_out",
        "symm_mem.tile_reduce",
        "symm_mem.two_shot_all_reduce_",
        "symm_mem.two_shot_all_reduce_out",
    }
)

RETAINED_1 = frozenset({"_dtensor.shard_dim_alltoall"})

_ALL = REMOVED_19 | RETAINED_1


class TestLoweringFallbackListBatchB2(TestCase):
    def test_removed_entries_absent(self):
        leaked = sorted(REMOVED_19 & LOWERING_FALLBACK_NAMES)
        self.assertEqual(
            [],
            leaked,
            f"{len(leaked)} removed symm_mem entries still blacklisted: {leaked}",
        )

    def test_retained_entries_present(self):
        missing = sorted(RETAINED_1 - LOWERING_FALLBACK_NAMES)
        self.assertEqual(
            [],
            missing,
            f"{len(missing)} retained _dtensor entry missing: {missing}",
        )

    def test_dtensor_namespace_exact(self):
        dtensor = {s for s in LOWERING_FALLBACK_NAMES if s.startswith("_dtensor.")}
        self.assertEqual(
            sorted(RETAINED_1),
            sorted(dtensor),
            f"_dtensor block deviates from retained set: {sorted(dtensor)}",
        )

    def test_symm_mem_namespace_empty(self):
        symm = {s for s in LOWERING_FALLBACK_NAMES if s.startswith("symm_mem.")}
        self.assertEqual(
            [],
            sorted(symm),
            f"symm_mem block should be empty after removal: {sorted(symm)}",
        )

    def test_is_lowering_fallback_semantics(self):
        # Semantic mirror of this batch's oracle (repro_batchb2_oracle.py's
        # blacklisted field): the 19 removed entries -> False, the retained
        # _dtensor.shard_dim_alltoall -> True. import torch.distributed (+ the
        # _symmetric_memory module that DEFs the _low_contention_* ops) so the
        # symm_mem overload packets resolve.
        import torch.distributed  # noqa: F401
        import torch.distributed._symmetric_memory  # noqa: F401

        bad = []
        for name in sorted(_ALL):
            ns, sub = name.split(".", 1)
            if ns == "_dtensor":
                op = torch.ops._dtensor.__getattr__(sub)
            else:
                op = torch.ops.symm_mem.__getattr__(sub)
            actual = is_lowering_fallback(op)
            expected = name in RETAINED_1
            if actual != expected:
                bad.append(f"{name}: expected blacklisted={expected}, got {actual}")
        self.assertEqual(
            [],
            bad,
            f"{len(bad)} is_lowering_fallback mismatches with MR state: {bad}",
        )



    def test_symm_mem_npu_unreachable(self):
        """symm_mem collectives are CUDA-only (NVSHMEM): on a non-CUDA device
        they must reject at dispatch with NotImplementedError (no kernel
        registered for the device backend) — NOT with an argument error, which
        would let this test pass vacuously. Build each op's full schema
        arguments (one_shot_all_reduce needs reduce_op + group_name;
        tile_reduce needs out_tile + root + group_name) so the rejection is the
        dispatch failure. Removal is therefore behavior-neutral on NPU/CPU.
        Skip if the symm_mem module is unavailable in this build."""
        try:
            import torch.distributed._symmetric_memory  # noqa: F401
        except ImportError:
            self.skipTest("torch.distributed._symmetric_memory unavailable")
        x = torch.empty(0, dtype=torch.float16)
        # (op name, full args per schema): a missing-required-arg TypeError
        # must not be mistaken for "unsupported on this device".
        calls = (
            ("one_shot_all_reduce", (x, "sum", "0")),
            ("tile_reduce", (x, x, 0, "0")),
        )
        for name, args in calls:
            if not hasattr(torch.ops, "symm_mem") or not hasattr(torch.ops.symm_mem, name):
                continue
            op = torch.ops.symm_mem.__getattr__(name)
            with self.assertRaises(
                NotImplementedError,
                msg=(
                    "%s must reject on a non-CUDA device at dispatch, "
                    "not with an argument error" % name
                ),
            ):
                op(*args)

if __name__ == "__main__":
    run_tests()
