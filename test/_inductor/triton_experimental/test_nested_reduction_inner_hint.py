# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Regression for the NPU re-derived INNER reduction hint.

``torch_npu`` replaces ``Reduction.num_splits`` and returns
``ReductionHint.DEFAULT`` for reductions with more than one output element.
``NestedReduction._max_min_block_group_size`` only raises the block-local group
cap when every parent reduction is INNER, so the reviewer-provided
``B=32, D=4096, G=512`` layernorm + grouped ``amax`` shape was rejected at a
group of 512.  The ``triton_experimental`` codegen patch re-derives the hint
from the dependency strides, exactly the decision upstream ``num_splits`` would
have made.

The node-level test compiles the reviewer's graph and pins the planner input on
the real scheduler nodes.  The end-to-end kernel-shape test additionally needs
the NPU nested-reduction fusion to be enabled in the running build: upstream
gates that fusion on ``_is_gpu_triton_backend`` and the NPU enablement is not
part of this tree yet, so the end-to-end assertions are skipped where the gate
is closed (the node-level test still runs there).
"""

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import sympy
import torch
import torch._dynamo  # noqa: F401
import torch.nn.functional as F
from torch._inductor import config as inductor_config
from torch._inductor import metrics
from torch._inductor.dependencies import MemoryDep, StarDep
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.scheduler import NestedReduction, SchedulerNode
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu.utils._dynamo import has_triton
from torch_npu._inductor.triton_experimental.codegen import triton as npu_codegen

BATCH, DIM, GROUP = 32, 4096, 512


def _layer_norm_group_amax(x):
    y = F.layer_norm(x, (DIM,))
    return y.reshape(BATCH, DIM // GROUP, GROUP).abs().amax(dim=-1)


class _NpuProbeNode:
    """Minimal scheduler-node stand-in for the nested-fusion device gate."""

    def __init__(self, device):
        self._device = device

    def get_device(self):
        return self._device

    def is_gpu(self):
        return True


def _npu_nested_fusion_enabled():
    """Whether this build lets NPU graphs reach the nested-reduction fusion."""
    from torch._inductor import scheduler

    gate = getattr(scheduler, "_is_gpu_triton_backend", None)
    if gate is None:
        return False
    device = torch.device("npu", 0)
    try:
        return bool(gate(_NpuProbeNode(device), _NpuProbeNode(device)))
    except Exception:
        return False


_RESULT = {}


def _compile_and_capture():
    """Compile the reviewer's graph once, capturing its reduction scheduler nodes."""
    if _RESULT:
        return _RESULT
    from torch._inductor import scheduler

    captured = []
    original_init = scheduler.SchedulerNode.__init__

    def recording_init(node, *args, **kwargs):
        original_init(node, *args, **kwargs)
        try:
            if node.is_reduction():
                captured.append(node)
        except Exception:
            pass

    scheduler.SchedulerNode.__init__ = recording_init
    try:
        torch.manual_seed(0)
        x = torch.randn(BATCH, DIM, device="npu")
        expected = _layer_norm_group_amax(x)
        with inductor_config.patch(
            {
                "split_reductions": False,
                "triton.nested_reduction": True,
                "loop_ordering_after_fusion": True,
                "force_disable_caches": True,
            }
        ):
            metrics.reset()
            torch._dynamo.reset()
            actual, sources = run_and_get_code(
                torch.compile(_layer_norm_group_amax, fullgraph=True), x
            )
    finally:
        scheduler.SchedulerNode.__init__ = original_init

    _RESULT.update(
        actual=actual,
        expected=expected,
        sources=sources,
        reductions=captured,
    )
    return _RESULT


@unittest.skipUnless(
    torch.npu.is_available() and has_triton(), "requires NPU Triton"
)
class TestNestedReductionInnerHint(TestCase):
    def test_group_cap_is_raised_for_layernorm_grouped_amax(self):
        from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
        from torch._inductor.ir import ComputedBuffer
        from torch._inductor.runtime.hints import ReductionHint
        from torch._inductor.scheduler import NestedReduction

        result = _compile_and_capture()
        self.assertEqual(result["actual"], result["expected"], atol=1e-4, rtol=1e-4)

        reductions = [
            node
            for node in result["reductions"]
            if isinstance(node.node, ComputedBuffer)
        ]
        self.assertGreaterEqual(len(reductions), 2, "expected two reduction stages")

        # 1. The raw hint torch_npu hands the planner is DEFAULT, so the stock
        #    cap rejects a 512-wide block-local group.  If this precondition
        #    ever changes upstream, revisit the fix this test guards.
        raw_hints = [SIMDKernelFeatures.reduction_hint(node) for node in reductions]
        self.assertIn(ReductionHint.DEFAULT, raw_hints)
        stock_cap = (
            NestedReduction.MAX_INNER_R_GROUP_SIZE
            if all(hint is ReductionHint.INNER for hint in raw_hints)
            else NestedReduction.MAX_NON_INNER_GROUP_SIZE
        )
        self.assertLess(stock_cap, GROUP)

        # 2. The NPU re-derivation must lift the cap for the fused schedule.
        self.assertGreaterEqual(NestedReduction.MAX_INNER_R_GROUP_SIZE, GROUP)
        self.assertEqual(
            NestedReduction._max_min_block_group_size(
                reductions, NestedReduction.GroupedAxis.R
            ),
            NestedReduction.MAX_INNER_R_GROUP_SIZE,
        )
        for node in reductions:
            self.assertEqual(
                NestedReduction._max_min_block_group_size(
                    [node], NestedReduction.GroupedAxis.R
                ),
                NestedReduction.MAX_INNER_R_GROUP_SIZE,
            )

    def test_layernorm_block_amax_group_512_is_nested(self):
        result = _compile_and_capture()
        self.assertEqual(result["actual"], result["expected"], atol=1e-4, rtol=1e-4)

        if not _npu_nested_fusion_enabled():
            self.skipTest(
                "NPU nested-reduction fusion is not enabled in this build: "
                "torch._inductor.scheduler._is_gpu_triton_backend admits only "
                "'cuda'/'xpu' and this tree does not widen it for 'npu', so the "
                "re-derived hint cannot reach the nested codegen.  The "
                "node-level group-cap test above still pins the fix."
            )

        self.assertEqual(metrics.codegen_nested_reduction, 1)
        self.assertEqual(metrics.generated_kernel_count, 1)
        self.assertIn("nested_R0_LOCAL_REDUCTION_SIZE", "\n".join(result["sources"]))


class TestNestedReductionInnerHintUnit(TestCase):
    """Non-NPU tests for the hint re-derivation and its conservative gates.

    These pin the reviewer-reported failure modes that an end-to-end graph test
    cannot isolate: ``stride1_for_last_dim()`` defaults to ``True`` for a
    complex expression, writes say nothing about the reduction axis, and an
    opaque read must not be skipped into ``INNER``.
    """

    D = 16
    d0, d1 = sympy.symbols("d0 d1")
    c0, c1, s0 = sympy.symbols("c0 c1 s0")

    @staticmethod
    def _dep(index, var_names):
        return MemoryDep("in0", index, tuple(var_names), ())

    def _node(self, reads, writes=(), hint=ReductionHint.DEFAULT):
        return SimpleNamespace(
            read_writes=SimpleNamespace(reads=tuple(reads), writes=tuple(writes)),
            node=SimpleNamespace(data=SimpleNamespace(reduction_hint=hint)),
            is_reduction=lambda: True,
        )

    def test_contiguous_innermost_read_is_inner(self):
        node = self._node([self._dep(self.D * self.d0 + self.d1, (self.d0, self.d1))])
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.INNER)

    def test_outer_reduction_read_stays_default(self):
        # sum(dim=0): the reduction variable is the outer loop, stride D.
        node = self._node([self._dep(self.D * self.d1 + self.d0, (self.d0, self.d1))])
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.DEFAULT)

    def test_dynamic_stride_complex_expression_stays_default(self):
        # ``c0 + s0*c1`` used to pass because
        # ``stride1_for_last_dim(result_for_complex_expression=True)`` returns
        # True for anything it cannot classify.
        node = self._node(
            [self._dep(self.c0 + self.s0 * self.c1, (self.c0, self.c1))]
        )
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.DEFAULT)

    def test_broadcast_read_without_last_axis_stays_default(self):
        # A 0-stride read of c0 under the (d0, d1) loop has no last-axis term.
        node = self._node([self._dep(self.c0, (self.d0, self.d1))])
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.DEFAULT)

    def test_write_contiguity_does_not_prove_inner(self):
        # The write is contiguous but the read walks the outer axis.
        node = self._node(
            [self._dep(self.D * self.d1 + self.d0, (self.d0, self.d1))],
            writes=[self._dep(self.d0, (self.d0,))],
        )
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.DEFAULT)

    def test_opaque_read_stays_default(self):
        node = self._node([StarDep("in0")])
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.DEFAULT)

    def test_missing_reads_preserves_upstream_hint(self):
        # ``SIMDKernelFeatures.reduction_hint`` already treats a reduction with
        # no reads as INNER (``all([])`` is True); "original hint" means exactly
        # that, so the re-derivation must not override it.
        node = self._node([])
        self.assertIs(
            npu_codegen._npu_nested_reduction_hint(node), ReductionHint.INNER
        )

    def test_upstream_non_default_hint_is_kept(self):
        node = self._node(
            [self._dep(self.D * self.d1 + self.d0, (self.d0, self.d1))],
            hint=ReductionHint.OUTER,
        )
        self.assertIs(npu_codegen._npu_nested_reduction_hint(node), ReductionHint.OUTER)

    # -- the planner wrapper delegates unless it can prove every parent INNER
    def _scheduler_stub(self, reads):
        node = object.__new__(SchedulerNode)
        node.node = SimpleNamespace(
            data=SimpleNamespace(reduction_hint=ReductionHint.DEFAULT)
        )
        node.read_writes = SimpleNamespace(reads=tuple(reads), writes=())
        node.is_reduction = lambda: True
        node.get_device = lambda: torch.device("npu", 0)
        return node

    def test_grouped_axis_x_keeps_non_inner_cap(self):
        node = self._scheduler_stub(
            [self._dep(self.D * self.d0 + self.d1, (self.d0, self.d1))]
        )
        self.assertEqual(
            NestedReduction._max_min_block_group_size(
                [node], NestedReduction.GroupedAxis.X
            ),
            NestedReduction.MAX_NON_INNER_GROUP_SIZE,
        )

    def test_non_npu_node_keeps_non_inner_cap(self):
        node = self._scheduler_stub(
            [self._dep(self.D * self.d0 + self.d1, (self.d0, self.d1))]
        )
        node.get_device = lambda: torch.device("cpu")
        self.assertEqual(
            NestedReduction._max_min_block_group_size(
                [node], NestedReduction.GroupedAxis.R
            ),
            NestedReduction.MAX_NON_INNER_GROUP_SIZE,
        )

    def test_patch_is_idempotent(self):
        first = NestedReduction._max_min_block_group_size.__func__
        npu_codegen._patch_npu_nested_reduction_min_block_group()
        self.assertIs(NestedReduction._max_min_block_group_size.__func__, first)


if __name__ == "__main__":
    run_tests()
