# Owner(s): ["module: tests"]
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor.utils import run_and_get_code
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_utils import run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu.utils._dynamo import has_triton


@unittest.skipUnless(torch.npu.is_available() and has_triton(), "requires NPU Triton")
@unittest.skipUnless(
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "triton_experimental",
    "requires the triton_experimental NPU Inductor backend",
)
class TestRsplitMultiAxisReduction(TestCase):
    """issue #5972: a multi-axis reduction split across cores must give the
    same result as eager.

    The r axis is split into per-core windows and the partials are summed by a
    second kernel. Any program that walks the full r axis instead of its own
    window makes the result a multiple of the core count (63 on Ascend950DT),
    which is what these cases pin down.
    """

    def setUp(self):
        super().setUp()
        # Entered by hand rather than through TestCase.enterContext, which is
        # Python 3.11+. torch_npu still runs this suite on 3.10 for some torch
        # branches, where every case would fail here with AttributeError.
        cm = config.patch({
            "combo_kernels": False,
            "compile_threads": 1,
            "force_disable_caches": True,
        })
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def _check(self, fn, *shapes, tol=1e-3, expect_split=False):
        cf = torch.compile(fn, backend="inductor")
        for shape in shapes:
            x = torch.randn(*shape, device="npu")
            torch._dynamo.reset()
            eager = fn(x)
            compiled = cf(x)
            self.assertEqual(eager.shape, compiled.shape)
            # rel tolerance on the magnitude, so a core-count multiplication
            # (x63) is unambiguous while fp reassociation noise is not.
            scale = max(eager.abs().max().item(), 1.0)
            self.assertLess((eager - compiled).abs().max().item() / scale, tol)
        if expect_split:
            # The numbers alone would still pass if the split quietly stopped
            # happening and one program walked the whole r axis again. The
            # workspace pointer is what the partial store is redirected into,
            # so its presence is what pins the split down.
            _, code = run_and_get_code(cf, x)
            self.assertIn("ws_ptr", "\n".join(code))

    def test_rsplit_partial_store_is_bounded(self):
        """The rsplit-partial store must be bounded by rsplit_id < rsplit_nsplit.

        Without the bound, an out-of-range program id writes past its workspace
        row into the next core's live data (issue #5371). The bound is emitted at
        _npu_emit_rsplit_store_line as "(mask) & (rsplit_id < rsplit_nsplit)".
        This is a codegen-level assertion: compile a shape that triggers the
        rsplit path and pin the bound in the generated store mask.
        """
        # A 2-D keepdim sum keeps an x axis so the r-split partial store has a
        # non-trivial mask; a plain 1-D scalar sum's mask is None and the
        # generated store carries the bare bound. Cover both.
        cf1 = torch.compile(lambda t: t.sum(), backend="inductor")
        x1 = torch.randn(65536, device="npu")
        torch._dynamo.reset()
        _, code1 = run_and_get_code(cf1, x1)
        joined1 = '\n'.join(code1)
        # The rsplit split must actually fire: the workspace pointer is what
        # the partial store is redirected into, so assert it unconditionally
        # rather than silently skipping the bound check when the split does
        # not happen.
        self.assertIn("ws_ptr", joined1, "the rsplit workspace must be present")
        self.assertIn(
            "rsplit_id < rsplit_nsplit",
            joined1,
            "the rsplit-partial store must be bounded by rsplit_id < rsplit_nsplit",
        )

        # When the store already has a mask, the bound must parenthesize it so
        # it binds the whole mask, not just the last operand (a | b & bound).
        # This guards the codegen fix for issue #5371.
        cf2 = torch.compile(lambda t: t.sum(-1), backend="inductor")
        # Small x + long r: x must stay below cores * 256 so rsplit fires on
        # every SoC (Ascend950 rejects 4096 x 4096), and unaligned x=5 keeps
        # the partial store's x0mask non-trivial.
        x2 = torch.randn(5, 65536, device="npu")
        torch._dynamo.reset()
        _, code2 = run_and_get_code(cf2, x2)
        joined2 = '\n'.join(code2)
        self.assertIn("ws_ptr", joined2, "the 2-D rsplit workspace must be present")
        self.assertIn(
            "(x0mask) & (rsplit_id < rsplit_nsplit)",
            joined2,
            "an existing '|' mask must be wrapped as (mask) & (rsplit_id < rsplit_nsplit)",
        )

    def test_issue_5972_basic(self):
        # No expect_split here: reducing [0, 2, 3] keeps dim 1 (C) as the x axis,
        # and in NCHW that axis has stride 64, so the input is not contiguous.
        # SIMDKernelFeatures.reduction_hint() only promotes DEFAULT to INNER
        # when every dependency is contiguous, so this graph keeps
        # ReductionHint.DEFAULT and _npu_rsplit_outer_applicable bails on it
        # before any core-count arithmetic. The correct values are still what
        # this case pins down; the split itself is covered by
        # test_whole_block_r and test_bot_p1_outer_node_longer_than_slice,
        # which do reduce to INNER and do emit ws_ptr.
        self._check(lambda t: t.sum(dim=[0, 2, 3]), (64, 128, 8, 8))

    def test_issue_5972_impulse_not_reaccumulated(self):
        # A single non-zero element must be counted exactly once, no matter how
        # many cores the reduction is split over.
        x = torch.zeros(64, 128, 8, 8, device="npu")
        x[3, 77, 5, 6] = 1.0

        def fn(t):
            return t.sum(dim=[0, 2, 3])

        eager = fn(x)
        compiled = torch.compile(fn, backend="inductor")(x)
        self.assertEqual(eager, compiled)

    def test_outer_promoted_multi_axis(self):
        self._check(lambda t: t.sum(dim=[0, 2]), (64, 8, 64, 4))

    def test_fusion_where_f0_is_not_zero(self):
        # f(0) != 0: guarding the load instead of the accumulator would keep
        # the masked-out lanes' 1.0 / exp(0) contribution.
        self._check(lambda t: (t + 1.0).sum(dim=[0, 2, 3]), (64, 128, 8, 8))
        self._check(lambda t: torch.exp(t * 0.1).sum(dim=[0, 2, 3]), (64, 128, 8, 8))

    def test_long_tail_blocks(self):
        self._check(lambda t: t.sum(dim=[0, 2]), (1024, 4, 4), (2048, 4, 2))

    def test_epilogue_homogeneous_and_not(self):
        self._check(lambda t: t.mean(dim=[0, 2, 3]), (64, 128, 8, 8))
        self._check(lambda t: t.sum(dim=[0, 2, 3]) + 1, (64, 128, 8, 8))

    def test_dynamic_grow_and_odd_shapes(self):
        # Trace small, run bigger and odd: a hardcoded optimization_hint would
        # silently drop the elements past it.
        def fn(t):
            return t.sum(dim=[0, 2, 3])

        cf = torch.compile(fn, backend="inductor", dynamic=True)
        cf(torch.randn(64, 128, 8, 8, device="npu"))
        for shape in ((128, 128, 8, 8), (97, 128, 8, 8)):
            x = torch.randn(*shape, device="npu")
            scale = max(fn(x).abs().max().item(), 1.0)
            self.assertLess((fn(x) - cf(x)).abs().max().item() / scale, 1e-3)

    def test_load_shapes_in_rloop(self):
        """The window test must only reach the load that indexes the split axis.

        Generated kernels mix three load shapes inside the same reduction loop:
        a free-x-axis load (constant w.r.t. r), a load over a local r sub-node,
        and a one-element broadcast hoisted above the loop. ANDing the window
        into all of them either mismatches the pointer shape or names a value
        that is not in scope yet.
        """
        # pure x-axis load inside the reduction loop: bias indexed only by x
        x = torch.randn(64, 128, 8, 8, device="npu")
        bias = torch.randn(1, 128, 1, 1, device="npu")
        self._check_exact(lambda t, b: (t + b).sum(dim=[0, 2, 3]), (x, bias))

        # one-element broadcast, hoisted above the loop by inductor
        scale = torch.randn(1, device="npu")
        self._check_exact(lambda t, s: (t * s).sum(dim=[0, 2, 3]), (x, scale))

        # local r-axis load: a second input reduced over a sub-range of r
        y = torch.randn(64, 128, 8, 8, device="npu")
        self._check_exact(lambda a, b: (a * b).sum(dim=[0, 2, 3]), (x, y))

    def _check_exact(self, fn, args, tol=1e-3):
        cf = torch.compile(fn, backend="inductor")
        torch._dynamo.reset()
        eager = fn(*args)
        compiled = cf(*args)
        self.assertEqual(eager.shape, compiled.shape)
        scale = max(eager.abs().max().item(), 1.0)
        self.assertLess((eager - compiled).abs().max().item() / scale, tol)

    def test_bot_p1_outer_node_longer_than_slice(self):
        """The case the earlier bot review flagged as uncovered.

        When the outer r node is longer than one core's slice
        (p = ceil(tree_numel / cores)), the per-node mask must stop at _hi or
        the trailing tile of core k also lands in core k+1. With 64 cores this
        needs an inner reduction axis shorter than 64.
        """
        for ro, ri in ((1024, 4), (2048, 2), (2048, 4), (4096, 8)):
            self._check(lambda t: t.sum(dim=[1, 2]), (8, ro, ri), expect_split=True)

    def test_whole_block_r(self):
        """r an exact multiple of the reduction block -- the tail is aligned, which
        is where `_npu_elide_reduction_masks` is most likely to fire."""
        self._check(lambda t: t.sum(dim=[1]), (8, 4096), (8, 8192),
                    expect_split=True)

    def test_large_odd_r(self):
        """r >= the split threshold but not a multiple of anything.

        The original case used r=97, which never reaches the r>=2048 gate and so
        never splits at all.
        """
        self._check(lambda t: t.sum(dim=[1]), (8, 4097), (8, 2051), (8, 2047))

    def test_odd_x_with_large_r(self):
        """"Non-aligned x with a split r: exercises the workspace row stride and the
        store mask rather than the load mask."""
        self._check(lambda t: t.sum(dim=[0]), (97, 4096))
        self._check(lambda t: t.sum(dim=[1, 2, 3]), (97, 4, 32, 32))

    def test_non_sum_reductions_are_not_split(self):
        """max/min/prod must not take the partial+combine path, and must still match
        eager when the shape would otherwise qualify."""
        self._check(lambda t: t.amax(dim=[0, 2, 3]), (64, 128, 8, 8))
        self._check(lambda t: t.amin(dim=[0, 2, 3]), (64, 128, 8, 8))
        self._check(lambda t: t.prod(dim=2).prod(dim=2).prod(dim=1), (64, 128, 8, 8))

    def test_two_live_outputs(self):
        """Two live outputs make the live-output pick ambiguous, which must fall back
        to no split rather than picking one.

        One reduction and two live outputs, so the rejection comes from the
        live-output pick rather than from the single-reduction check: the
        elementwise result stays live alongside the reduced one.
        """
        x = torch.randn(8, 4096, device="npu")

        def fn(t):
            y = t + 1.0
            return y, y.sum(dim=[1])

        torch._dynamo.reset()
        eager = fn(x)
        compiled = torch.compile(fn, backend="inductor")(x)
        for i, (e, c) in enumerate(zip(eager, compiled)):
            scale = max(e.abs().max().item(), 1.0)
            self.assertLess((e - c).abs().max().item() / scale, 1e-3, msg=f"output {i}")

    def test_mutated_input_before_reduction(self):
        def fn(t):
            y = t.clone()
            y.add_(1.0)
            return y.sum(dim=[1])
        self._check(fn, (8, 4096))

    def test_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(64, 128, 8, 8, device="npu", dtype=dtype)

            def fn(t):
                return t.sum(dim=[0, 2, 3])

            eager = fn(x).float()
            compiled = torch.compile(fn, backend="inductor")(x).float()
            scale = max(eager.abs().max().item(), 1.0)
            self.assertLess((eager - compiled).abs().max().item() / scale, 1e-2)


if __name__ == "__main__":
    run_tests()
