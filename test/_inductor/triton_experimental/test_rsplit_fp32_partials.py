# Owner(s): ["module: tests"]
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""In-repo coverage for the rsplit partial workspace dtype (issue #6084).

The r-axis cross-core split stores one partial per core in a workspace and sums
the workspace in a second kernel. When the workspace uses the reduction output
dtype (bf16/fp16), every partial is rounded before the combine sees it and the
result drifts up to 2 ulp from the single-kernel fp32 reduction. PR #49627
keeps that workspace in fp32 (`rsplit_fp32_partials`).

These cases pin the reviewer-requested contract on the triton_experimental
backend:

  * the split really fires on the compiled graph (the partial kernel gets a
    `ws_ptr` argument),
  * the workspace and the combine kernel's pointers follow the switch,
  * the wide bf16 shape that used to trip the tolerance is now within it,
  * turning the switch off restores the old (output-dtype workspace) shape.
"""

import os
import re
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_utils import run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental import config as te_config
from torch_npu.utils._dynamo import has_triton


_TORCH_DTYPE = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}
_TORCH_DTYPE_NAME = {
    "fp32": "float32",
    "bf16": "bfloat16",
    "fp16": "float16",
}


@unittest.skipUnless(torch.npu.is_available() and has_triton(), "requires NPU Triton")
@unittest.skipUnless(
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "triton_experimental",
    "requires the triton_experimental NPU Inductor backend",
)
class TestRsplitFp32Partials(TestCase):
    def setUp(self):
        super().setUp()
        if not hasattr(te_config, "rsplit_fp32_partials"):
            self.skipTest("rsplit_fp32_partials is not available on this tree")
        # Deterministic single-kernel code: no combo kernels, no parallel
        # compile, no cache hit that would hide the generated source.
        cm = config.patch({
            "combo_kernels": False,
            "compile_threads": 1,
            "force_disable_caches": True,
        })
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        # Deterministic inputs: every case asserts on values from torch.randn.
        torch.manual_seed(0)

    def _compile(self, fn, x, *, fp32_partials):
        eager = fn(x)
        with te_config.patch({
            "rsplit_outer": True,
            "rsplit_fp32_partials": fp32_partials,
        }):
            cf = torch.compile(fn, backend="inductor", fullgraph=True)
            # run_and_get_code compiles and runs the graph once (it resets
            # dynamo internally); calling cf(x) first compiled it twice.
            out, codes = run_and_get_code(cf, x)
        return eager, out, "\n".join(codes)

    def _assert_close(self, ref, act, tol=1e-2):
        ref = ref.float()
        act = act.float()
        self.assertEqual(ref.shape, act.shape)
        diff = (ref - act).abs()
        # Matches the tolerance the wide-reduction tests use: an absolute floor
        # plus a relative term, so a near-zero row is still checked.
        bad = (diff > tol + tol * ref.abs()).sum().item()
        self.assertEqual(
            bad, 0, f"{bad} elements outside tol={tol}, max_abs={diff.max().item()}"
        )

    def _assert_close_scaled(self, ref, act, tol=1e-2):
        ref = ref.float()
        act = act.float()
        scale = max(ref.abs().max().item(), 1.0)
        diff = (ref - act).abs().max().item() / scale
        self.assertLess(diff, tol, f"scaled max_abs={diff}")

    def _workspace_lines(self, code):
        return [
            line for line in code.splitlines()
            if re.match(r"\s*workspace_\d+ = empty_strided_npu\(", line)
        ]

    def _check_split_dtypes(self, out, code, ws_dtype, out_dtype):
        # The split is only real if the partial kernel stores through ws_ptr.
        self.assertIn("ws_ptr", code, "rsplit did not fire: no ws_ptr argument")
        self.assertIn(f"'ws_ptr': '*{ws_dtype}'", code)

        # The combine kernel's signature has no ws_ptr entry; matching the
        # exact 4-entry dict keeps this from also matching the partial kernel.
        combine = re.search(
            r"\{'in_ptr0': '\*(\w+)', 'out_ptr0': '\*(\w+)', "
            r"'xnumel': 'i32', 'r0_numel': 'i32'\}",
            code,
        )
        self.assertIsNotNone(combine, "combine kernel signature not found")
        self.assertEqual(combine.group(1), ws_dtype)
        self.assertEqual(combine.group(2), out_dtype)

        lines = self._workspace_lines(code)
        self.assertEqual(len(lines), 1, f"workspace allocations: {lines}")
        self.assertIn(f"torch.{_TORCH_DTYPE_NAME[ws_dtype]}", lines[0])

        self.assertEqual(out.dtype, _TORCH_DTYPE[out_dtype])

    def test_bfloat16_partials_use_fp32_workspace(self):
        x = torch.randn(8, 8192, device="npu", dtype=torch.bfloat16)
        eager, out, code = self._compile(
            lambda t: t.sum(dim=1), x, fp32_partials=True
        )
        self._check_split_dtypes(out, code, "fp32", "bf16")
        self._assert_close(eager, out)

    def test_float16_partials_use_fp32_workspace(self):
        x = torch.randn(8, 8192, device="npu", dtype=torch.float16)
        eager, out, code = self._compile(
            lambda t: t.sum(dim=1), x, fp32_partials=True
        )
        self._check_split_dtypes(out, code, "fp32", "fp16")
        self._assert_close(eager, out, tol=2e-2)

    def test_float32_output_is_unaffected(self):
        x = torch.randn(8, 8192, device="npu")
        eager, out, code = self._compile(
            lambda t: t.sum(dim=1), x, fp32_partials=True
        )
        self._check_split_dtypes(out, code, "fp32", "fp32")
        self._assert_close(eager, out, tol=1e-3)

    def test_switch_off_restores_output_dtype_workspace(self):
        """Old behaviour: the workspace follows the output dtype again.

        The dtype is what the switch controls. At this width the bf16
        workspace still lands inside a scale-relative 1e-2 bound; the
        absolute-tolerance failure needs the wide 4096-row shape below.
        """
        x = torch.randn(8, 8192, device="npu", dtype=torch.bfloat16)
        eager, out, code = self._compile(
            lambda t: t.sum(dim=1), x, fp32_partials=False
        )
        self._check_split_dtypes(out, code, "bf16", "bf16")
        self._assert_close_scaled(eager, out)

    def test_wide_bfloat16_reduction_matches_eager(self):
        """The shape from the report: 4096x8192 bf16 sum(dim=1).

        With a bf16 partial workspace hundreds of rows land outside a 1e-2
        absolute tolerance (439/4096 in the original repro, 383/4096 on the
        wheel baseline used here, max_abs 2.0); keeping the partials in fp32
        brings every element inside it.

        The contract is about the partial dtype, not about which scheduler
        wins: this width is now dispatched to the group-dispatch persistent
        reduction (one program per row tile across 40 cores), which never
        splits the R axis and therefore allocates no workspace at all.  Assert
        the dtype invariant whenever the split fires, and the fp32-accumulator
        invariant when it does not, so the case keeps guarding accuracy under
        either scheduling.
        """
        x = torch.randn(4096, 8192, device="npu", dtype=torch.bfloat16)
        eager, out, code = self._compile(
            lambda t: t.sum(dim=1), x, fp32_partials=True
        )
        if "ws_ptr" in code:
            self._check_split_dtypes(out, code, "fp32", "bf16")
        else:
            # Unsplitted path: the reduction must still accumulate in fp32 and
            # must not allocate a bf16 workspace.
            self.assertIn("tl.float32", code, "no fp32 accumulator in the kernel")
            for line in self._workspace_lines(code):
                self.assertNotIn(
                    "torch.bfloat16", line, f"bf16 partial workspace: {line}"
                )
            self.assertEqual(out.dtype, torch.bfloat16)
        # Value contract from the report: holds on both schedulings.
        self._assert_close(eager, out)


if __name__ == "__main__":
    run_tests()
