# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Focused tests for physical scalar-broadcast rank on default paths.

These tests cover scalar loads in default (multi_kernel=0) BatchNorm
and reduction kernels with different final physical tile ranks.

Importing the production codegen/Inductor modules loads the backend and
mutates process-global registry state, so every test runs its real imports and
assertions in a fresh subprocess.
"""

import contextlib
import copy
import os
import re
import subprocess
import sys
import unittest
from unittest import mock

import torch
from torch import nn

import torch_npu  # noqa: F401


def _split_kernel_bodies(code):
    starts = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^def (triton_\w+)\(", code, re.M)
    ]
    out = []
    for idx, (pos, name) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(code)
        out.append((name, code[pos:end]))
    return out


def _simple_assignments(body):
    assigns = {}
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("if ", "for ", "while ", "def ", "return ")):
            continue
        m = re.match(r"^(\w+)\s*=\s*(.+)$", line)
        if m:
            assigns[m.group(1)] = m.group(2).strip()
    return assigns


def _traces_to_scalar_load(assigns, scalar_loads, operand, seen=None, depth=0):
    operand = operand.strip()
    if operand in scalar_loads:
        return True
    if depth > 12 or operand not in assigns:
        return False
    seen = set() if seen is None else seen
    if operand in seen:
        return False
    seen.add(operand)
    for ident in re.findall(r"\b([A-Za-z_]\w*)\b", assigns[operand]):
        if ident in scalar_loads or (ident in assigns and _traces_to_scalar_load(
            assigns, scalar_loads, ident, seen, depth + 1
        )):
            return True
    return False


def _assert_scalar_broadcast_rank_matches_dense(testcase, code):
    checked = 0
    for kname, body in _split_kernel_bodies(code):
        assigns = _simple_assignments(body)
        scalar_loads = set()
        broadcasts = []
        for raw in body.splitlines():
            line = raw.strip()
            m_load = re.match(r"^(\w+)\s*=\s*tl\.load\(.+\)$", line)
            if m_load and re.search(r"load\([^)]*\+\s*\(0\)\)", line):
                scalar_loads.add(m_load.group(1))
            m_bcast = re.match(
                r"^(\w+)\s*=\s*tl\.broadcast_to\((\w+),\s*\[([^\]]*)\]\)$",
                line,
            )
            if m_bcast:
                dims = [
                    part.strip()
                    for part in m_bcast.group(3).split(",")
                    if part.strip()
                ]
                broadcasts.append((m_bcast.group(1), m_bcast.group(2), dims))
        dense_ranks = {
            len(dims)
            for _dst, _src, dims in broadcasts
            if len(dims) > 1 and any(dim not in ("1", "True", "False") for dim in dims)
        }
        scalar_bcasts = [
            (dst, src, dims)
            for dst, src, dims in broadcasts
            if _traces_to_scalar_load(assigns, scalar_loads, src)
        ]
        if dense_ranks and scalar_bcasts:
            for dst, _src, dims in scalar_bcasts:
                testcase.assertIn(
                    len(dims),
                    dense_ranks,
                    f"{kname}: scalar broadcast {dst} rank {len(dims)} "
                    f"(dims={dims}) does not match dense tile ranks "
                    f"{sorted(dense_ranks)}:\n{body}",
                )
            checked += len(scalar_bcasts)
    testcase.assertGreater(
        checked, 0, "expected at least one scalar-load broadcast in a dense tile"
    )
    return checked


def _isolated_cases():
    class _IsolatedCases(unittest.TestCase):
        def _compile(self, fn, args, *, fullgraph=True, mk=0):
            import torch._dynamo.config as dynamo_config
            from torch._dynamo import reset
            from torch._inductor import config as inductor_config
            from torch._inductor.utils import run_and_get_code

            reset()
            self.addCleanup(reset)
            with contextlib.ExitStack() as stack:
                if hasattr(dynamo_config, "implicit_fallbacks"):
                    stack.enter_context(
                        dynamo_config.patch(implicit_fallbacks=False)
                    )
                if hasattr(inductor_config, "implicit_fallbacks"):
                    stack.enter_context(
                        inductor_config.patch(implicit_fallbacks=False)
                    )
                stack.enter_context(
                    inductor_config.patch(
                        {
                            "force_disable_caches": True,
                            "triton.multi_kernel": mk,
                        }
                    )
                )
                compiled = torch.compile(
                    fn,
                    fullgraph=fullgraph,
                    options={"npu_backend": "triton_experimental"},
                )
                out, codes = run_and_get_code(compiled, *args)
            if isinstance(codes, str):
                codes = [codes]
            return out, "\n".join(codes)

        def _check_multi_axis_scalar_reduction(self, shape, dims, *, promoted):
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                NPUTritonKernel,
            )

            torch.manual_seed(18)
            x = torch.rand(shape, device="npu") / 2048
            scalar = torch.tensor(1.5, device="npu")
            scalar_kernels = set()
            final_ranks = []
            original_load = NPUTritonKernel.load
            original_codegen = NPUTritonKernel.codegen_kernel

            def load(kernel, name, index):
                value = original_load(kernel, name, index)
                if kernel.inside_reduction and index == 0 and not value.mask_vars:
                    self.assertEqual(value.shape, ())
                    scalar_kernels.add(kernel)
                return value

            def codegen(kernel, *args, **kwargs):
                if kernel in scalar_kernels:
                    final_ranks.append((
                        kernel.triton_tensor_ndim(),
                        bool(kernel._npu_rtree_promoted),
                    ))
                return original_codegen(kernel, *args, **kwargs)

            def fn(t, s):
                return (t * s).sum(dim=dims)

            with (
                mock.patch.object(NPUTritonKernel, "load", load),
                mock.patch.object(NPUTritonKernel, "codegen_kernel", codegen),
            ):
                out, _ = self._compile(fn, (x, scalar), mk=0)
            torch.testing.assert_close(out, fn(x, scalar))
            self.assertIn((3 if promoted else 2, promoted), final_ranks)

        def test_large_unpromoted_multi_axis_reduction(self):
            self._check_multi_axis_scalar_reduction(
                (64, 1024, 8, 8), (0, 2, 3), promoted=False
            )

        def test_promoted_multi_axis_reduction(self):
            self._check_multi_axis_scalar_reduction(
                (17, 5, 19), (0, 2), promoted=True
            )

        def test_default_mk0_batch_norm_training_scalar_rank(self):
            torch.manual_seed(9)
            base = nn.BatchNorm2d(3).to("npu")
            x = torch.randn(2, 3, 8, 8, device="npu")
            ref_bn = copy.deepcopy(base)
            ref_x = x.clone()
            ref_bn(ref_x).sum().backward()
            bn = copy.deepcopy(base)
            run_x = x.clone()

            def f(t, m):
                m(t).sum().backward()

            _, code = self._compile(f, (run_x, bn), fullgraph=False, mk=0)
            for got, want in (
                (bn.weight.grad, ref_bn.weight.grad),
                (bn.bias.grad, ref_bn.bias.grad),
                (bn.running_mean, ref_bn.running_mean),
                (bn.running_var, ref_bn.running_var),
            ):
                self.assertIsNotNone(got)
                torch.testing.assert_close(got, want)
            _assert_scalar_broadcast_rank_matches_dense(self, code)

        def test_single_axis_reduction_with_constant_load(self):
            x = torch.rand(2, 1, 1, 8, device="npu")
            scalar = torch.tensor(1.5, device="npu")

            def fn(t, s):
                return (t + s).sum(-1)

            ref = fn(x, scalar)
            out, code = self._compile(fn, (x, scalar), mk=0)
            torch.testing.assert_close(out, ref)
            _assert_scalar_broadcast_rank_matches_dense(self, code)

    return _IsolatedCases


def _run_isolated_case(case_name):
    cases = _isolated_cases()
    suite = unittest.TestSuite([cases(case_name)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        return 0
    if result.errors:
        return 2
    return 1


def _assert_isolated_case(testcase, case_name, timeout):
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--isolated-case",
        case_name,
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    details = (
        f"isolated case {case_name} exited with {completed.returncode}\n"
        f"command: {command}\n"
        f"output:\n{completed.stdout}"
    )
    if completed.returncode == 1:
        testcase.fail(details)
    if completed.returncode != 0:
        raise RuntimeError(details)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestScalarBroadcastRankNpu(unittest.TestCase):
    def test_large_unpromoted_multi_axis_reduction(self):
        _assert_isolated_case(
            self,
            "test_large_unpromoted_multi_axis_reduction",
            timeout=1200,
        )

    def test_promoted_multi_axis_reduction(self):
        _assert_isolated_case(
            self,
            "test_promoted_multi_axis_reduction",
            timeout=1200,
        )

    def test_default_mk0_batch_norm_training_scalar_rank(self):
        _assert_isolated_case(
            self,
            "test_default_mk0_batch_norm_training_scalar_rank",
            timeout=1200,
        )

    def test_single_axis_reduction_with_constant_load(self):
        _assert_isolated_case(
            self,
            "test_single_axis_reduction_with_constant_load",
            timeout=1200,
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated-case":
        raise SystemExit(_run_isolated_case(sys.argv[2]))
    unittest.main()
