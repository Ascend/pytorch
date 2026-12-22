"""Regression for semantic masks on dynamic cat loads."""

import unittest

import torch
from torch.testing._internal.common_utils import (
    run_tests,
    TestCase,
)

import torch_npu
import torch_npu._inductor  # noqa: F401
from version_mark import runIfVersion

if not torch.npu.is_available():
    raise unittest.SkipTest("NPU is not available")

device = "npu"


class TestDynamicCatMask(TestCase):
    """filter_masks may drop a redundant axis mask, never a semantic one."""

    @runIfVersion(max="2.13")
    def test_dynamic_cat_slice_stays_in_bounds(self):
        def fn(head, tail):
            return torch.cat([head, tail], dim=1) + 1.0

        head = torch.randn(32, 200, device=device)
        tail = torch.randn(32, 56, device=device)
        torch._dynamo.mark_dynamic(head, 1)
        expected = fn(head, tail)

        try:
            compiled = torch.compile(fn, backend="inductor", dynamic=True)
            torch.testing.assert_close(compiled(head, tail), expected)

            # A second extent reuses the compiled kernel, so the guard has to
            # follow the symbol rather than the size that was traced.
            wider = torch.randn(32, 328, device=device)
            torch.testing.assert_close(compiled(wider, tail), fn(wider, tail))
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    run_tests()
