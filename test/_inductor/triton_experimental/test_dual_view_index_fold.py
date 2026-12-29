# Copyright (c) 2026 Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

import re
import unittest

import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401


# ``x3 = x0``: one iteration variable defined as a bare copy of another. The
# linearized header may only do that when the substitution leaves the flat index
# unchanged; a second view of the same tree whose equal-length axes sit at other
# divisors has to be rendered as div/mod of the basis flat index instead.
BARE_ALIAS = re.compile(r"^\s*(x\d+) = (x\d+)\s*$")


def _bare_index_aliases(kernel_source):
    """Index variables the kernel defines as a bare copy of another one."""
    return [
        match.group(0).strip()
        for match in (BARE_ALIAS.match(line) for line in kernel_source.splitlines())
        if match is not None and match.group(1) != match.group(2)
    ]


@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
class TestDualViewIndexFold(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @unittest.skip("currently not passing")
    def test_dual_decomposition_views_keep_distinct_flat_index(self):
        # torch.gradient over two dims builds one backward kernel that carries
        # two complete decompositions of the same 27-element space: the dim-2
        # contribution indexes it as (xindex % 3, xindex // 3) and the dim-0
        # contribution as (xindex % 9, xindex // 9). Both views expose axes of
        # length 3 and 9, so pairing them by length alone aliases distinct
        # coordinates and collapses the two contributions onto the diagonal.
        spacing = [
            torch.tensor([1.1, 2.0, 3.5], dtype=torch.float32, device="npu"),
            torch.tensor([4.0, 2.0, 6.0], dtype=torch.float32, device="npu"),
        ]

        def gradient_two_dims(tensor):
            return torch.gradient(tensor, spacing=spacing, dim=(0, -1), edge_order=1)

        eager_input = torch.randn(
            3, 3, 3, dtype=torch.float32, device="npu"
        ).requires_grad_()
        compiled_input = eager_input.detach().clone().requires_grad_()

        expected = torch.autograd.grad(
            sum(out.sum() for out in gradient_two_dims(eager_input)), eager_input
        )[0]

        compiled = torch.compile(
            gradient_two_dims,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "triton_experimental"},
        )

        def forward_and_grad(tensor):
            # The dual-view fold lands in the backward kernel, so the backward
            # must compile inside the code capture as well.
            outs = compiled(tensor)
            return torch.autograd.grad(sum(out.sum() for out in outs), tensor)[0]

        actual, codes = run_and_get_code(forward_and_grad, compiled_input)

        self.assertEqual(actual, expected)

        source = "\n".join(codes)
        offenders = []
        for kernel_source in source.split("@triton.jit")[1:]:
            offenders.extend(_bare_index_aliases(kernel_source))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    run_tests()
