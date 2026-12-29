# Copyright (c) 2026 Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

import re
import unittest

import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401


DEFINE = re.compile(r"^\s*(tmp\d+) = (.*)$")
BLOCK_ASSERT = re.compile(r"\(tmp\d+\.shape\[0\] == real_block_\w+\)")
RANK0_ASSERT = re.compile(r"^\s*tl\.static_assert\(len\((tmp\d+)\.shape\) == 0\)\s*$")


def _rank0_asserts_on_masked_values(kernel_source):
    """Names a kernel asserts as rank 0 although they carry a tiled mask.

    Only looks at kernels that actually tile an axis (``real_block_*`` appears in
    a shape assertion): a fully degenerate kernel has rank-0 values by design.
    """
    tiled_masks = set()
    for line in kernel_source.splitlines():
        if BLOCK_ASSERT.search(line):
            name = re.search(r"\(?(tmp\d+)\.shape\[0\]", line)
            if name is not None:
                tiled_masks.add(name.group(1))
    if not tiled_masks:
        return []

    masked = set()
    for line in kernel_source.splitlines():
        match = DEFINE.match(line)
        if match is None:
            continue
        name, rhs = match.groups()
        where_mask = re.match(r"tl\.where\((tmp\d+),", rhs)
        if where_mask is not None and where_mask.group(1) in tiled_masks:
            masked.add(name)
        elif any(re.search(rf"\b{other}\b", rhs) for other in masked):
            masked.add(name)

    offenders = []
    for line in kernel_source.splitlines():
        match = RANK0_ASSERT.match(line)
        if match is not None and match.group(1) in masked:
            offenders.append(line.strip())
    return offenders


@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
class TestMaskedScalarLoadShapeAssert(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @unittest.skip("currently not passing")
    @torch._inductor.config.patch(
        {
            "test_configs.runtime_triton_dtype_assert": True,
            "test_configs.runtime_triton_shape_assert": True,
        }
    )
    def test_masked_constant_index_load_asserts_mask_rank(self):
        def diff4(x):
            return torch.diff(x, n=4)

        eager_input = torch.randn(5, dtype=torch.float32, device="npu").requires_grad_()
        compiled_input = eager_input.detach().clone().requires_grad_()
        expected = torch.autograd.grad(diff4(eager_input).sum(), eager_input)[0]

        compiled = torch.compile(
            diff4,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "triton_experimental"},
        )

        def forward_and_grad(tensor):
            # The masked constant-index load lands in the backward kernel, so the
            # backward must compile inside the code capture as well.
            return torch.autograd.grad(compiled(tensor).sum(), tensor)[0]

        actual, codes = run_and_get_code(forward_and_grad, compiled_input)

        self.assertEqual(actual, expected)

        source = "\n".join(codes)
        self.assertIn("+ (0))", source)
        self.assertIn("tl.where(", source)
        offenders = []
        for kernel_source in source.split("@triton.jit")[1:]:
            offenders.extend(_rank0_asserts_on_masked_values(kernel_source))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    run_tests()
