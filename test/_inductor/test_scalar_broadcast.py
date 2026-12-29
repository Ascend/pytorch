import re

import torch
import torch_npu  # noqa: F401  - registers torch.npu
import torch.nn as nn
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from torch._inductor.utils import run_and_get_code
from testutils import TestUtils


class _ScalarBroadcastModel(nn.Module):
    """[1]-shape Parameter consumed in a kernel: exercises the sympy.Integer
    scalar-index load branch plus rank>1 broadcast in the NPU triton codegen.
    Regression test for Ascend/pytorch#6902 (PerTensor scale pattern)."""

    def __init__(self, dtype=torch.float32, value=1.5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([value], dtype=dtype))

    def forward(self, x):
        return x * self.scale + self.scale


class _IndexedScaleModel(nn.Module):
    """Non-zero constant index into a small vector (sympy.Integer branch)."""

    def __init__(self, dtype=torch.float32, index=1):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([1.5, 2.5], dtype=dtype))
        self.index = index

    def forward(self, x):
        s = self.scale[self.index]
        return x * s + s


class _Int8DequantModel(nn.Module):
    """PerTensor int8 dequant pattern: (x.float() * scale).clamp(-127, 127)."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))

    def forward(self, x):
        return (x.to(torch.float32) * self.scale).clamp(-127.0, 127.0)


class _ReductionModel(nn.Module):
    """Scalar broadcast interacting with single/multi-axis reductions."""

    def __init__(self, dim, keepdim=False, value=1.5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([value], dtype=torch.float32))
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return (x * self.scale).sum(dim=self.dim, keepdim=self.keepdim) + self.scale


class TestScalarBroadcast(TestUtils):
    def _compile_and_get_code(self, model, x):
        with torch.no_grad():
            eager = model(x)
            compiled = torch.compile(model, fullgraph=True)
            out, code = run_and_get_code(compiled, x)
        self.assertTrue(isinstance(code, (list, tuple)) and len(code) > 0)
        code_str = "\n".join(code)
        if out.dtype in (torch.bfloat16, torch.float16):
            torch.testing.assert_close(out, eager, atol=2**-6, rtol=2**-6)
        else:
            torch.testing.assert_close(out, eager)
        return out, code_str

    @parametrize("shape", [(64,), (16, 128), (17, 131), (4, 8, 32)])
    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_scalar_parameter_broadcast(self, shape, dtype):
        model = _ScalarBroadcastModel(dtype=dtype, value=1.5).to("npu").eval()
        x = torch.randn(shape, dtype=dtype, device="npu")
        out, code = self._compile_and_get_code(model, x)
        self.assertIn("tl.arange(0,1)", code)
        self.assertNotIn("tl.broadcast_to(", code)
        if len(shape) == 1:
            # 1D kernel: scalar load is already the right rank, no redundant reshape.
            self.assertIsNone(re.search(r"tl\.reshape\([^)]*\[1\s*\]", code))

    @parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_nonzero_scalar_index(self, dtype):
        model = _IndexedScaleModel(dtype=dtype, index=1).to("npu").eval()
        x = torch.randn((17, 131), dtype=dtype, device="npu")
        out, code = self._compile_and_get_code(model, x)
        self.assertIn("tl.arange(0,1)", code)
        self.assertIn("(1)", code)
        self.assertNotIn("tl.broadcast_to(", code)

    @parametrize("shape", [(16, 128), (17, 131)])
    def test_int8_dequant_pattern(self, shape):
        model = _Int8DequantModel().to("npu").eval()
        x = torch.randint(-128, 127, shape, dtype=torch.int8, device="npu")
        out, code = self._compile_and_get_code(model, x)
        self.assertIn("tl.arange(0,1)", code)
        self.assertNotIn("tl.broadcast_to(", code)

    @parametrize(
        "shape,dim,keepdim",
        [
            ((16, 128), 1, False),
            ((16, 128), 1, True),
            ((16, 128), 0, False),
            ((4, 8, 16), 2, False),
        ],
    )
    def test_single_axis_reduction_rank2_reshape(self, shape, dim, keepdim):
        model = _ReductionModel(dim=dim, keepdim=keepdim).to("npu").eval()
        x = torch.randn(shape, dtype=torch.float32, device="npu")
        out, code = self._compile_and_get_code(model, x)
        self.assertIn("tl.arange(0,1)", code)
        # rank-2 target reshape exercises the scalar-index broadcast path
        self.assertRegex(code, r"tl\.reshape\([^)]*\[1,\s*1\s*\]")
        self.assertNotIn("tl.broadcast_to(", code)

    @parametrize(
        "shape,dim,keepdim",
        [
            ((4, 8, 16), (0, 2), False),
            ((4, 8, 16), (0, 2), True),
            ((2, 4, 6, 8), (1, 3), False),
        ],
    )
    def test_multi_axis_reduction_rank1_layout(self, shape, dim, keepdim):
        model = _ReductionModel(dim=dim, keepdim=keepdim).to("npu").eval()
        x = torch.randn(shape, dtype=torch.float32, device="npu")
        out, code = self._compile_and_get_code(model, x)
        self.assertIn("tl.arange(0,1)", code)
        # multi-axis reduction is flattened to 1D: scalar must not become rank 2
        self.assertIsNone(re.search(r"tl\.reshape\([^)]*\[1,\s*1\s*\]", code))
        self.assertNotIn("tl.broadcast_to(", code)


instantiate_parametrized_tests(TestScalarBroadcast)

if __name__ == "__main__":
    run_tests()
