import torch
import torch_npu
import torch_npu._inductor  # noqa: F401
import triton
import triton.language as tl
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils


class TestTritonHopNpuAutocast(TestUtils):
    def test_compile_copy_kernel_under_npu_autocast(self):
        @triton.jit
        def copy_kernel(X, Y):
            offsets = tl.arange(0, 32)
            tl.store(Y + offsets, tl.load(X + offsets))

        def copy_tensor(x):
            y = torch.empty_like(x)
            copy_kernel[(1,)](x, y)
            return y

        torch.npu.set_device(0)
        x = torch.arange(32, dtype=torch.float32, device="npu")
        with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
            eager = copy_tensor(x)
            compiled = torch.compile(
                copy_tensor, backend="inductor", fullgraph=True
            )
            out = compiled(x)
        self.assertEqual(out, eager)
        self.assertEqual(out, x)


if __name__ == "__main__":
    run_tests()
