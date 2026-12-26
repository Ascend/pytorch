import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils


class TestDtypeOptimalPass(TestUtils):
    def op_calc(self, indices, offsets):
        offsets = offsets.to(dtype=indices.dtype)
        return indices, offsets

    @parametrize("shape", [(3,)])
    @parametrize("dtype", ["int64"])
    def test_compile_cases(self, shape, dtype):
        indices = torch.tensor([1, 2, 3], dtype=torch.int64, device="npu")
        offsets = torch.tensor([0, 1, 3], dtype=torch.int32, device="npu")

        torch._dynamo.reset()
        compiled = torch.compile(self.op_calc, backend="inductor")
        with torch.no_grad():
            out_indices, out_offsets = compiled(indices, offsets)
        self.assertEqual(out_indices.dtype, out_offsets.dtype)


instantiate_parametrized_tests(TestDtypeOptimalPass)

if __name__ == "__main__":
    run_tests()
