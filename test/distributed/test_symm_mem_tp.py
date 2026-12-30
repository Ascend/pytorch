import unittest

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import run_tests

from torch_npu.distributed import symm_mem


@unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
class TestSymmMemTP(MultiProcContinuousTest):
    device_type = "npu"
    world_size = 2

    @classmethod
    def backend_str(cls, device=None):
        return "hccl"

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        torch.npu.set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    def test_fused_ops(self):
        group_name = dist.group.WORLD.group_name
        device = torch.device("npu", self.rank)
        a = torch.arange(24, dtype=torch.float32, device=device).view(2, 3, 4)
        a += self.rank
        b = torch.arange(16, dtype=a.dtype, device=device).view(4, 4)

        gathered, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            a, [b, b + 1], 1, group_name
        )
        expected_a = torch.cat([a - self.rank + rank for rank in range(2)], dim=1)
        self.assertEqual(gathered, expected_a)
        self.assertEqual(outputs, [expected_a @ b, expected_a @ (b + 1)])
        no_a, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            a, [b], 1, group_name, return_A=False
        )
        self.assertIsNone(no_a)
        self.assertEqual(outputs, [expected_a @ b])

        scattered = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            a, b, "sum", 2, group_name
        )
        expected_sum = (2 * (a - self.rank) + 1) @ b
        self.assertEqual(scattered, expected_sum.chunk(2, dim=2)[self.rank])

    def test_register_idempotent(self):
        self.assertTrue(symm_mem.register_npu_symm_mem_ops())
        lib_before = symm_mem._lib
        self.assertIsNotNone(lib_before)
        self.assertTrue(symm_mem.register_npu_symm_mem_ops())
        self.assertIs(symm_mem._lib, lib_before)
        for name in ("fused_all_gather_matmul", "fused_matmul_reduce_scatter"):
            self.assertTrue(
                torch._C._dispatch_has_kernel_for_dispatch_key(
                    f"symm_mem::{name}", "PrivateUse1"
                )
            )


if __name__ == "__main__":
    run_tests()
