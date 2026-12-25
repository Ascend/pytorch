import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestSetOpEarlyStart(TestCase):

    def test_invalid_input(self):
        for value in (-1, 2, "1"):
            with self.assertRaises(RuntimeError):
                torch_npu.npu.set_op_early_start(value)

    @SupportedDevices(["Ascend960"])
    def test_set_op_early_start_enable(self):
        try:
            torch_npu.npu.set_op_early_start(1)
            a = torch.randn(256, 256, device="npu")
            b = torch.randn(256, 256, device="npu")
            self.assertEqual((a + b).cpu(), a.cpu() + b.cpu())
        finally:
            torch_npu.npu.set_op_early_start(0)

    @SupportedDevices(["Ascend960"])
    def test_set_op_early_start_disable(self):
        torch_npu.npu.set_op_early_start(0)
        for _ in range(3):
            a = torch.randn(256, 256, device="npu")
            b = torch.randn(256, 256, device="npu")
            c = torch.add(a, b)
            self.assertEqual(c.shape, (256, 256))


if __name__ == "__main__":
    run_tests()
