import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestHiFloat4DType(TestCase):
    def test_public_dtype_bindings(self):
        # The custom dtype values are the ACL dtype ABI values plus 256.
        self.assertEqual(torch_npu.hifloat4_x2, 256 + 42)
        self.assertEqual(torch_npu.hifloat4_scale, 256 + 43)
        self.assertEqual(torch_npu.hifloat4_x2, torch_npu._C._cd.DType.hifloat4_x2)
        self.assertEqual(torch_npu.hifloat4_scale, torch_npu._C._cd.DType.hifloat4_scale)

    @SupportedDevices(['Ascend960'])
    def test_input_dtype_itemsize_validation(self):
        # The input is rejected by the wrapper before any format-cast kernel
        # runs; the error also exercises the custom dtype-to-string mapping.
        for dtype, name, storage_dtype in (
            (torch_npu.hifloat4_x2, 'hifloat4_x2', torch.float32),
            (torch_npu.hifloat4_scale, 'hifloat4_scale', torch.uint8),
        ):
            with self.subTest(dtype=name):
                tensor = torch.zeros((16, 16), dtype=storage_dtype, device='npu')
                with self.assertRaisesRegex(RuntimeError, f'torch_npu.{name}.*itemsize'):
                    torch_npu.npu_format_cast(tensor, 29, input_dtype=dtype)

    @SupportedDevices(['Ascend960'])
    def test_packed_format_cast_roundtrip(self):
        # Each uint8 holds two HiFloat4 values. Compare packed bytes so that
        # the test does not depend on a host-side HiFloat4 implementation.
        expected = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(16, 16)
        source = expected.npu()
        nz = torch_npu.npu_format_cast(source, 29, input_dtype=torch_npu.hifloat4_x2)
        restored = torch_npu.npu_format_cast(nz, 2, input_dtype=torch_npu.hifloat4_x2)
        self.assertEqual(restored.cpu(), expected)


if __name__ == '__main__':
    run_tests()
