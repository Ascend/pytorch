import torch

from torch_npu.testing.testcase import TestCase, run_tests


def _expected_strides(shape, memory_format):
    # torch.empty on CPU goes through the same c10 stride helpers the CUDA
    # kernels use, so it is the reference for the channels_last contract.
    return tuple(torch.empty(shape, memory_format=memory_format).stride())


class TestToCopyMemoryFormat(TestCase):
    def test_to_channels_last_matches_stride_contract(self):
        x = torch.randn(2, 4, 5, 6, device="npu")
        y = x.to(memory_format=torch.channels_last)
        self.assertEqual(y.stride(), _expected_strides((2, 4, 5, 6), torch.channels_last))
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(y, x)
        # converting again keeps values and layout stable
        again = y.to(memory_format=torch.channels_last)
        self.assertEqual(again.stride(), y.stride())
        self.assertEqual(again, x)

    def test_to_channels_last_3d_matches_stride_contract(self):
        x = torch.randn(2, 3, 4, 5, 6, device="npu")
        y = x.to(memory_format=torch.channels_last_3d)
        self.assertEqual(y.stride(), _expected_strides((2, 3, 4, 5, 6), torch.channels_last_3d))
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))
        self.assertEqual(y, x)

    def test_to_channels_last_degenerate_dims_match_contract(self):
        # size-1 and size-0 dimensions collapse strides differently from the
        # generic formula; the contract must hold for those shapes too.
        for shape in [(2, 1, 5, 6), (2, 4, 1, 1), (2, 4, 0, 6), (2, 0, 5, 6)]:
            with self.subTest(shape=shape):
                x = torch.randn(shape, device="npu") if all(d > 0 for d in shape) else torch.empty(shape, device="npu")
                y = x.to(memory_format=torch.channels_last)
                self.assertEqual(y.stride(), _expected_strides(shape, torch.channels_last))
                self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
        for shape in [(2, 1, 4, 5, 6), (2, 3, 1, 1, 1), (2, 3, 0, 5, 6)]:
            with self.subTest(shape=shape):
                x = torch.randn(shape, device="npu") if all(d > 0 for d in shape) else torch.empty(shape, device="npu")
                y = x.to(memory_format=torch.channels_last_3d)
                self.assertEqual(y.stride(), _expected_strides(shape, torch.channels_last_3d))
                self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))

    def test_to_channels_last_with_dtype_conversion(self):
        x = torch.randn(2, 4, 5, 6, device="npu")
        y = x.to(dtype=torch.float16, memory_format=torch.channels_last)
        self.assertEqual(y.dtype, torch.float16)
        self.assertEqual(y.stride(), (120, 1, 24, 4))
        # fp16 round-trip is not bit-exact against x, so compare against the
        # plain dtype cast: same rounding, only the layout differs.
        self.assertEqual(y.float(), x.to(torch.float16).float())

    def test_to_channels_last_cross_device_matches_contract(self):
        # NPU -> CPU and CPU -> NPU keep the same strides as the device-local
        # conversion and the upstream contract.
        x = torch.randn(2, 4, 5, 6, device="npu")
        y = x.to(device="cpu", memory_format=torch.channels_last)
        self.assertEqual(y.stride(), _expected_strides((2, 4, 5, 6), torch.channels_last))
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(y, x.cpu())
        z = y.npu(memory_format=torch.channels_last)
        self.assertEqual(z.stride(), _expected_strides((2, 4, 5, 6), torch.channels_last))
        self.assertTrue(z.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(z, x)

    def test_to_channels_last_rank_mismatch_raises(self):
        # _to_copy validates the rank itself instead of leaking a confusing
        # error from the NPU empty path, mirroring the upstream message.
        x = torch.randn(2, 3, 4, device="npu")
        with self.assertRaisesRegex(RuntimeError, "required rank 4 tensor to use channels_last format"):
            x.to(memory_format=torch.channels_last)
        y = torch.randn(2, 3, 4, 5, device="npu")
        with self.assertRaisesRegex(RuntimeError, "required rank 5 tensor to use channels_last_3d format"):
            y.to(memory_format=torch.channels_last_3d)

    def test_to_preserve_and_contiguous_keep_current_behavior(self):
        x = torch.randn(2, 4, 5, 6, device="npu")
        p = x.to(memory_format=torch.preserve_format)
        self.assertTrue(p.is_contiguous())
        c = x.to(memory_format=torch.contiguous_format)
        self.assertTrue(c.is_contiguous())
        self.assertEqual(c, x)


if __name__ == "__main__":
    run_tests()
