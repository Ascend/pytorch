import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


def _reference_cast(x, **kwargs):
    # eager reference: go through the plain strided copy path by forcing a
    # contiguous intermediate so the flat fast path is bypassed.
    return x.contiguous().to(**kwargs)


class TestToCopyFlatCast(TestCase):
    def _assert_flat_cast(self, x, dtype):
        got = x.to(dtype=dtype)  # preserve_format, hits the flat fast path
        ref = _reference_cast(x, dtype=dtype)
        self.assertEqual(got.stride(), x.stride())
        self.assertEqual(got.storage_offset(), x.storage_offset())
        self.assertEqual(got.dtype, dtype)
        self.assertEqual(got, ref)

    def test_transposed_view_across_dtypes(self):
        for dtype_src, dtype_dst in [
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.int32),
        ]:
            x = torch.randn(64, 128, device="npu").to(dtype_src).transpose(0, 1)
            self._assert_flat_cast(x, dtype_dst)

    def test_permuted_view_cast(self):
        x = torch.randn(2, 3, 4, 5, device="npu").permute(0, 2, 3, 1)
        self.assertFalse(x.is_contiguous())
        self.assertEqual(x.storage_offset(), 0)
        self._assert_flat_cast(x, torch.float16)

    def test_same_dtype_copy_true(self):
        # a non-contiguous same-dtype copy must still produce a fresh,
        # equal-layout tensor rather than returning self.
        x = torch.randn(32, 64, device="npu").transpose(0, 1)
        y = x.to(copy=True)
        self.assertNotEqual(y.data_ptr(), x.data_ptr())
        self.assertEqual(y.stride(), x.stride())
        self.assertEqual(y, x)

    def test_size_one_dim_arbitrary_stride(self):
        # size-1 dimensions can carry arbitrary strides and the tensor is still
        # dense and non-overlapping; the flat copy must reproduce the reference.
        # The stride of the size-1 dim is irrelevant to is_contiguous(), so it
        # has to be the size-4 leading dim that is made non-contiguous: with
        # (8, 99, 1) the tensor is still contiguous and never reaches the
        # !self.is_contiguous() fast path this test is meant to cover.
        x = torch.randn(4, 1, 8, device="npu").as_strided((4, 1, 8), (1, 99, 4))
        self.assertFalse(x.is_contiguous())
        self.assertEqual(x.numel(), 32)
        self.assertEqual(x.storage_offset(), 0)
        self._assert_flat_cast(x, torch.float16)

    def test_zero_size_view(self):
        x = torch.randn(8, 0, 5, device="npu").transpose(0, 1)  # (0,8,5), offset 0, dense
        y = x.to(dtype=torch.float16)
        self.assertEqual(y.numel(), 0)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.stride(), x.stride())

    def test_nonzero_storage_offset_uses_strided_path(self):
        # offset != 0 falls out of the fast path; result must still be correct.
        # base[1:].transpose(0, 1) is (10, 9) with stride (1, 10) and offset 10:
        # non-overlapping and dense (so it reaches the storage_offset() check)
        # but not starting at 0. The old base[1:, 1:] form is (9, 9) with stride
        # (1, 10), which is not non-overlapping and dense at all, so it never
        # got as far as the storage_offset() == 0 gate.
        base = torch.randn(10, 10, device="npu")
        x = base[1:].transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        self.assertEqual(x.storage_offset(), 10)
        self.assertEqual(tuple(x.shape), (10, 9))
        self.assertEqual(x.stride(), (1, 10))
        y = x.to(dtype=torch.float16)
        self.assertNotEqual(y.data_ptr(), x.data_ptr())
        self.assertEqual(y.stride(), x.stride())
        self.assertEqual(y, _reference_cast(x, dtype=torch.float16))

    def test_private_format_source_falls_back(self):
        # A private format hides a padded physical layout behind the logical
        # strides, so IsOpInputBaseFormat(self) must keep such a source off the
        # flat storage copy; reading the storage linearly would pick up padding.
        #
        # torch_npu.npu.config only implements __setattr__ for this option, so
        # reading it with attribute access raises AttributeError; query the
        # option through the C API the same way npu_config does.
        option = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
        previous = option is not None and option.decode() == "enable"
        torch_npu.npu.config.allow_internal_format = True
        try:
            # Ascend950+ rejects internal formats: the option is reverted to
            # False (OptionRegister.cpp) and npu_format_cast then throws
            # aclnnNpuFormatCastCalculateSizeAndFormat, 361001. Only run where
            # the option actually took effect.
            if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"enable":
                self.skipTest("current device does not support internal formats")
            base = torch.randn(4, 4, 8, 8, device="npu")
            x = torch_npu.npu_format_cast(base, torch_npu.Format.FRACTAL_NZ)
            self.assertEqual(torch_npu.get_npu_format(x), torch_npu.Format.FRACTAL_NZ)
            y = x.to(dtype=torch.float16)
            self.assertEqual(y.dtype, torch.float16)
            self.assertEqual(y.cpu(), base.cpu().to(torch.float16))
            # x is contiguous, so it leaves the fast path at is_contiguous()
            # before the IsOpInputBaseFormat(self) guard is ever consulted. A
            # non-contiguous view of the same private-format tensor is the only
            # shape that reaches that guard; it must stay off the flat storage
            # copy and still produce the eager result.
            x_view = x.transpose(-1, -2)
            self.assertFalse(x_view.is_contiguous())
            self.assertEqual(torch_npu.get_npu_format(x_view), torch_npu.Format.FRACTAL_NZ)
            y_view = x_view.to(dtype=torch.float16)
            self.assertEqual(y_view.cpu(), base.transpose(-1, -2).cpu().to(torch.float16))
        finally:
            torch_npu.npu.config.allow_internal_format = previous

    def test_cross_device_preserve(self):
        x = torch.randn(16, 24, device="npu").transpose(0, 1)
        # NPU -> CPU
        y = x.to(device="cpu", dtype=torch.float32, non_blocking=True)
        self.assertEqual(y, x.cpu().to(torch.float32))
        self.assertEqual(y.stride(), x.cpu().stride())
        # CPU -> NPU (source is CPU, not base-format-gated)
        c = torch.randn(16, 24).transpose(0, 1)
        z = c.to(device="npu", dtype=torch.float32, non_blocking=True)
        self.assertEqual(z.cpu(), c.to(torch.float32))


if __name__ == "__main__":
    run_tests()
