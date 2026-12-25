import torch

from torch_npu.testing.testcase import TestCase, run_tests


def _cpu_strides(shape, memory_format):
    # torch.empty on CPU goes through the same c10 stride helpers, so it is the
    # reference for the channels_last stride contract.
    return tuple(torch.empty(shape, memory_format=memory_format).stride())


class TestEmptyMemoryFormat(TestCase):
    def test_empty_channels_last_matches_stride_contract(self):
        for shape in [(2, 4, 5, 6), (2, 1, 5, 6), (9, 5, 2, 1), (2, 4, 1, 1)]:
            with self.subTest(shape=shape):
                t = torch.empty(shape, device="npu", memory_format=torch.channels_last)
                self.assertEqual(t.stride(), _cpu_strides(shape, torch.channels_last))
                self.assertTrue(t.is_contiguous(memory_format=torch.channels_last))

    def test_empty_channels_last_3d_matches_stride_contract(self):
        for shape in [(2, 3, 4, 5, 6), (2, 3, 1, 1, 1)]:
            with self.subTest(shape=shape):
                t = torch.empty(shape, device="npu", memory_format=torch.channels_last_3d)
                self.assertEqual(t.stride(), _cpu_strides(shape, torch.channels_last_3d))
                self.assertTrue(t.is_contiguous(memory_format=torch.channels_last_3d))

    def test_empty_contiguous_unchanged(self):
        # The default/explicit contiguous path must keep allocating canonical
        # suffix-product strides.
        for shape in [(2, 4, 5, 6), (9, 5, 2, 1), (3,)]:
            with self.subTest(shape=shape):
                self.assertEqual(
                    torch.empty(shape, device="npu").stride(), _cpu_strides(shape, torch.contiguous_format)
                )
                self.assertEqual(
                    torch.empty(shape, device="npu", memory_format=torch.contiguous_format).stride(),
                    _cpu_strides(shape, torch.contiguous_format),
                )

    def test_empty_preserve_format_still_rejected(self):
        # Preserve is not a concrete layout for a fresh allocation; it must stay
        # rejected so the relaxation above cannot be read as "any format".
        with self.assertRaisesRegex(RuntimeError, "MemoryFormat"):
            torch.empty((2, 4, 5, 6), device="npu", memory_format=torch.preserve_format)

    def test_channels_last_input_reaches_tensor_iterator_fast_setup(self):
        # Regression: a 4D channels-last-contiguous input makes
        # TensorIterator::fast_set_up pick FastSetupType::CHANNELS_LAST, which
        # allocates the output through at::empty(..., ChannelsLast). lgamma has
        # no NPU kernel, so its structured meta builds that iterator on the NPU
        # tensor and used to raise
        # "Only c10::MemoryFormat::Contiguous is supported for creating a npu
        # tensor" before computing anything.
        #
        # (9, 5, 2, 1) / (10, 1, 5, 1) is the intermediate layout upstream
        # mvlgamma(p=1) produces for a strided 3D input: the trailing size-1 dim
        # makes is_contiguous(channels_last) true even though the strides are not
        # the channels-last formula for a non-degenerate shape.
        shape, stride = (9, 5, 2, 1), (10, 1, 5, 1)
        cpu = torch.empty_strided(shape, stride, dtype=torch.float32)
        cpu.copy_(torch.arange(cpu.numel(), dtype=torch.float32).reshape(shape).add(2.0))
        self.assertTrue(cpu.is_contiguous(memory_format=torch.channels_last))
        self.assertFalse(cpu.is_contiguous())

        npu = torch.empty_strided(shape, stride, dtype=torch.float32, device="npu")
        npu.copy_(cpu)
        self.assertEqual(npu.stride(), stride)
        self.assertEqual(npu.cpu(), cpu)

        self.assertEqual(torch.lgamma(npu).cpu(), torch.lgamma(cpu))
        self.assertEqual(torch.sum(torch.lgamma(npu), dim=-1).cpu(), torch.sum(torch.lgamma(cpu), dim=-1))

    def test_non_channels_last_strided_input_unaffected(self):
        # Discriminating control: the same strided input with a trailing dim of
        # size 3 is not classified channels-last, so it never took the rejected
        # allocation and must keep working exactly as before.
        shape, stride = (9, 5, 2, 3), (30, 3, 15, 1)
        cpu = torch.empty_strided(shape, stride, dtype=torch.float32)
        cpu.copy_(torch.arange(cpu.numel(), dtype=torch.float32).reshape(shape).add(3.0))
        self.assertFalse(cpu.is_contiguous(memory_format=torch.channels_last))

        npu = torch.empty_strided(shape, stride, dtype=torch.float32, device="npu")
        npu.copy_(cpu)
        self.assertEqual(torch.lgamma(npu).cpu(), torch.lgamma(cpu))


if __name__ == "__main__":
    run_tests()
