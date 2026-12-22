"""Combo probes and emitted kernels must agree on masked indexing.

Partitioning uses temporary kernels. A singleton is emitted through the
ordinary scheduling path, while a combo rebuilds members with shared arguments.
"""

import unittest
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401 - register the NPU device backend
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling
from torch_npu._inductor.codegen.triton_combo_kernel import NPUComboKernel
from torch_npu._inductor.codegen.triton_utils import NPUKernelType

BITS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 13, 14, 16, 19, 20, 21)

def bit_unpack(x):
    # Pointwise cat of one-bit slices.  Its lowering wraps every input in
    # ops.masked, which is what classifies the kernel as SIMD_SIMT_MIX.
    pieces = []
    for k in BITS:
        shifted = torch.ops.aten.bitwise_right_shift.Tensor_Scalar(x, k)
        value = torch.ops.aten.bitwise_and.Scalar(shifted, 1)
        pieces.append(torch.ops.aten.unsqueeze.default(value, -1))
    cat = torch.ops.aten.cat.default(pieces, -1)
    positive = torch.ops.aten.gt.Scalar(cat, 0)
    return torch.ops.prims.convert_element_type.default(positive, torch.float16)


def bit_unpack_flat(x):
    return bit_unpack(x.reshape(-1)).reshape(*x.shape, len(BITS))


def masked_and_plain(x, y):
    # The two outputs have different iteration spaces, so the compatibility
    # partition emits each of them as a singleton partition.
    return bit_unpack_flat(x), torch.sin(y) + 1


@unittest.skipUnless(torch.npu.is_available(), "NPU is required")
@unittest.skipUnless(npu_config.is_ascend950, "requires Ascend950")
class TestComboSingletonPartitionKernelType(unittest.TestCase):
    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def compile_and_record(self, fn, inputs):
        with (
            config.patch(combo_kernels=True, benchmark_combo_kernel=False, force_disable_caches=True),
            patch.object(NPUComboKernel, "horizontal_partition", wraps=NPUComboKernel.horizontal_partition) as split,
            patch.object(
                NPUTritonScheduling, "_codegen_linear_body", autospec=True,
                side_effect=NPUTritonScheduling._codegen_linear_body,
            ) as emit,
        ):
            actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
        split.assert_called_once()
        probes = list(split.call_args.kwargs["kernel_map"].values())
        emitted = [call.args[1] for call in emit.call_args_list]
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(emitted), 2)
        return actual, probes, emitted, "\n".join(sources)

    def test_singleton_partition_keeps_masked_kernel_type(self):
        x = torch.randint(0, 2**22, (388, 120), dtype=torch.int64, device="npu")
        y = torch.randn((388, 120), dtype=torch.float32, device="npu")
        actual, probes, emitted, source = self.compile_and_record(masked_and_plain, (x, y))
        expected = masked_and_plain(x, y)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1])
        self.assertEqual(source.count(".run("), 2)
        for kernels in (probes, emitted):
            kernels.sort(key=lambda kernel: kernel.features.numel)
            plain, masked = kernels
            self.assertEqual(masked.features.numel, len(BITS) * plain.features.numel)
            self.assertEqual(masked.npu_kernel_type, NPUKernelType.SIMD_SIMT_MIX)
            self.assertEqual(plain.npu_kernel_type, NPUKernelType.SIMT_TEMPLATE)
        for kernel, probe in zip(emitted, probes):
            self.assertIsNot(kernel, probe)
            self.assertIsNot(kernel.features, probe.features)
            self.assertIsNot(kernel.features.node_schedule, probe.features.node_schedule)
            self.assertTrue(kernel.allow_grouped_autotune)
            self.assertFalse(kernel.is_combo_kernel)

    def test_multi_member_partition_rebuilds_members_with_combo_arguments(self):
        def fn(a, b):
            return a.sin(), b.cos()

        inputs = tuple(torch.randn(4096, device="npu") for _ in range(2))
        actual, probes, emitted, source = self.compile_and_record(fn, inputs)
        torch.testing.assert_close(actual, fn(*inputs))
        self.assertIn("combo_grid_meta", source)
        self.assertEqual(source.count(".run("), 1)
        self.assertIs(emitted[0].args, emitted[1].args)
        for kernel in emitted:
            self.assertNotIn(kernel, probes)
            self.assertTrue(kernel.is_combo_kernel)
            self.assertFalse(kernel.allow_grouped_autotune)


if __name__ == "__main__":
    unittest.main()
