"""A singleton combo partition must keep its provisional kernel's classification.

``_combo_partition_builders()`` creates one provisional kernel per sub-kernel to
decide the horizontal partition.  Building it also generates the LoopBody
indexing, and the masked/indirect classification that selects ``npu_kernel_type``
only runs when that indexing is first generated.  A singleton partition used to
rebuild its kernel from the cached indexing, so the rebuilt kernel kept the
``SIMT_TEMPLATE`` default although the provisional kernel had been classified as
``SIMD_SIMT_MIX``.  The partition now clears transformed indexing, regenerates schedule/tiling/features,
and constructs an ordinary kernel under its own context.

A graph with a single fusible node is compiled without combo kernels, so every
test uses at least two combinable nodes.
"""

import unittest
from collections import namedtuple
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

Partition = namedtuple("Partition", "size kernel provisional numel")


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
    # Same [outer_numel, 15] iteration space as the recommendation models.
    return bit_unpack(x.reshape(-1)).reshape(*x.shape, len(BITS))


def masked_and_plain(x, y):
    # The two outputs have different iteration spaces, so the compatibility
    # partition emits each of them as a singleton partition.
    return bit_unpack_flat(x), torch.sin(y) + 1


class PartitionRecorder:
    """Collects provisional sub-kernels and the kernels that finally emit them."""

    def __init__(self):
        self.provisional = []
        self.partitions = []

    def __enter__(self):
        create_kernel = NPUComboKernel.create_triton_kernel
        generate_partition = NPUTritonScheduling._generate_combo_partition

        def observe_create(*args, **kwargs):
            kernel = create_kernel(*args, **kwargs)
            self.provisional.append(kernel)
            return kernel

        def observe_generate(
            scheduling, members, subkernel_map, node_schedule_map, *args
        ):
            source, kernel = generate_partition(
                scheduling, members, subkernel_map, node_schedule_map, *args
            )
            self.partitions.append(
                Partition(
                    size=len(members),
                    kernel=kernel,
                    provisional=[subkernel_map[member] for member in members],
                    numel=node_schedule_map[members[0]].numel,
                )
            )
            return source, kernel

        self._patches = (
            patch.object(
                NPUComboKernel, "create_triton_kernel", side_effect=observe_create
            ),
            patch.object(
                NPUTritonScheduling, "_generate_combo_partition", observe_generate
            ),
        )
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc_info):
        for item in reversed(self._patches):
            item.stop()


@unittest.skipUnless(torch.npu.is_available(), "NPU is required")
@unittest.skipUnless(npu_config.is_ascend950, "requires Ascend950")
class TestComboSingletonPartitionKernelType(unittest.TestCase):
    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def compile_with_recorder(self, fn, inputs):
        # Scheduling runs in this process; asynchronous compilation stays at 8 workers.
        with (
            PartitionRecorder() as recorder,
            config.patch(
                combo_kernels=True, force_disable_caches=True, compile_threads=8
            ),
        ):
            actual, _ = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
        return actual, recorder

    def compile_masked_and_plain(self):
        x = torch.randint(0, 2**22, (388, 120), dtype=torch.int64).npu()
        y = torch.randn((388, 120), dtype=torch.float32).npu()
        actual, recorder = self.compile_with_recorder(masked_and_plain, (x, y))
        expected = masked_and_plain(x, y)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1])
        self.assertEqual([partition.size for partition in recorder.partitions], [1, 1])
        # The bit-unpack output has 15 times the elements of the plain output.
        masked, plain = sorted(
            recorder.partitions, key=lambda partition: partition.numel, reverse=True
        )
        self.assertEqual(masked.numel, 15 * plain.numel)
        return masked, plain

    def test_singleton_partition_keeps_masked_kernel_type(self):
        masked, plain = self.compile_masked_and_plain()
        self.assertEqual(
            masked.provisional[0].npu_kernel_type, NPUKernelType.SIMD_SIMT_MIX
        )
        self.assertEqual(masked.kernel.npu_kernel_type, NPUKernelType.SIMD_SIMT_MIX)
        # A singleton without masked/indirect ops keeps the default type.
        self.assertEqual(
            plain.provisional[0].npu_kernel_type, NPUKernelType.SIMT_TEMPLATE
        )
        self.assertEqual(plain.kernel.npu_kernel_type, NPUKernelType.SIMT_TEMPLATE)

    def test_singleton_partition_rebuilds_kernel_and_features(self):
        masked, plain = self.compile_masked_and_plain()
        for partition in (masked, plain):
            self.assertIsNot(partition.kernel, partition.provisional[0])
            self.assertIsNot(
                partition.kernel.features, partition.provisional[0].features
            )
            self.assertIsNot(
                partition.kernel.features.node_schedule,
                partition.provisional[0].features.node_schedule,
            )
            self.assertTrue(partition.kernel.allow_grouped_autotune)
            self.assertFalse(getattr(partition.kernel, "combo_multi_axis", False))

    def test_multi_member_partition_keeps_provisional_kernels(self):
        def fn(a, b):
            return a.sin(), b.cos()

        a, b = (torch.randn(4096, device="npu") for _ in range(2))
        actual, recorder = self.compile_with_recorder(fn, (a, b))
        torch.testing.assert_close(actual, fn(a, b))
        self.assertEqual([partition.size for partition in recorder.partitions], [2])
        kernel, provisional = (
            recorder.partitions[0].kernel,
            recorder.partitions[0].provisional,
        )
        self.assertIsInstance(kernel, NPUComboKernel)
        self.assertEqual(len(kernel.sub_kernels), 2)
        for emitted, created in zip(kernel.sub_kernels, provisional):
            self.assertIs(emitted, created)


if __name__ == "__main__":
    unittest.main()
