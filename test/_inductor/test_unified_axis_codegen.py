import unittest

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_kernels

from torch_npu._inductor import config as npu_config
from version_mark import runIfVersion


@unittest.skipUnless(torch.npu.is_available() and npu_config.is_ascend950, "requires Ascend 950")
class TestUnifiedAxisCodegen(unittest.TestCase):
    @runIfVersion(max="2.13")
    def test_ordinary_kernel_unified_split_axis(self):
        def add(a, b):
            # Each row has the same flattened length with different input strides.
            return a[:, :3, :, :80].reshape(12, 10080) + b[:, :3, :, :96].reshape(12, 10080)

        def add_and_sum(a, b):
            return add(a, b).sum(0)

        generator = torch.Generator().manual_seed(0)
        shapes = ((4, 5, 126, 83), (4, 7, 105, 99))
        inputs = tuple(torch.randint(-8, 9, shape, generator=generator).to(torch.float16).npu() for shape in shapes)
        for fn in (add, add_and_sum):
            with self.subTest(fn=fn.__name__), config.patch(
                combo_kernels=False, compile_threads=1, force_disable_caches=True,
            ):
                expected = fn(*inputs)
                compiled = torch.compile(fn, fullgraph=True, dynamic=False)
                actual, kernels = run_and_get_kernels(compiled, *inputs)
                torch.npu.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(any(
                    "'grid_type': 'GridNpu'" in kernel
                    and "# Coordinate transformation for different expansion patterns" in kernel
                    for kernel in kernels
                ))


if __name__ == "__main__":
    unittest.main()
