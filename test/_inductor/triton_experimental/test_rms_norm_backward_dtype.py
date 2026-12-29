# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor.decomposition import select_decomp_table
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu._inductor  # noqa: F401


@unittest.skipUnless(
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "triton_experimental",
    "requires the triton_experimental backend",
)
class TestRmsNormBackwardDtype(TestCase):
    def test_backward_preserves_input_dtype(self):
        backward = select_decomp_table()[torch.ops.npu.npu_rms_norm_backward.default]
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in ((16, 64), (2, 8, 64)):
                with self.subTest(dtype=dtype, shape=shape):
                    x = torch.empty(shape, dtype=dtype, device="meta")
                    weight = x.new_empty((shape[-1],))
                    rstd = x.new_empty((*shape[:-1], 1), dtype=torch.float32)
                    dx, dgamma = backward(torch.empty_like(x), x, weight, rstd)
                    self.assertEqual(dx.dtype, x.dtype)
                    self.assertEqual(dx.shape, x.shape)
                    self.assertEqual(dgamma.dtype, torch.float32)
                    self.assertEqual(dgamma.shape, weight.shape)


if __name__ == "__main__":
    run_tests()
