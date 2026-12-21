# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ensure meta-only aten.index_put.default registration does not pollute decomposition_table (#6966).

``meta_index_put_patch`` returns ``self.new_empty(self.shape)`` for Meta/FakeTensor
shape inference only. Registering it without ``avoid_fallback_flag=True`` wrote it
into PyTorch's global ``torch._decomp.decomposition_table[aten.index_put.default]``,
causing decomposition checks (e.g. ``test_decomp.py`` on ``__getitem__`` backward and
``interpolate(mode='trilinear')`` backward) to receive uninitialized memory on real
CPU and NPU tensors.
"""

import unittest

import torch
import torch.nn.functional as F
from torch._decomp import decomposition_table, meta_table
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.utils._python_dispatch import TorchDispatchMode

import torch_npu  # noqa: F401
from torch_npu._inductor._npu_meta_registration import (
    avoid_make_fallback_table,
    meta_index_put_patch,
    npu_patch_meta,
)

aten = torch.ops.aten


class _DecompTableMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        decomp = decomposition_table.get(func)
        if decomp is not None:
            return decomp(*args, **kwargs)
        return func(*args, **kwargs)


class TestIndexPutMetaRegistration(TestCase):
    def setUp(self):
        super().setUp()
        npu_patch_meta()

    def test_index_put_meta_not_in_decomposition_table(self):
        self.assertIn(aten.index_put.default, avoid_make_fallback_table)
        self.assertIsNot(
            decomposition_table.get(aten.index_put.default),
            meta_index_put_patch,
        )
        self.assertIs(meta_table.get(aten.index_put.default), meta_index_put_patch)

    def test_index_put_meta_tensor_shape(self):
        x = torch.empty((5, 5, 5), dtype=torch.bfloat16, device="meta")
        idx = [torch.empty((2,), dtype=torch.long, device="meta")]
        val = torch.empty((2, 5, 5), dtype=torch.bfloat16, device="meta")
        out = aten.index_put.default(x, idx, val, True)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, x.dtype)
        self.assertEqual(out.device.type, "meta")

    def test_getitem_backward_cpu_bfloat16_under_decomp_mode(self):
        torch.manual_seed(0)
        x_ref = torch.randn(5, 5, 5, dtype=torch.bfloat16, requires_grad=True)
        grad_out = torch.randn(2, 5, 5, dtype=torch.bfloat16)
        x_ref[[1, 2]].backward(grad_out)

        x_decomp = x_ref.detach().clone().requires_grad_(True)
        with _DecompTableMode():
            x_decomp[[1, 2]].backward(grad_out)

        self.assertEqual(x_decomp.grad, x_ref.grad)

    @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
    def test_interpolate_trilinear_backward_npu_float16_under_decomp_mode(self):
        torch.manual_seed(0)
        x_ref = torch.randn(2, 3, 4, 4, 4, dtype=torch.float16, device="npu", requires_grad=True)
        grad_out = torch.randn(2, 3, 6, 6, 6, dtype=torch.float16, device="npu")
        y_ref = F.interpolate(x_ref, size=(6, 6, 6), mode="trilinear", align_corners=False)
        y_ref.backward(grad_out)

        x_decomp = x_ref.detach().clone().requires_grad_(True)
        with _DecompTableMode():
            y_decomp = F.interpolate(x_decomp, size=(6, 6, 6), mode="trilinear", align_corners=False)
            y_decomp.backward(grad_out)

        torch.testing.assert_close(y_decomp, y_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(x_decomp.grad, x_ref.grad, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    run_tests()
