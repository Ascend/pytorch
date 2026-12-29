# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ensure SymInt-aware meta registrations for upsample_bilinear2d forward and backward."""

import gc
import unittest

import torch
import torch.nn.functional as F
from torch._decomp import decomposition_table, meta_table
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import torch_npu  # noqa: F401
from torch_npu._inductor._npu_meta_registration import (
    avoid_make_fallback_table,
    meta_upsample_bilinear2d_backward_npu,
    meta_upsample_bilinear2d_npu,
    npu_patch_meta,
)

aten = torch.ops.aten


class TestUpsampleBilinear2dMetaRegistration(unittest.TestCase):
    def setUp(self):
        super().setUp()
        npu_patch_meta()

    def test_meta_registration_without_polluting_decomposition_table(self):
        self.assertIn(aten.upsample_bilinear2d.default, avoid_make_fallback_table)
        self.assertIn(
            aten.upsample_bilinear2d_backward.default, avoid_make_fallback_table
        )
        self.assertIsNot(
            decomposition_table.get(aten.upsample_bilinear2d.default),
            meta_upsample_bilinear2d_npu,
        )
        self.assertIsNot(
            decomposition_table.get(aten.upsample_bilinear2d_backward.default),
            meta_upsample_bilinear2d_backward_npu,
        )
        self.assertIs(
            meta_table.get(aten.upsample_bilinear2d.default),
            meta_upsample_bilinear2d_npu,
        )
        self.assertIs(
            meta_table.get(aten.upsample_bilinear2d_backward.default),
            meta_upsample_bilinear2d_backward_npu,
        )

    def test_symint_meta_forward_and_backward(self):
        gc.collect()
        devices = ["meta", "cpu"]
        if torch.npu.is_available():
            devices.append("npu")

        for dev in devices:
            with self.subTest(device=dev):
                shape_env = ShapeEnv()
                with FakeTensorMode(shape_env=shape_env):
                    s0 = shape_env.create_symintnode(
                        shape_env.create_symbol(4, source=ConstantSource("s0")), hint=4
                    )
                    s1 = shape_env.create_symintnode(
                        shape_env.create_symbol(64, source=ConstantSource("s1")),
                        hint=64,
                    )
                    s2 = shape_env.create_symintnode(
                        shape_env.create_symbol(48, source=ConstantSource("s2")),
                        hint=48,
                    )
                    x = torch.empty((s0, 16, 32, 24), dtype=torch.float32, device=dev)
                    y = aten.upsample_bilinear2d.default(x, [s1, s2], False, None, None)
                    self.assertEqual(y.shape, (s0, 16, s1, s2))
                    self.assertEqual(y.dtype, x.dtype)

                    gx = aten.upsample_bilinear2d_backward.default(
                        y, [s1, s2], [s0, 16, 32, 24], False, None, None
                    )
                    self.assertEqual(gx.shape, (s0, 16, 32, 24))
                    self.assertEqual(gx.dtype, y.dtype)
                    if dev == "npu":
                        self.assertEqual(gx.stride(), (12288, 768, 24, 1))

    def test_npu_patch_meta_idempotent(self):
        npu_patch_meta.has_run = False
        npu_patch_meta()
        gc.collect()
        self.assertIs(
            meta_table.get(aten.upsample_bilinear2d.default),
            meta_upsample_bilinear2d_npu,
        )
        self.assertIs(
            meta_table.get(aten.upsample_bilinear2d_backward.default),
            meta_upsample_bilinear2d_backward_npu,
        )

    @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
    def test_dynamic_shapes_compile_forward_and_backward_npu(self):
        def fn(x):
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        compiled_fn = torch.compile(fn, backend="inductor", dynamic=True)
        for shape in [(2, 16, 32, 32), (4, 16, 48, 64), (7, 16, 20, 24)]:
            x_ref = torch.randn(shape, device="npu", requires_grad=True)
            x_cmp = x_ref.detach().clone().requires_grad_(True)
            y_ref = fn(x_ref)
            y_ref.sum().backward()
            y_cmp = compiled_fn(x_cmp)
            y_cmp.sum().backward()
            torch.testing.assert_close(y_cmp, y_ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(x_cmp.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
