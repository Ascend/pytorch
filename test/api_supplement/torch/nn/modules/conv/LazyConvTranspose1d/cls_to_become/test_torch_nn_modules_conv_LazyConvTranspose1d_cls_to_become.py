# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.modules.conv.LazyConvTranspose1d.cls_to_become 接口功能正确性
API 名称：torch.nn.modules.conv.LazyConvTranspose1d.cls_to_become
API 签名：cls_to_become: type[torch.nn.ConvTranspose1d]（LazyModuleMixin 类属性，覆写为 nn.ConvTranspose1d）

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | cls_to_become 非 None 且恰为 nn.ConvTranspose1d | 已覆盖（attribute_value） |
| 枚举选项 | 不涉及枚举参数 | 不适用（类属性无枚举值） |
| 参数类型 | 属性值为类对象；issubclass 为 nn.Module 子类 | 已覆盖（attribute_value） |
| 传参与不传参 | 类属性访问；实例 dry run 前向后按该属性转换 | 已覆盖（instance_converts_after_dry_run） |
| 等价类/边界值 | bias=False；目标类无属性；float16 dtype | 已覆盖（bias_false / target_class_no_cls / dtype_variant） |
| 等价类/边界值 | 2D 无 batch 输入；groups>1 | 已覆盖（unbatched_2d / groups_greater_than_one） |
| 正常传参场景 | 物化、权重形状、输出 CPU Golden；load_state_dict 预物化后首次前向转换 | 已覆盖（instance_converts / load_state_dict_pre_materializes） |
| 异常传参场景 | 转换路径拒绝：groups 不整除 ValueError、非法秩 RuntimeError，模块保持 lazy | 已覆盖（groups_not_divisible / invalid_rank） |
| 异常传参场景 | UninitializedParameter.shape 的 RuntimeError（参数未物化状态，非转换路径） | 已覆盖（pre_conversion_uninitialized_state） |
| 混合设备类型 | 设备构造+前向，参数与输出落设备，输出与 CPU Golden 对照 | 已覆盖（instance_converts / dtype_variant / unbatched_2d / groups_greater_than_one） |
| 状态/幂等 | 转换前 lazy 状态；initialize_parameters 只物化；重复 forward 稳定 | 已覆盖（pre_conversion / initialize_parameters / repeated_forward） |

未覆盖项及原因：
- 枚举选项不适用：cls_to_become 是类属性，无枚举取值。
- 未覆盖 stride/padding/dilation 非默认组合：cls_to_become 的契约面是类型转换机制，
  卷积参数组合属于 ConvTranspose1d 前向契约，不在本 API 覆盖目标内。
- 未覆盖 float64 变体：Ascend 910B4 的 conv_transpose1d 不支持 double（aclnnConvolution 161002），
  属平台算子精度限制而非 cls_to_become 契约面；float16 变体已覆盖 dtype 传播路径。

注意：cls_to_become 的可观测语义是「lazy 模块首次前向物化后 __class__ 变为目标类」，
     用例以 type(instance) identity 断言验证转换发生；前向浮点输出以同权重
     F.conv_transpose1d CPU 结果为 Golden，因 NPU 转置卷积 kernel 累加顺序差异，
     放宽为 rtol=1e-2/atol=1e-3 以隔离接线错误与 kernel 精度。float16 用例的
     Golden 同样以 float16 计算（同 dtype），容差只吸收 kernel 累加顺序差异。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"

DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = "cuda"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLazyConvTranspose1dClsToBecome(TestCase):
    """Comprehensive cases for LazyConvTranspose1d.cls_to_become (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_cls_to_become_attribute_value(self):
        """LazyConvTranspose1d.cls_to_become is exactly torch.nn.ConvTranspose1d."""
        self.assertIs(torch.nn.modules.conv.LazyConvTranspose1d.cls_to_become,
                      torch.nn.ConvTranspose1d)
        self.assertTrue(issubclass(
            torch.nn.modules.conv.LazyConvTranspose1d.cls_to_become,
            torch.nn.Module))

    def test_target_class_has_no_cls_to_become(self):
        """The target ConvTranspose1d class itself does not carry cls_to_become."""
        self.assertFalse(hasattr(torch.nn.ConvTranspose1d, "cls_to_become"))

    def test_instance_converts_after_dry_run(self):
        """One dry-run forward materializes params and swaps __class__ to ConvTranspose1d."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, device=self.device)
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        x = torch.randn(2, 8, 5, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertFalse(hasattr(m, "cls_to_become"))
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertNotIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(m.in_channels, 8)
        self.assertEqual(tuple(m.weight.shape), (8, 4, 3))
        self.assertEqual(m.weight.device.type, self.device_name)
        self.assertEqual(tuple(out.shape), (2, 4, 7))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        # NPU conv_transpose1d kernel accumulates differently from CPU (observed
        # abs deviation <= 3e-4 at O(1) outputs); loosen the tolerance so the
        # check isolates conversion/wiring errors instead of kernel precision.
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_bias_false_variant_still_converts(self):
        """A bias-free lazy ConvTranspose1d also converts after the dry run."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, bias=False,
                                                      device=self.device)
        self.assertIsNone(m.bias)
        x = torch.randn(1, 8, 5, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertIsNone(m.bias)
        self.assertEqual(tuple(out.shape), (1, 4, 7))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), None)
        # Same kernel-precision tolerance as the biased variant above.
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_pre_conversion_uninitialized_state(self):
        """Before any forward the module is lazy: uninitialized params, shape access rejected."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(6, 3, device=self.device)
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertIs(m.cls_to_become, torch.nn.ConvTranspose1d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(m.in_channels, 0)
        self.assertEqual(m.out_channels, 6)
        # UninitializedParameter documents that shape access must fail until forward.
        with self.assertRaisesRegex(RuntimeError, "uninitialized"):
            _ = m.weight.shape
        x = torch.randn(1, 5, 4, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertFalse(hasattr(m, "has_uninitialized_params"))
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(out.device.type, self.device_name)

    def test_initialize_parameters_materializes_without_class_swap(self):
        """initialize_parameters materializes params but the class swap only happens in forward."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(6, 3, device=self.device)
        x = torch.randn(1, 5, 4, device=self.device)
        m.initialize_parameters(x)
        # Materialization is separable from the cls_to_become swap.
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertFalse(m.has_uninitialized_params())
        self.assertEqual(m.in_channels, 5)
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(tuple(m.weight.shape), (5, 6, 3))
        self.assertEqual(tuple(m.bias.shape), (6,))
        self.assertEqual(m.weight.device.type, self.device_name)
        # The subsequent forward still performs the pending class swap.
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertEqual(tuple(out.shape), (1, 6, 6))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_repeated_forward_after_conversion_is_stable(self):
        """After the first conversion repeated forwards keep the class and the same params."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(3, 2, device=self.device)
        x = torch.randn(2, 4, 6, device=self.device)
        out1 = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertEqual(out1.device.type, self.device_name)
        weight, bias = m.weight, m.bias
        out2 = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertIs(m.weight, weight)
        self.assertIs(m.bias, bias)
        self.assertEqual(tuple(m.weight.shape), (4, 3, 2))
        # Both lazy hooks are removed once the module has been fully initialized.
        self.assertFalse(hasattr(m, "_initialize_hook"))
        self.assertFalse(hasattr(m, "_load_hook"))
        self.assertEqual(out2.device.type, self.device_name)
        torch.testing.assert_close(out2.detach().cpu(), out1.detach().cpu())
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(out2.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_dtype_variant_converts_and_keeps_dtype(self):
        """A float16 lazy module materializes float16 params and converts on forward."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(3, 2, dtype=torch.float16,
                                                      device=self.device)
        self.assertEqual(m.weight.dtype, torch.float16)
        x = torch.randn(1, 4, 5, dtype=torch.float16, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertEqual(m.weight.dtype, torch.float16)
        self.assertEqual(m.bias.dtype, torch.float16)
        self.assertEqual(m.weight.device.type, self.device_name)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(tuple(out.shape), (1, 3, 6))
        self.assertEqual(out.device.type, self.device_name)
        # Golden is computed in the same float16 dtype on CPU; the tolerance only
        # absorbs the different kernel accumulation order, not a dtype mismatch.
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_groups_not_divisible_raises_and_stays_lazy(self):
        """in_channels not divisible by groups raises ValueError and keeps the module lazy."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, groups=2,
                                                      device=self.device)
        # 5 inferred input channels are not divisible by groups=2.
        with self.assertRaisesRegex(ValueError, "divisible by groups"):
            m(torch.randn(1, 5, 4, device=self.device))
        # A failed initialization must not remove the hooks nor swap the class.
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertTrue(hasattr(m, "_initialize_hook"))
        self.assertTrue(hasattr(m, "_load_hook"))
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        # A later valid input still completes the pending conversion.
        out = m(torch.randn(1, 4, 4, device=self.device))
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertEqual(tuple(m.weight.shape), (4, 2, 3))
        self.assertEqual(tuple(out.shape), (1, 4, 6))
        self.assertEqual(out.device.type, self.device_name)

    def test_invalid_rank_raises_and_stays_lazy(self):
        """A 4D input to a 1D transposed lazy conv is rejected with RuntimeError."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, device=self.device)
        # 1D convs accept only 2D (unbatched) or 3D (batched) inputs.
        with self.assertRaisesRegex(RuntimeError, "Expected 2D .* or 3D"):
            m(torch.randn(2, 4, 8, 5, device=self.device))
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertTrue(hasattr(m, "_initialize_hook"))

    def test_unbatched_2d_input_infers_in_channels(self):
        """A 2D unbatched input infers in_channels from input.shape[0]."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, device=self.device)
        x = torch.randn(8, 5, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        # Inferring from dim 0 (8) rather than dim 1 (5) is what makes this pass.
        self.assertEqual(m.in_channels, 8)
        self.assertEqual(tuple(m.weight.shape), (8, 4, 3))
        self.assertEqual(tuple(out.shape), (4, 7))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_groups_greater_than_one_conversion(self):
        """groups>1 transposed weight keeps (in_channels, out_channels//groups, k)."""
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, groups=2,
                                                      device=self.device)
        x = torch.randn(2, 8, 5, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        # The transposed layout divides out_channels, not in_channels.
        self.assertEqual(tuple(m.weight.shape), (8, 2, 3))
        self.assertEqual(tuple(out.shape), (2, 4, 7))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose1d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu(), groups=2)
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_load_state_dict_pre_materializes_then_converts(self):
        """load_state_dict materializes lazy params; the first forward swaps the class."""
        full = torch.nn.ConvTranspose1d(8, 4, 3, device=self.device)
        m = torch.nn.modules.conv.LazyConvTranspose1d(4, 3, device=self.device)
        m.load_state_dict(full.state_dict())
        # Loading real values materializes the storage but keeps the lazy class.
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose1d)
        self.assertFalse(m.has_uninitialized_params())
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertNotIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        torch.testing.assert_close(m.weight, full.weight)
        torch.testing.assert_close(m.bias, full.bias)
        x = torch.randn(2, 8, 5, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose1d)
        self.assertEqual(out.device.type, self.device_name)
        expected = full(x)
        self.assertEqual(out.device.type, expected.device.type)
        torch.testing.assert_close(out.detach().cpu(), expected.detach().cpu())


if __name__ == "__main__":
    run_tests()
