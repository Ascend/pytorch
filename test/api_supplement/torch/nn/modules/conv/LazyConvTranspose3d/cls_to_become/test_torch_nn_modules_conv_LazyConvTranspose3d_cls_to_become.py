# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.modules.conv.LazyConvTranspose3d.cls_to_become 接口功能正确性
API 名称：torch.nn.modules.conv.LazyConvTranspose3d.cls_to_become
API 签名：cls_to_become: type[torch.nn.ConvTranspose3d]（LazyModuleMixin 类属性，覆写为 nn.ConvTranspose3d）

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | cls_to_become 非 None 且恰为 nn.ConvTranspose3d | 已覆盖（cls_to_become_attribute_value） |
| 枚举选项 | 不涉及枚举参数 | 不适用（类属性无枚举取值） |
| 参数类型 | 属性值为类对象；issubclass 断言为 nn.Module 子类 | 已覆盖（cls_to_become_attribute_value） |
| 传参与不传参 | 类属性访问；实例 dry run 前向后完成类型转换 | 已覆盖（instance_converts_after_dry_run） |
| 等价类/边界值 | 4D 无 batch 输入：源码按 input.shape[0] 推断 in_channels | 已覆盖（unbatched_4d_input_...） |
| 等价类/边界值 | 非法秩 6D/3D 抛 RuntimeError 且模块保持 lazy | 已覆盖（invalid_rank_...） |
| 等价类/边界值 | groups=2 整除：分组权重形状与换类 | 已覆盖（groups_gt_one_...） |
| 等价类/边界值 | groups 不整除：ValueError 且参数不物化 | 已覆盖（groups_not_divisible_...） |
| 等价类/边界值 | 转换后 in_channels 固定，换通道输入报错 | 已覆盖（repeated_forward_...末尾） |
| 等价类/边界值 | 转换前 lazy 状态；bias=False；目标类无该属性 | 已覆盖（parameter_state/bias_false/target_class） |
| 等价类/边界值 | 非默认 stride/padding/dilation/output_padding | 已覆盖（nondefault_conv_params_after_conversion） |
| 正常传参场景 | 设备侧 dry run：参数物化、in_channels 推断、3d 输出与 CPU Golden | 已覆盖（instance_converts_after_dry_run） |
| 正常传参场景 | 重复前向类型稳定、参数对象复用 | 已覆盖（repeated_forward_keeps_converted_type） |
| 异常传参场景 | 非法秩抛 RuntimeError，模块保持 lazy，随后合法输入仍可换类 | 已覆盖（invalid_rank_...） |
| 异常传参场景 | in_channels 不能被 groups 整除抛 ValueError，参数不物化 | 已覆盖（groups_not_divisible_...） |
| 异常传参场景 | 换类后输入不同 in_channels 抛 RuntimeError 而非重新推断 | 已覆盖（repeated_forward_...） |
| 混合设备类型 | 设备构造/前向，参数落设备，输出与 CPU Golden 对照 | 已覆盖（instance_converts/nondefault） |
| 输出设备 | 前向输出位于 self.device_name | 已覆盖（各前向用例断言 out.device.type） |

未覆盖项及原因：
- 枚举选项不适用：cls_to_become 是类属性，无枚举取值。
- 文档差异：LazyConvTranspose3d 文档称 in_channels 由 input.size(1) 推断，但 2.15 源码
  _get_in_channels（torch/nn/modules/conv.py:1473-1483）对 4D 无 batch 输入取 input.shape[0]，
  仅 5D 批输入取 input.shape[1]；unbatched_4d_input_... 按源码分支覆盖，文档描述并不完整。

注意：cls_to_become 的可观测语义是「lazy 模块首次前向物化后 __class__ 变为目标类」，
     用例以 type(instance) identity 断言验证转换发生；前向浮点输出以同权重
     F.conv_transpose3d CPU 结果为 Golden，仅用于核对转换后的接线与几何（权重形状、
     stride/padding/dilation/groups 的传递），不作为算子精度判定：NPU 转置卷积 kernel
     累加顺序不同（实测绝对偏差 <= 3e-4），故容差取 rtol=1e-2/atol=1e-3。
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
        DEVICE_NAME = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLazyConvTranspose3dClsToBecome(TestCase):
    """Comprehensive cases for LazyConvTranspose3d.cls_to_become (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_cls_to_become_attribute_value(self):
        """LazyConvTranspose3d.cls_to_become is exactly torch.nn.ConvTranspose3d."""
        self.assertIs(torch.nn.modules.conv.LazyConvTranspose3d.cls_to_become,
                      torch.nn.ConvTranspose3d)
        self.assertTrue(issubclass(
            torch.nn.modules.conv.LazyConvTranspose3d.cls_to_become,
            torch.nn.Module))

    def test_target_class_has_no_cls_to_become(self):
        """The target ConvTranspose3d class itself does not carry cls_to_become."""
        self.assertFalse(hasattr(torch.nn.ConvTranspose3d, "cls_to_become"))

    def test_instance_converts_after_dry_run(self):
        """One dry-run forward materializes params and swaps __class__ to ConvTranspose3d."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, device=self.device)
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose3d)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        x = torch.randn(1, 8, 4, 4, 4, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertFalse(hasattr(m, "cls_to_become"))
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertNotIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(m.in_channels, 8)
        self.assertEqual(tuple(m.weight.shape), (8, 4, 2, 2, 2))
        self.assertEqual(m.weight.device.type, self.device_name)
        self.assertEqual(tuple(out.shape), (1, 4, 5, 5, 5))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        # NPU conv_transpose3d kernel accumulates differently from CPU (observed
        # abs deviation <= 3e-4 at O(1) outputs); loosen the tolerance so the
        # check isolates conversion/wiring errors instead of kernel precision.
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_unbatched_4d_input_infers_in_channels_from_dim0(self):
        """A 4-D unbatched input takes in_channels from input.shape[0], not shape[1]."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, device=self.device)
        x = torch.randn(8, 4, 4, 4, device=self.device)
        self.assertEqual(x.dim(), 4)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertEqual(m.in_channels, 8)
        self.assertEqual(tuple(m.weight.shape), (8, 4, 2, 2, 2))
        self.assertEqual(tuple(out.shape), (4, 5, 5, 5))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_invalid_rank_raises_and_stays_lazy_then_converts(self):
        """6-D and 3-D inputs are rejected; the module stays lazy and converts on valid 5-D."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, device=self.device)
        with self.assertRaisesRegex(RuntimeError, r"Expected 4D .* or 5D"):
            m(torch.randn(1, 8, 2, 2, 2, 2, device=self.device))
        with self.assertRaisesRegex(RuntimeError, r"Expected 4D .* or 5D"):
            m(torch.randn(8, 4, 4, device=self.device))
        # A rejected rank must not materialize or partially convert the module.
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose3d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertEqual(m.in_channels, 0)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        out = m(torch.randn(1, 8, 4, 4, 4, device=self.device))
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertEqual(m.in_channels, 8)
        self.assertEqual(tuple(out.shape), (1, 4, 5, 5, 5))
        self.assertEqual(out.device.type, self.device_name)

    def test_groups_gt_one_materializes_grouped_weight_and_converts(self):
        """groups=2 with in_channels=4 materializes (4, 2, 2, 2, 2) and converts."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, groups=2, device=self.device)
        x = torch.randn(1, 4, 4, 4, 4, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertEqual(m.in_channels, 4)
        self.assertEqual(m.groups, 2)
        # Transposed grouped weight is (in_channels, out_channels // groups, *kernel).
        self.assertEqual(tuple(m.weight.shape), (4, 2, 2, 2, 2))
        self.assertEqual(tuple(out.shape), (1, 4, 5, 5, 5))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu(), groups=2)
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_groups_not_divisible_raises_value_error_and_stays_lazy(self):
        """in_channels not divisible by groups raises ValueError without materializing."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, groups=2, device=self.device)
        with self.assertRaisesRegex(ValueError, "divisible by groups"):
            m(torch.randn(1, 3, 4, 4, 4, device=self.device))
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose3d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        # The failed attempt leaves the initialize hook intact for a later valid input.
        out = m(torch.randn(1, 4, 4, 4, 4, device=self.device))
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertEqual(tuple(m.weight.shape), (4, 2, 2, 2, 2))
        self.assertEqual(out.device.type, self.device_name)

    def test_bias_false_variant_still_converts(self):
        """A bias-free lazy ConvTranspose3d also converts after the dry run."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(4, 2, bias=False,
                                                      device=self.device)
        self.assertIsNone(m.bias)
        x = torch.randn(1, 8, 4, 4, 4, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertIsNone(m.bias)
        self.assertEqual(tuple(out.shape), (1, 4, 5, 5, 5))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), None)
        # Same kernel-precision tolerance as the biased variant above.
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)

    def test_parameter_state_before_conversion(self):
        """Before the first forward the module is still lazy and holds uninitialized params."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(6, 3, device=self.device)
        self.assertIs(type(m), torch.nn.modules.conv.LazyConvTranspose3d)
        self.assertIs(m.cls_to_become, torch.nn.ConvTranspose3d)
        self.assertTrue(m.has_uninitialized_params())
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(m.in_channels, 0)
        self.assertEqual(m.out_channels, 6)
        # An uninitialized parameter has no materialized shape yet.
        with self.assertRaisesRegex(RuntimeError, "uninitialized parameter"):
            m.weight.shape

    def test_repeated_forward_keeps_converted_type(self):
        """A second forward reuses the materialized params and keeps ConvTranspose3d."""
        m = torch.nn.modules.conv.LazyConvTranspose3d(3, 2, device=self.device)
        x = torch.randn(2, 5, 3, 3, 3, device=self.device)
        first = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        weight_after_first = m.weight
        self.assertFalse(hasattr(m, "has_uninitialized_params"))
        second = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertIs(m.weight, weight_after_first)
        self.assertEqual(second.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu())
        torch.testing.assert_close(second.detach().cpu(), golden, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(second.detach().cpu(), first.detach().cpu(),
                                   rtol=1e-2, atol=1e-3)
        # Once converted, in_channels is frozen: a different channel count is rejected
        # by ConvTranspose3d instead of re-triggering the lazy inference path.
        with self.assertRaises(RuntimeError):
            m(torch.randn(2, 7, 3, 3, 3, device=self.device))
        self.assertIs(type(m), torch.nn.ConvTranspose3d)

    def test_nondefault_conv_params_after_conversion(self):
        """Conversion keeps stride/padding/dilation/output_padding in the 3-D geometry."""
        stride, padding, dilation, output_padding = 2, 1, 2, 1
        m = torch.nn.modules.conv.LazyConvTranspose3d(
            3, 3, stride=stride, padding=padding, output_padding=output_padding,
            dilation=dilation, device=self.device)
        x = torch.randn(1, 4, 4, 4, 4, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.ConvTranspose3d)
        self.assertEqual(tuple(m.stride), (stride, stride, stride))
        self.assertEqual(tuple(m.padding), (padding, padding, padding))
        self.assertEqual(tuple(m.dilation), (dilation, dilation, dilation))
        self.assertEqual(tuple(m.output_padding),
                         (output_padding, output_padding, output_padding))
        expected_len = ((4 - 1) * stride - 2 * padding
                        + dilation * (3 - 1) + output_padding + 1)
        self.assertEqual(tuple(out.shape),
                         (1, 3, expected_len, expected_len, expected_len))
        self.assertEqual(out.device.type, self.device_name)
        golden = torch.nn.functional.conv_transpose3d(
            x.detach().cpu(), m.weight.detach().cpu(), m.bias.detach().cpu(),
            stride=stride, padding=padding, output_padding=output_padding,
            dilation=dilation)
        torch.testing.assert_close(out.detach().cpu(), golden, rtol=1e-2, atol=1e-3)


if __name__ == "__main__":
    run_tests()
