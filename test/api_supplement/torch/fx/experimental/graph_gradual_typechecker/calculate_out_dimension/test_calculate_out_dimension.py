# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.calculate_out_dimension 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.calculate_out_dimension
API 签名：calculate_out_dimension(d_in: Any, module_instance: Any, index: int) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：均为必选入参。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：整数、SymPy 符号和 Dyn；使用 Conv2d 和 MaxPool2d。 |
| 传参与不传参 | 不适用：均为必选入参。 |
| 等价类/边界值 | 已覆盖：两个空间轴、带填充和膨胀、未知长度。 |
| 正常传参场景 | 已覆盖：卷积和池化的输出尺寸公式。 |
| 异常传参场景 | 已覆盖：浮点输入尺寸报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 宽轴使用非对称 stride 的情形不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import sympy
import torch
from torch.fx.experimental.graph_gradual_typechecker import calculate_out_dimension
from torch.fx.tensor_type import Dyn

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_height_from_padded_strided_convolution(self):
        module = torch.nn.Conv2d(1, 2, kernel_size=3, stride=2, padding=1)
        self.assertEqual(calculate_out_dimension(11, module, 0), 6)

    def test_width_uses_width_kernel_and_padding(self):
        module = torch.nn.Conv2d(1, 2, kernel_size=(3, 5), padding=(1, 0))
        self.assertEqual(calculate_out_dimension(13, module, 1), 9)

    def test_scalar_pooling_settings_with_dilation(self):
        module = torch.nn.MaxPool2d(3, stride=2, padding=1, dilation=2)
        self.assertEqual(calculate_out_dimension(15, module, 1), 7)

    def test_unknown_input_dimension_remains_unknown(self):
        module = torch.nn.Conv2d(1, 2, kernel_size=3)
        self.assertIs(calculate_out_dimension(Dyn, module, 0), Dyn)

    def test_symbolic_height_reduces_by_kernel_extent(self):
        height = sympy.Symbol("height", integer=True)
        module = torch.nn.Conv2d(1, 2, kernel_size=5)
        self.assertEqual(calculate_out_dimension(height, module, 0), height - 4)

    def test_non_integral_input_dimension_is_rejected(self):
        module = torch.nn.Conv2d(1, 2, kernel_size=3)
        with self.assertRaisesRegex(TypeError, "must be a number or Dyn"):
            calculate_out_dimension(4.5, module, 0)


if __name__ == "__main__":
    run_tests()
