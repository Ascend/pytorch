# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.maxpool2d_check 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.maxpool2d_check
API 签名：maxpool2d_check(typ: Any, module_instance: Any) -> TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：均为必选入参。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：TensorType；MaxPool2d 标量及元组配置。 |
| 传参与不传参 | 不适用：均为必选入参。 |
| 等价类/边界值 | 已覆盖：三维和四维输入、错误秩、未知空间维度。 |
| 正常传参场景 | 已覆盖：步长、矩形核、填充和膨胀。 |
| 异常传参场景 | 已覆盖：错误秩报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- ceil_mode 和非对称 stride 的场景不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx.experimental.graph_gradual_typechecker import maxpool2d_check
from torch.fx.tensor_type import Dyn, TensorType

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_default_stride_reduces_unbatched_spatial_shape(self):
        module = torch.nn.MaxPool2d(2)
        result = maxpool2d_check(TensorType((3, 9, 6)), module)
        self.assertEqual(result, TensorType((3, 4, 3)))

    def test_rectangular_kernel_preserves_batch_and_channels(self):
        module = torch.nn.MaxPool2d((2, 3), stride=(1, 1))
        result = maxpool2d_check(TensorType((2, 3, 9, 6)), module)
        self.assertEqual(result, TensorType((2, 3, 8, 4)))

    def test_padding_and_dilation_change_spatial_dimensions(self):
        module = torch.nn.MaxPool2d(3, stride=2, padding=1, dilation=2)
        result = maxpool2d_check(TensorType((3, 15, 9)), module)
        self.assertEqual(result, TensorType((3, 7, 4)))

    def test_only_unknown_spatial_axis_stays_dynamic(self):
        module = torch.nn.MaxPool2d(2)
        result = maxpool2d_check(TensorType((3, Dyn, 8)), module)
        self.assertEqual(result, TensorType((3, Dyn, 4)))

    def test_rank_two_input_is_rejected(self):
        module = torch.nn.MaxPool2d(2)
        with self.assertRaisesRegex(TypeError, "Wrong size"):
            maxpool2d_check(TensorType((9, 6)), module)


if __name__ == "__main__":
    run_tests()
