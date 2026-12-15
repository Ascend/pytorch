# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.adaptiveavgpool2d_check 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.adaptiveavgpool2d_check
API 签名：adaptiveavgpool2d_check(tensor_type: Any, module_instance: Any) -> TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：均为必选入参。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：TensorType；池化目标尺寸使用整数、元组及列表。 |
| 传参与不传参 | 不适用：均为必选入参。 |
| 等价类/边界值 | 已覆盖：支持三维和四维输入，测试未知通道及不支持的秩。 |
| 正常传参场景 | 已覆盖：整数目标重复到两个空间维度，序列目标分别设置两个空间维度。 |
| 异常传参场景 | 已覆盖：二维输入类型报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 含 None 的池化输出维度场景不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx.experimental.graph_gradual_typechecker import adaptiveavgpool2d_check
from torch.fx.tensor_type import Dyn, TensorType

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_scalar_output_size_for_unbatched_input(self):
        module = torch.nn.AdaptiveAvgPool2d(3)
        result = adaptiveavgpool2d_check(TensorType((4, 9, 8)), module)
        self.assertEqual(result, TensorType((4, 3, 3)))

    def test_rectangular_tuple_output_preserves_batch_and_channels(self):
        module = torch.nn.AdaptiveAvgPool2d((2, 5))
        result = adaptiveavgpool2d_check(TensorType((3, 4, 9, 8)), module)
        self.assertEqual(result, TensorType((3, 4, 2, 5)))

    def test_list_output_size(self):
        module = torch.nn.AdaptiveAvgPool2d([1, 4])
        result = adaptiveavgpool2d_check(TensorType((2, 8, 7)), module)
        self.assertEqual(result, TensorType((2, 1, 4)))

    def test_unknown_channel_is_preserved(self):
        module = torch.nn.AdaptiveAvgPool2d((2, 3))
        result = adaptiveavgpool2d_check(TensorType((2, Dyn, 8, 7)), module)
        self.assertEqual(result, TensorType((2, Dyn, 2, 3)))

    def test_rank_two_input_is_rejected(self):
        module = torch.nn.AdaptiveAvgPool2d(3)
        with self.assertRaisesRegex(TypeError, "ranks must be 3 or 4"):
            adaptiveavgpool2d_check(TensorType((9, 8)), module)


if __name__ == "__main__":
    run_tests()
