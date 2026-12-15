# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.transpose_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.transpose_inference_rule
API 签名：transpose_inference_rule(n: Node) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 不适用：调用入口的入参均为必选。 |
| 等价类/边界值 | 已覆盖：不同轴、相同轴、部分动态及全动态输入。 |
| 正常传参场景 | 已覆盖：不同轴、相同轴、部分动态及全动态输入。 |
| 异常传参场景 | 已覆盖：越界维度和非整数维度。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- torch.transpose 的负轴支持不作为本内部规则的测试预期。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import transpose_inference_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, *args):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_function(torch.transpose, (source, *args), type_expr=Dyn)

    def test_swaps_different_axes(self):
        node = self._node(TensorType((2, 3, 5)), 0, 2)
        result = transpose_inference_rule(node)
        self.assertEqual(result, TensorType((5, 3, 2)))
        self.assertEqual(node.type, result)

    def test_same_axis_preserves_shape(self):
        node = self._node(TensorType((2, 3, 5)), 1, 1)
        self.assertEqual(transpose_inference_rule(node), TensorType((2, 3, 5)))

    def test_transpose_moves_dynamic_dimension_to_other_axis(self):
        node = self._node(TensorType((2, Dyn, 5)), 1, 2)
        self.assertEqual(transpose_inference_rule(node), TensorType((2, 5, Dyn)))

    def test_fully_dynamic_input_propagates(self):
        self.assertIs(transpose_inference_rule(self._node(Dyn, 0, 1)), Dyn)

    def test_axis_equal_to_rank_is_rejected(self):
        node = self._node(TensorType((2, 3)), 0, 2)
        with self.assertRaisesRegex(TypeError, "Cannot transpose"):
            transpose_inference_rule(node)

    def test_noninteger_axis_is_rejected(self):
        node = self._node(TensorType((2, 3)), 0, "1")
        with self.assertRaisesRegex(AssertionError, "Expected int"):
            transpose_inference_rule(node)


if __name__ == "__main__":
    run_tests()
