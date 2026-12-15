# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.reshape_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.reshape_inference_rule
API 签名：reshape_inference_rule(n: Node) -> TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 不适用：调用入口的入参均为必选。 |
| 等价类/边界值 | 已覆盖：静态、全动态和部分动态输入；列表形状及 -1。 |
| 正常传参场景 | 已覆盖：静态、全动态和部分动态输入；列表形状及 -1。 |
| 异常传参场景 | 已覆盖：无法按目标形状整除的元素数。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 空 shape、零元素及其他未支持的目标形状不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import reshape_inference_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, *args):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_function(torch.reshape, (source, *args), type_expr=Dyn)

    def test_static_shape_with_equal_element_count(self):
        node = self._node(TensorType((2, 3, 5)), [6, 5])
        result = reshape_inference_rule(node)
        self.assertEqual(result, TensorType((6, 5)))
        self.assertEqual(node.type, result)

    def test_fully_dynamic_input_uses_requested_shape(self):
        node = self._node(Dyn, [4, 5])
        self.assertEqual(reshape_inference_rule(node), TensorType((4, 5)))

    def test_inferred_dimension_becomes_dynamic(self):
        node = self._node(TensorType((2, 3, 5)), [-1, 6])
        self.assertEqual(reshape_inference_rule(node), TensorType((Dyn, 6)))

    def test_partially_dynamic_shape_allows_compatible_target(self):
        node = self._node(TensorType((Dyn, 3, 5)), [5, 6])
        self.assertEqual(reshape_inference_rule(node), TensorType((5, 6)))

    def test_incompatible_element_count_is_rejected(self):
        node = self._node(TensorType((2, 3, 5)), [7, 4])
        with self.assertRaisesRegex(TypeError, "Cannot reshape"):
            reshape_inference_rule(node)


if __name__ == "__main__":
    run_tests()
