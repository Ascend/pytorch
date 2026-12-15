# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.conv_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.conv_rule
API 签名：conv_rule(n: Node, module_instance: Any) -> TensorType | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 不适用：调用入口的入参均为必选。 |
| 等价类/边界值 | 已覆盖：已知及符号空间维度；未标注输入和未标注输出。 |
| 正常传参场景 | 已覆盖：已知及符号空间维度；未标注输入和未标注输出。 |
| 异常传参场景 | 已覆盖：非 FX Node 输入报 AssertionError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 非对称 stride 的空间尺寸计算不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import sympy
import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import conv_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, output_type=Dyn):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_module("operation", (source,), type_expr=output_type)

    def test_concrete_spatial_dimensions(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((2, 3, 9, 7)), TensorType((2, 8, Dyn, Dyn)))
        result = conv_rule(node, module)
        self.assertEqual(result, TensorType((2, 8, 7, 5)))
        self.assertEqual(node.type, result)

    def test_symbolic_height_is_expressed_using_the_input(self):
        module = torch.nn.Conv2d(3, 8, 3)
        height = sympy.Symbol("height", integer=True)
        node = self._node(TensorType((2, 3, height, 7)), TensorType((2, 8, Dyn, Dyn)))
        self.assertEqual(conv_rule(node, module), TensorType((2, 8, height - 2, 5)))

    def test_untyped_input_leaves_output_annotation_as_is(self):
        module = torch.nn.Conv2d(3, 8, 3)
        result_type = TensorType((2, 8, Dyn, Dyn))
        node = self._node(Dyn, result_type)
        self.assertIsNone(conv_rule(node, module))
        self.assertIs(node.type, result_type)

    def test_untyped_output_is_not_refined(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((2, 3, 9, 7)))
        self.assertIsNone(conv_rule(node, module))

    def test_non_node_operand_is_rejected(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = Graph().call_module("operation", (2,))
        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            conv_rule(node, module)


if __name__ == "__main__":
    run_tests()
