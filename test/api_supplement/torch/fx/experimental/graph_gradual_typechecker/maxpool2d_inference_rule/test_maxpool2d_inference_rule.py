# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.maxpool2d_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.maxpool2d_inference_rule
API 签名：maxpool2d_inference_rule(n: Node, module_instance: Any) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 不适用：调用入口的入参均为必选。 |
| 等价类/边界值 | 已覆盖：三维和四维输入、全动态类型、已有输出注解时的输入类型扩展。 |
| 正常传参场景 | 已覆盖：三维和四维输入、全动态类型、已有输出注解时的输入类型扩展。 |
| 异常传参场景 | 已覆盖：无效输入秩报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- ceil_mode 和非对称 stride 场景不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import maxpool2d_inference_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, output_type=Dyn):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_module("operation", (source,), type_expr=output_type)

    def test_infers_unbatched_output_shape(self):
        module = torch.nn.MaxPool2d(2)
        node = self._node(TensorType((3, 8, 6)))
        result = maxpool2d_inference_rule(node, module)
        self.assertEqual(result, TensorType((3, 4, 3)))
        self.assertEqual(node.type, result)

    def test_infers_batched_output_shape(self):
        module = torch.nn.MaxPool2d(3, stride=1, padding=1)
        node = self._node(TensorType((2, 3, 8, 6)))
        self.assertEqual(maxpool2d_inference_rule(node, module), TensorType((2, 3, 8, 6)))

    def test_keeps_fully_dynamic_type_without_output_annotation(self):
        module = torch.nn.MaxPool2d(2)
        node = self._node(Dyn)
        self.assertIs(maxpool2d_inference_rule(node, module), Dyn)

    def test_expands_dynamic_input_to_the_annotated_rank(self):
        module = torch.nn.MaxPool2d(2)
        node = self._node(Dyn, TensorType((2, 3, 4, 5)))
        result = maxpool2d_inference_rule(node, module)
        self.assertEqual(result, TensorType((2, 3, 4, 5)))
        self.assertEqual(node.args[0].type, TensorType((Dyn,) * 4))

    def test_wrong_rank_raises_type_error(self):
        module = torch.nn.MaxPool2d(2)
        node = self._node(TensorType((8, 6)))
        with self.assertRaisesRegex(TypeError, "Wrong size"):
            maxpool2d_inference_rule(node, module)


if __name__ == "__main__":
    run_tests()
