# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.conv2d_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.conv2d_inference_rule
API 签名：conv2d_inference_rule(n: Node, module_instance: Any) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 不适用：调用入口的入参均为必选。 |
| 等价类/边界值 | 已覆盖：动态输入扩展、已有输出注解合并、输入或输出通道冲突。 |
| 正常传参场景 | 已覆盖：动态输入扩展、已有输出注解合并、输入或输出通道冲突。 |
| 异常传参场景 | 已覆盖：错误输入通道及冲突输出注解报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 非对称 stride 的空间尺寸计算不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import conv2d_inference_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, output_type=Dyn):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_module("operation", (source,), type_expr=output_type)

    def test_infers_convolution_shape(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((2, 3, 9, 7)))
        result = conv2d_inference_rule(node, module)
        self.assertEqual(result, TensorType((2, 8, 7, 5)))
        self.assertEqual(node.type, result)

    def test_expands_dynamic_input_type(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(Dyn)
        conv2d_inference_rule(node, module)
        self.assertEqual(node.args[0].type, TensorType((Dyn, Dyn, Dyn, Dyn)))

    def test_combines_existing_batch_annotation_with_inferred_shape(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((Dyn, 3, 9, 7)), TensorType((2, Dyn, Dyn, Dyn)))
        result = conv2d_inference_rule(node, module)
        self.assertEqual(result, TensorType((2, 8, 7, 5)))
        self.assertEqual(node.type, result)

    def test_wrong_input_channel_count_is_rejected(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((2, 5, 9, 7)))
        with self.assertRaisesRegex(TypeError, "Cannot apply"):
            conv2d_inference_rule(node, module)

    def test_conflicting_output_channel_annotation_is_rejected(self):
        module = torch.nn.Conv2d(3, 8, 3)
        node = self._node(TensorType((2, 3, 9, 7)), TensorType((Dyn, 9, Dyn, Dyn)))
        with self.assertRaisesRegex(TypeError, "Inconsistent types"):
            conv2d_inference_rule(node, module)


if __name__ == "__main__":
    run_tests()
