# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.flatten_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.flatten_inference_rule
API 签名：flatten_inference_rule(n: Node) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：调用入口的入参均为必选。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：输入为 FX Node，并构造对应的形状注解。 |
| 传参与不传参 | 已覆盖：传入 start_dim，并分别省略和传入 end_dim。 |
| 等价类/边界值 | 已覆盖：显式起始维度、显式起止维度、动态输入。 |
| 正常传参场景 | 已覆盖：显式起始维度、显式起止维度、动态输入。 |
| 异常传参场景 | 已覆盖：字符串起止维度报 AssertionError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 只覆盖显式传入的非负 start_dim。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.graph_gradual_typechecker import flatten_inference_rule

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _node(self, input_type, *args):
        graph = Graph()
        source = graph.placeholder("x", type_expr=input_type)
        return graph.call_function(torch.flatten, (source, *args), type_expr=Dyn)

    def test_explicit_start_without_end_flattens_all_axes(self):
        node = self._node(TensorType((2, 3, 5)), 0)
        self.assertEqual(flatten_inference_rule(node), TensorType((30,)))

    def test_explicit_start_and_end_preserve_trailing_axis(self):
        node = self._node(TensorType((2, 3, 5, 7)), 1, 2)
        self.assertEqual(flatten_inference_rule(node), TensorType((2, 15, 7)))

    def test_keeps_fully_dynamic_type_without_output_annotation(self):
        self.assertIs(flatten_inference_rule(self._node(Dyn, 0)), Dyn)

    def test_noninteger_start_is_rejected(self):
        node = self._node(TensorType((2, 3, 5)), "1")
        with self.assertRaisesRegex(AssertionError, "Expected int"):
            flatten_inference_rule(node)

    def test_noninteger_end_is_rejected(self):
        node = self._node(TensorType((2, 3, 5)), 1, "2")
        with self.assertRaisesRegex(AssertionError, "Expected int"):
            flatten_inference_rule(node)


if __name__ == "__main__":
    run_tests()
