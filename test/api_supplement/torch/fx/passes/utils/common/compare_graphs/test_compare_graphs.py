# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.utils.common.compare_graphs 接口功能正确性
API 名称：torch.fx.passes.utils.common.compare_graphs
API 签名：compare_graphs(left: Graph, right: Graph) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 直接输出输入与算子输出 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 两个 torch.fx.Graph |
| 传参与不传参 | 两个图均为必传 |
| 等价类/边界值 | 输入重命名、算子不同、常量不同、输出数量和输出顺序 |
| 正常传参场景 | 图结构及依赖比较 |
| 异常传参场景 | 不适用：验证目标版本支持的内部调用。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.passes.utils.common import compare_graphs

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    @staticmethod
    def _unary(operation=torch.neg, name="x", return_input=False):
        graph = Graph()
        x = graph.placeholder(name)
        result = graph.call_function(operation, (x,))
        graph.output(x if return_input else result)
        return graph

    @staticmethod
    def _outputs(reverse=False, single=False):
        graph = Graph()
        x = graph.placeholder("x")
        negative = graph.call_function(torch.neg, (x,))
        absolute = graph.call_function(torch.abs, (x,))
        graph.output(negative if single else ((absolute, negative) if reverse else (negative, absolute)))
        return graph

    def test_matches_structure_with_renamed_input(self):
        self.assertTrue(compare_graphs(self._unary(), self._unary(name="value")))

    def test_distinguishes_operator_targets(self):
        self.assertFalse(compare_graphs(self._unary(), self._unary(torch.abs)))

    def test_distinguishes_scalar_arguments(self):
        def graph_with_scalar(scalar):
            graph = Graph()
            value = graph.placeholder("x")
            graph.output(graph.call_function(torch.add, (value, scalar)))
            return graph

        self.assertFalse(compare_graphs(graph_with_scalar(1), graph_with_scalar(2)))

    def test_distinguishes_output_connectivity(self):
        self.assertFalse(compare_graphs(self._unary(), self._unary(return_input=True)))

    def test_distinguishes_output_arity(self):
        self.assertFalse(compare_graphs(self._outputs(), self._outputs(single=True)))

    def test_distinguishes_order_of_distinct_outputs(self):
        self.assertFalse(compare_graphs(self._outputs(), self._outputs(reverse=True)))


if __name__ == "__main__":
    run_tests()
