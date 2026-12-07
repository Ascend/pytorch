# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.optimization.use_mkl_length 接口功能正确性
API 名称：torch.fx.experimental.optimization.use_mkl_length
API 签名：use_mkl_length(graph) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | graph 为必传参数 |
| 等价类/边界值 | 已覆盖：0、2、3、4 节点；不声明 MKL 执行能力；单节点边界；输入变化；成员保持 |
| 正常传参场景 | 已覆盖：MKL 节点数启发式的布尔结果 |
| 异常传参场景 | 未覆盖：没有稳定的异常契约 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

import operator
from torch.fx.experimental.optimization import MklSubgraph, use_mkl_length


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_empty_subgraph_is_below_threshold(self):
        graph = torch.fx.Graph()
        subgraph = MklSubgraph(graph)
        self.assertFalse(use_mkl_length(subgraph))

    def test_two_nodes_are_below_threshold(self):
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        negative = graph.call_function(operator.neg, (value,))
        subgraph = MklSubgraph(graph)
        subgraph.nodes = [value, negative]
        self.assertFalse(use_mkl_length(subgraph))

    def test_three_nodes_reach_threshold(self):
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        negative = graph.call_function(operator.neg, (value,))
        absolute = graph.call_function(operator.abs, (negative,))
        subgraph = MklSubgraph(graph)
        subgraph.nodes = [value, negative, absolute]
        self.assertTrue(use_mkl_length(subgraph))

    def test_four_nodes_exceed_threshold(self):
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        negative = graph.call_function(operator.neg, (value,))
        absolute = graph.call_function(operator.abs, (negative,))
        output = graph.output(absolute)
        subgraph = MklSubgraph(graph)
        subgraph.nodes = [value, negative, absolute]
        subgraph.nodes.append(output)
        self.assertTrue(use_mkl_length(subgraph))

    def test_changing_the_subgraph_is_observed_on_the_next_query(self):
        from torch.fx.experimental.optimization import use_mkl_length as target
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        first = graph.call_function(operator.neg, (source,))
        last = graph.call_function(operator.abs, (first,))
        subgraph = MklSubgraph(graph)
        subgraph.nodes = [source, first]
        self.assertFalse(target(subgraph))
        subgraph.nodes.append(last)
        self.assertTrue(target(subgraph))
        subgraph.nodes.pop()
        self.assertFalse(target(subgraph))

    def test_threshold_query_does_not_modify_subgraph_membership(self):
        from torch.fx.experimental.optimization import use_mkl_length as target
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        subgraph = MklSubgraph(graph)
        subgraph.nodes = [source]
        before = list(subgraph.nodes)
        target(subgraph)
        self.assertEqual(subgraph.nodes, before)


if __name__ == "__main__":
    run_tests()
