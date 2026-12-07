# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.merge_matmul.are_nodes_independent 接口功能正确性
API 名称：torch.fx.experimental.merge_matmul.are_nodes_independent
API 签名：are_nodes_independent(nodes) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | nodes 为必传参数 |
| 等价类/边界值 | 已覆盖：空集、单节点及重复节点；共享输入；关键字依赖；输入顺序 |
| 正常传参场景 | 已覆盖：独立分支和存在数据依赖的节点集 |
| 异常传参场景 | 不适用：使用有效图或辅助对象 |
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

from torch.fx.experimental.merge_matmul import are_nodes_independent


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _graph_nodes(self):
        graph = torch.fx.Graph()
        left = graph.placeholder("left")
        right = graph.placeholder("right")
        first = graph.call_function(torch.neg, (left,))
        second = graph.call_function(torch.abs, (first,))
        independent = graph.call_function(torch.neg, (right,))
        return left, right, first, second, independent

    def test_disjoint_branches_are_independent(self):
        left, _, first, second, independent = self._graph_nodes()
        self.assertTrue(are_nodes_independent([first, independent]))

    def test_direct_input_dependency(self):
        left, _, first, second, independent = self._graph_nodes()
        self.assertFalse(are_nodes_independent([left, first]))

    def test_transitive_dependency(self):
        left, _, first, second, independent = self._graph_nodes()
        self.assertFalse(are_nodes_independent([second, left]))

    def test_one_dependency_disqualifies_a_group(self):
        left, _, first, second, independent = self._graph_nodes()
        self.assertFalse(are_nodes_independent([first, independent, second]))

    def test_empty_node_list(self):
        self.assertTrue(are_nodes_independent([]))

    def test_singleton_node(self):
        left, _, _, _, _ = self._graph_nodes()
        self.assertTrue(are_nodes_independent([left]))

    def test_repeated_node_is_dependent(self):
        left, _, _, _, _ = self._graph_nodes()
        self.assertFalse(are_nodes_independent([left, left]))

    def test_independent_nodes_can_share_a_common_input(self):
        from torch.fx.experimental.merge_matmul import are_nodes_independent as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        left = graph.call_function(torch.neg, (source,))
        right = graph.call_function(torch.abs, (source,))
        self.assertTrue(target([left, right]))

    def test_dependency_in_keyword_arguments_is_not_missed(self):
        from torch.fx.experimental.merge_matmul import are_nodes_independent as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(dict, (), {"value": source})
        self.assertFalse(target([source, node]))

    def test_input_order_does_not_change_pairwise_dependence(self):
        from torch.fx.experimental.merge_matmul import are_nodes_independent as target
        left, right, first, second, independent = self._graph_nodes()
        self.assertFalse(target([second, independent, first]))
        self.assertTrue(target([independent, first]))


if __name__ == "__main__":
    run_tests()
