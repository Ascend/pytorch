# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.merge_matmul.may_depend_on 接口功能正确性
API 名称：torch.fx.experimental.merge_matmul.may_depend_on
API 签名：may_depend_on(a, b, search_depth=6) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | search_depth 省略及显式取零、有限深度，区分可证实的依赖与达到搜索上限 |
| 等价类/边界值 | 已覆盖：节点自身及搜索深度耗尽的保守结果；关键字依赖；搜索深度；嵌套参数 |
| 正常传参场景 | 已覆盖：直接、传递、反向与独立分支依赖 |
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

from torch.fx.experimental.merge_matmul import may_depend_on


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

    def test_first_input_is_a_direct_dependency(self):
        left, right, first, second, independent = self._graph_nodes()
        self.assertTrue(may_depend_on(first, left))

    def test_transitive_input_dependency(self):
        left, right, first, second, independent = self._graph_nodes()
        self.assertTrue(may_depend_on(second, left))

    def test_dependency_direction_is_not_symmetric(self):
        left, right, first, second, independent = self._graph_nodes()
        self.assertFalse(may_depend_on(left, second))

    def test_independent_node_is_not_a_dependency(self):
        left, right, first, second, independent = self._graph_nodes()
        self.assertFalse(may_depend_on(second, independent))

    def test_node_depends_on_itself_at_zero_depth(self):
        left, right, first, second, _ = self._graph_nodes()
        self.assertTrue(may_depend_on(left, left, search_depth=0))

    def test_distinct_placeholders_are_independent_at_zero_depth(self):
        left, right, first, second, _ = self._graph_nodes()
        self.assertFalse(may_depend_on(left, right, search_depth=0))

    def test_depth_limit_is_conservative(self):
        left, right, first, second, _ = self._graph_nodes()
        self.assertTrue(may_depend_on(second, right, search_depth=0))
        self.assertFalse(may_depend_on(second, right, search_depth=2))

    def test_keyword_argument_dependencies_are_traversed(self):
        from torch.fx.experimental.merge_matmul import may_depend_on as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(dict, (), {"value": source})
        self.assertTrue(target(node, source))
        self.assertFalse(target(source, node))

    def test_deep_independent_chain_can_be_proved_with_sufficient_depth(self):
        from torch.fx.experimental.merge_matmul import may_depend_on as target
        graph = torch.fx.Graph()
        source, other = graph.placeholder("source"), graph.placeholder("other")
        node = source
        for _ in range(8):
            node = graph.call_function(torch.neg, (node,))
        self.assertTrue(target(node, other))
        self.assertFalse(target(node, other, search_depth=9))

    def test_nested_container_arguments_keep_their_node_dependencies(self):
        from torch.fx.experimental.merge_matmul import may_depend_on as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(tuple, ([{"source": source}],))
        self.assertTrue(target(node, source))


if __name__ == "__main__":
    run_tests()
