# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unify_refinements.check_for_type_equality 接口功能正确性
API 名称：torch.fx.experimental.unify_refinements.check_for_type_equality
API 签名：check_for_type_equality(g1, g2) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | g1、g2 均为必传参数 |
| 等价类/边界值 | 已覆盖：不同算子但相同类型，以及空图；占位符注解；嵌套输出注解；比较不变性 |
| 正常传参场景 | 已覆盖：节点类型相等/改变的判定 |
| 异常传参场景 | 不适用：有效图和元数据输入 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 只比较相同节点数的图；该接口源码没有检查图节点数量。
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

from torch.fx.tensor_type import TensorType
from torch.fx.experimental.unify_refinements import check_for_type_equality


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _graph(self, target, output_type):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.type = TensorType((2, 3))
        result = graph.call_function(target, (source,))
        result.type = output_type
        graph.output(result)
        return graph

    def test_matching_graph_node_types_are_equal(self):
        first = self._graph(torch.neg, TensorType((2, 3)))
        same = self._graph(torch.neg, TensorType((2, 3)))
        self.assertTrue(check_for_type_equality(first, same))

    def test_different_node_shape_is_not_equal(self):
        first = self._graph(torch.neg, TensorType((2, 3)))
        changed = self._graph(torch.neg, TensorType((2, 4)))
        self.assertFalse(check_for_type_equality(first, changed))

    def test_operators_do_not_participate_in_type_comparison(self):
        first = self._graph(torch.neg, TensorType((2, 3)))
        other = self._graph(torch.abs, TensorType((2, 3)))
        self.assertTrue(check_for_type_equality(first, other))

    def test_empty_graphs_have_equal_types(self):
        self.assertTrue(check_for_type_equality(torch.fx.Graph(), torch.fx.Graph()))

    def test_placeholder_type_changes_are_detected(self):
        from torch.fx.experimental.unify_refinements import check_for_type_equality as target
        left = self._graph(torch.neg, TensorType((2, 3)))
        right = self._graph(torch.neg, TensorType((2, 3)))
        next(iter(right.nodes)).type = TensorType((4, 3))
        self.assertFalse(target(left, right))

    def test_nested_output_annotations_are_compared_structurally(self):
        from torch.fx.experimental.unify_refinements import check_for_type_equality as target
        left = self._graph(torch.neg, TensorType((2, 3)))
        right = self._graph(torch.neg, TensorType((2, 3)))
        left.output_node().type = (TensorType((2, 3)), int)
        right.output_node().type = (TensorType((2, 3)), float)
        self.assertFalse(target(left, right))

    def test_comparison_does_not_modify_either_graph_annotation(self):
        from torch.fx.experimental.unify_refinements import check_for_type_equality as target
        left = self._graph(torch.neg, TensorType((2, 3)))
        right = self._graph(torch.abs, TensorType((2, 3)))
        before = [[node.type for node in graph.nodes] for graph in (left, right)]
        self.assertTrue(target(left, right))
        self.assertEqual([[node.type for node in graph.nodes] for graph in (left, right)], before)


if __name__ == "__main__":
    run_tests()
