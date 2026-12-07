# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.utils.fuser_utils.validate_partition 接口功能正确性
API 名称：torch.fx.passes.utils.fuser_utils.validate_partition
API 签名：validate_partition(partition) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | partition 为必传参数 |
| 等价类/边界值 | 已覆盖：离开再进入分区的依赖、单节点和空分区；全部调用节点；关键字重入边；图和分区保持 |
| 正常传参场景 | 已覆盖：连续分区及独立分支分区 |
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

from torch.fx.passes.utils.fuser_utils import validate_partition


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_contiguous_partition_is_valid(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        second = graph.call_function(torch.abs, (first,))
        third = graph.call_function(torch.neg, (source,))
        graph.output((second, third))
        self.assertTrue(validate_partition([first, second]))

    def test_independent_nodes_are_valid_partition(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        second = graph.call_function(torch.abs, (first,))
        third = graph.call_function(torch.neg, (source,))
        graph.output((second, third))
        self.assertTrue(validate_partition([second, third]))

    def test_reentry_dependency_is_rejected(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        outside = graph.call_function(torch.abs, (first,))
        last = graph.call_function(torch.neg, (outside,))
        graph.output(last)
        self.assertFalse(validate_partition([first, last]))

    def test_single_node_partition_is_valid(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        self.assertTrue(validate_partition([first]))

    def test_empty_partition_is_valid(self):
        self.assertTrue(validate_partition([]))

    def test_all_graph_calls_form_a_valid_partition(self):
        from torch.fx.passes.utils.fuser_utils import validate_partition as target
        module = torch.fx.symbolic_trace(lambda value: abs(-value) + 1)
        nodes = [node for node in module.graph.nodes if node.op == "call_function"]
        self.assertTrue(target(nodes))

    def test_keyword_argument_reentry_dependency_is_detected(self):
        from torch.fx.passes.utils.fuser_utils import validate_partition as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(abs, (source,))
        outside = graph.call_function(dict, (), {"value": first})
        last = graph.call_function(len, (outside,))
        graph.output(last)
        self.assertFalse(target([first, last]))

    def test_partition_validation_does_not_modify_membership_or_graph_users(self):
        from torch.fx.passes.utils.fuser_utils import validate_partition as target
        module = torch.fx.symbolic_trace(lambda value: -value)
        nodes = [node for node in module.graph.nodes if node.op == "call_function"]
        before = [(node, tuple(node.users)) for node in module.graph.nodes]
        target(nodes)
        self.assertEqual([(node, tuple(node.users)) for node in module.graph.nodes], before)
        self.assertEqual(len(nodes), 1)


if __name__ == "__main__":
    run_tests()
