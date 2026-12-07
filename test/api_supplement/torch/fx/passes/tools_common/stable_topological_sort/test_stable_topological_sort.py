# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.tools_common.stable_topological_sort 接口功能正确性
API 名称：torch.fx.passes.tools_common.stable_topological_sort
API 签名：stable_topological_sort(gm) -> torch.fx.graph_module.GraphModule

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | gm 为必传参数 |
| 等价类/边界值 | 已覆盖：已排序图和环检测；关键字依赖；节点元数据；常量图 |
| 正常传参场景 | 已覆盖：修复前向引用并保留就绪节点的原优先级 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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

from torch.fx.passes.tools_common import stable_topological_sort


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_repairs_order_and_preserves_ready_node_priority(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        independent = graph.call_function(torch.abs, (source,))
        dependent = graph.call_function(torch.neg, (first,))
        graph.output((dependent, independent))
        module = torch.fx.GraphModule({}, graph)
        first.prepend(dependent)
        self.assertIs(stable_topological_sort(module), module)
        module.graph.lint()
        self.assertEqual([node.name for node in module.graph.nodes],
                         [source.name, first.name, dependent.name, independent.name, "output"])
        self.assertEqual(tuple(node.name for node in module.graph.output_node().all_input_nodes),
                         (dependent.name, independent.name))

    def test_already_sorted_graph_keeps_its_order(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        before = [node.name for node in module.graph.nodes]
        stable_topological_sort(module)
        self.assertEqual([node.name for node in module.graph.nodes], before)

    def test_dependency_cycle_is_rejected(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        second = graph.call_function(torch.neg, (first,))
        graph.output(second)
        cyclic = torch.fx.GraphModule({}, graph)
        first.args = (second,)
        with self.assertRaisesRegex(AssertionError, "cycles"):
            stable_topological_sort(cyclic)

    def test_keyword_dependency_is_ordered_before_its_consumer(self):
        from torch.fx.passes.tools_common import stable_topological_sort as target
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        producer = graph.call_function(abs, (source,))
        consumer = graph.call_function(dict, (), {"value": producer})
        graph.output(consumer)
        module = torch.fx.GraphModule({}, graph)
        producer.prepend(consumer)
        target(module)
        module.graph.lint()
        self.assertEqual(module(-3), {"value": 3})

    def test_node_metadata_is_preserved_by_the_sorted_graph(self):
        from torch.fx.passes.tools_common import stable_topological_sort as target
        module = torch.fx.symbolic_trace(lambda value: value + 1)
        node = next(node for node in module.graph.nodes if node.op == "call_function")
        node.meta["custom"] = {"stage": "kept"}
        target(module)
        result = next(node for node in module.graph.nodes if node.op == "call_function")
        self.assertEqual(result.meta["custom"], {"stage": "kept"})

    def test_constant_only_graph_has_a_valid_topological_order(self):
        from torch.fx.passes.tools_common import stable_topological_sort as target
        module = torch.fx.symbolic_trace(lambda: {"value": 7})
        self.assertIs(target(module), module)
        self.assertEqual(module(), {"value": 7})
        module.graph.lint()


if __name__ == "__main__":
    run_tests()
