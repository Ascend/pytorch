# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.Graph.output_node 接口功能正确性
API 名称：torch.fx.Graph.output_node
API 签名：Graph.output_node(self) -> Node

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：尚无 output 与 None 输出；空图；输出参数更新；输出后插入节点的错误 |
| 正常传参场景 | 已覆盖：真实 output 节点和结构化返回值 |
| 异常传参场景 | 已覆盖：AssertionError、StopIteration；各异常的触发条件见测试方法 |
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




@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_output_node_returns_actual_output_with_structured_value(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        result = graph.call_function(torch.neg, (source,))
        output = graph.output({"negative": result, "original": source})
        self.assertIs(graph.output_node(), output)
        self.assertEqual(graph.output_node().args, ({"negative": result, "original": source},))
        graph.lint()

    def test_nonempty_graph_without_output_is_rejected(self):
        graph = torch.fx.Graph()
        graph.placeholder("unfinished")
        with self.assertRaisesRegex(AssertionError, "Expected output node"):
            graph.output_node()

    def test_explicit_none_output_is_returned(self):
        graph = torch.fx.Graph()
        output = graph.output(None)
        self.assertIs(graph.output_node(), output)

    def test_empty_graph_reports_missing_output(self):
        graph = torch.fx.Graph()
        with self.assertRaises(StopIteration):
            graph.output_node()

    def test_output_argument_updates_are_visible_without_recreating_output(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        output = graph.output(source)
        output.args = ({"value": source, "constant": None},)
        self.assertIs(graph.output_node(), output)
        self.assertEqual(graph.output_node().args, ({"value": source, "constant": None},))
        graph.lint()

    def test_a_node_appended_after_output_invalidates_the_terminal_output_requirement(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        output = graph.output(source)
        with graph.inserting_after(output):
            graph.call_function(torch.neg, (source,))
        with self.assertRaisesRegex(AssertionError, "Expected output node"):
            graph.output_node()


if __name__ == "__main__":
    run_tests()
