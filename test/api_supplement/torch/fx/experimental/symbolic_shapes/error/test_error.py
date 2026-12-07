# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.error 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.error
API 签名：error() -> NoReturn

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 无参调用；额外位置参数会报错 |
| 等价类/边界值 | 已覆盖：FX 图直接调用后的异常传播；解释执行传播相同错误；异常后续图节点不执行；无参数调用协议 |
| 正常传参场景 | 已覆盖：不可达分支明确抛错 |
| 异常传参场景 | 已覆盖：AssertionError、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import error


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_error_raises_documented_internal_assertion(self):
        with self.assertRaisesRegex(AssertionError, "shouldn't be hit"):
            error()

    def test_error_in_graph_propagates_instead_of_returning_a_value(self):
        graph = torch.fx.Graph()
        node = graph.call_function(error, ())
        graph.output(node)
        module = torch.fx.GraphModule({}, graph)
        with self.assertRaisesRegex(AssertionError, "shouldn't be hit"):
            module()

    def test_interpreter_propagates_error_from_an_fx_node(self):
        graph = torch.fx.Graph()
        node = graph.call_function(error, ())
        graph.output(node)
        interpreter = torch.fx.Interpreter(torch.fx.GraphModule({}, graph))
        with self.assertRaisesRegex(AssertionError, "shouldn't be hit"):
            interpreter.run()

    def test_graph_stops_before_later_mutation(self):
        graph = torch.fx.Graph()
        events = graph.placeholder("events")
        graph.call_function(error, ())
        graph.call_method("append", (events, "unreachable"))
        graph.output(events)
        module = torch.fx.GraphModule({}, graph)
        observed = []
        with self.assertRaises(AssertionError):
            module(observed)
        self.assertEqual(observed, [])

    def test_unexpected_argument_is_rejected_by_the_zero_argument_interface(self):
        with self.assertRaises(TypeError):
            error(3)


if __name__ == "__main__":
    run_tests()
