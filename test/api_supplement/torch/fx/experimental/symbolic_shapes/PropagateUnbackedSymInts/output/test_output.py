# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.output 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.output
API 签名：PropagateUnbackedSymInts.output(self, target, args, kwargs) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空环境、缺失参数或无绑定状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际传播解释器、Node/环境及默认/显式参数 |
| 传参与不传参 | target、args、kwargs 均为必传参数 |
| 等价类/边界值 | 已覆盖：零标量与真实解释器不同输入执行；None；Tensor 身份；缺失输出参数 |
| 正常传参场景 | 已覆盖：输出结构和对象身份 |
| 异常传参场景 | 已覆盖：IndexError；各异常的触发条件见测试方法 |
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
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import PropagateUnbackedSymInts, ShapeEnv


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _fixture(self):
        class Scale(torch.nn.Module):
            def forward(self, value, *, factor=3):
                return value * factor

        root = torch.nn.Module()
        root.block = torch.nn.Module()
        root.block.scale = Scale()
        root.block.bias = 7
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        call = graph.call_module("block.scale", (source,), {"factor": 3})
        bias = graph.create_node("get_attr", "block.bias", (), {})
        result = graph.call_function(operator.add, (call, bias))
        graph.output({"result": result, "input": source})
        module = torch.fx.GraphModule(root, graph)
        return PropagateUnbackedSymInts(module), source, call, bias

    def test_nested_output_is_returned_by_identity(self):
        interpreter, _, _, _ = self._fixture()
        value = {"first": [2, 3], "other": (None, 7)}
        self.assertIs(interpreter.output("output", (value,), {}), value)

    def test_zero_scalar_is_returned_as_output(self):
        interpreter, _, _, _ = self._fixture()
        self.assertEqual(interpreter.output("output", (0,), {}), 0)

    def test_interpreter_run_returns_the_declared_nested_output(self):
        interpreter, _, _, _ = self._fixture()
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        with FakeTensorMode(shape_env=env):
            self.assertEqual(interpreter.run(4), {"result": 19, "input": 4})
            self.assertEqual(interpreter.run(-2), {"result": 1, "input": -2})

    def test_none_is_a_valid_declared_output(self):
        interpreter, _, _, _ = self._fixture()
        self.assertIsNone(interpreter.output("output", (None,), {}))

    def test_tensor_output_is_returned_by_identity(self):
        interpreter, _, _, _ = self._fixture()
        value = torch.empty((2, 3), device="meta")
        self.assertIs(interpreter.output("output", (value,), {}), value)

    def test_missing_output_argument_reports_invalid_ir(self):
        interpreter, _, _, _ = self._fixture()
        with self.assertRaises(IndexError):
            interpreter.output("output", (), {})


if __name__ == "__main__":
    run_tests()
