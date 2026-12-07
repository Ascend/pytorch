# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.call_module 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.call_module
API 签名：PropagateUnbackedSymInts.call_module(self, target, args, kwargs) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空环境、缺失参数或无绑定状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际传播解释器、Node/环境及默认/显式参数 |
| 传参与不传参 | target、args、kwargs 均为必传参数 |
| 等价类/边界值 | 已覆盖：缺失模块与非字符串 target；关键字输入；模块调用异常；运行时替换 |
| 正常传参场景 | 已覆盖：嵌套子模块与实际参数转发 |
| 异常传参场景 | 已覆盖：AssertionError、RuntimeError、TypeError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.symbolic_shapes import PropagateUnbackedSymInts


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

    def test_module_uses_default_factor(self):
        interpreter, _, _, _ = self._fixture()
        self.assertEqual(interpreter.call_module("block.scale", (4,), {}), 12)

    def test_explicit_factor_is_forwarded(self):
        interpreter, _, _, _ = self._fixture()
        self.assertEqual(interpreter.call_module("block.scale", (-2,), {"factor": 5}), -10)

    def test_missing_module_is_rejected(self):
        interpreter, _, _, _ = self._fixture()
        with self.assertRaisesRegex(RuntimeError, "nonexistent target"):
            interpreter.call_module("block.absent", (2,), {})

    def test_non_string_module_target_is_rejected(self):
        interpreter, _, _, _ = self._fixture()
        with self.assertRaisesRegex(AssertionError, "Expected target to be str"):
            interpreter.call_module(operator.neg, (2,), {})

    def test_keyword_only_input_is_forwarded_to_the_module(self):
        interpreter, _, _, _ = self._fixture()
        self.assertEqual(interpreter.call_module("block.scale", (), {"value": 4, "factor": 2}), 8)

    def test_module_call_errors_are_not_replaced_by_defaults(self):
        interpreter, _, _, _ = self._fixture()
        with self.assertRaises(TypeError):
            interpreter.call_module("block.scale", (), {})

    def test_replacing_the_module_is_visible_to_the_next_call(self):
        interpreter, _, _, _ = self._fixture()
        interpreter.module.block.scale = torch.nn.Identity()
        self.assertEqual(interpreter.call_module("block.scale", (4,), {}), 4)


if __name__ == "__main__":
    run_tests()
