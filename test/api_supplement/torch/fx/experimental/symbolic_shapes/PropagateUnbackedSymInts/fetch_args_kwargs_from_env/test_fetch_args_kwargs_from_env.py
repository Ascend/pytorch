# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.fetch_args_kwargs_from_env 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.fetch_args_kwargs_from_env
API 签名：PropagateUnbackedSymInts.fetch_args_kwargs_from_env(self, n) -> tuple[tuple[typing.Any, ...], dict[str,
    typing.Any]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空环境、缺失参数或无绑定状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际传播解释器、Node/环境及默认/显式参数 |
| 传参与不传参 | n 为必传参数 |
| 等价类/边界值 | 已覆盖：更新值、空参数与缺失依赖；关键字中的 Node；嵌套参数；None 环境值 |
| 正常传参场景 | 已覆盖：Node 参数映射与字面量 kwargs |
| 异常传参场景 | 已覆盖：RuntimeError；各异常的触发条件见测试方法 |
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

    def test_fetch_args_kwargs_from_env_current_environment_values_and_literal_kwargs_are_resolved(self):
        interpreter, source, call, _ = self._fixture()
        interpreter.env[source] = 4
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(call), ((4,), {"factor": 3}))
        interpreter.env[source] = -2
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(call), ((-2,), {"factor": 3}))

    def test_argument_free_node_resolves_to_empty_args_and_kwargs(self):
        interpreter, _, call, bias = self._fixture()
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(bias), ((), {}))

    def test_missing_environment_value(self):
        interpreter, _, call, bias = self._fixture()
        with self.assertRaisesRegex(RuntimeError, "nonexistent value"):
            interpreter.fetch_args_kwargs_from_env(call)

    def test_node_in_keyword_argument_is_resolved_from_the_environment(self):
        interpreter, source, call, _ = self._fixture()
        call.kwargs = {"factor": source}
        interpreter.env[source] = 4
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(call), ((4,), {"factor": 4}))

    def test_nested_arguments_keep_their_container_structure(self):
        interpreter, source, call, _ = self._fixture()
        call.args = ({"nested": [source, (None,)]},)
        interpreter.env[source] = 7
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(call), (({"nested": [7, (None,)]},), {"factor": 3}))

    def test_none_environment_value_is_not_treated_as_missing(self):
        interpreter, source, call, _ = self._fixture()
        interpreter.env[source] = None
        self.assertEqual(interpreter.fetch_args_kwargs_from_env(call), ((None,), {"factor": 3}))


if __name__ == "__main__":
    run_tests()
