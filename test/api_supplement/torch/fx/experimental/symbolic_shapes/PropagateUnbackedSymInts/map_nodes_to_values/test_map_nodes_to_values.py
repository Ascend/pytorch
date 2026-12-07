# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.map_nodes_to_values 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.PropagateUnbackedSymInts.map_nodes_to_values
API 签名：PropagateUnbackedSymInts.map_nodes_to_values(self, args, n) -> Union[tuple['Argument', ...],
    collections.abc.Sequence['Argument'], collections.abc.Mapping[str, 'Argument'], slice, range, ForwardRef('Node'),
    str, int, float, bool, complex, torch.dtype, torch.Tensor, torch.device, torch.memory_format, torch.layout,
    torch._ops.OpOverload, torch.SymInt, torch.SymBool, torch.SymFloat, NoneType]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空环境、缺失参数或无绑定状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际传播解释器、Node/环境及默认/显式参数 |
| 传参与不传参 | args、n 均为必传参数 |
| 等价类/边界值 | 已覆盖：空结构及缺失 Node；重复引用身份；切片端点；原 Node 参数保持 |
| 正常传参场景 | 已覆盖：嵌套容器映射和具体值对象身份 |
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

    def test_map_nodes_to_values_nested_values_and_literals_are_mapped_without_copying_values(self):
        interpreter, source, call, _ = self._fixture()
        value = [2, 3]
        interpreter.env[source] = value
        result = interpreter.map_nodes_to_values({"nested": (source, [source, 5]), "literal": "keep"}, call)
        self.assertIs(result["nested"][0], value)
        self.assertIs(result["nested"][1][0], value)
        self.assertEqual(result["nested"][1][1], 5)
        self.assertEqual(result["literal"], "keep")

    def test_empty_structure_is_preserved(self):
        interpreter, source, call, _ = self._fixture()
        self.assertEqual(interpreter.map_nodes_to_values(([], {}, None), call), ([], {}, None))

    def test_unbound_node_is_rejected(self):
        interpreter, source, call, _ = self._fixture()
        with self.assertRaisesRegex(RuntimeError, "nonexistent value"):
            interpreter.map_nodes_to_values((source,), call)

    def test_repeated_nodes_keep_the_same_mutable_environment_value(self):
        interpreter, source, call, _ = self._fixture()
        value = []
        interpreter.env[source] = value
        result = interpreter.map_nodes_to_values((source, source), call)
        self.assertIs(result[0], value)
        self.assertIs(result[1], value)

    def test_slice_endpoints_are_mapped_recursively(self):
        interpreter, source, call, _ = self._fixture()
        interpreter.env[source] = 3
        result = interpreter.map_nodes_to_values(slice(source, 7, None), call)
        self.assertEqual(result, slice(3, 7, None))

    def test_mapping_does_not_modify_node_argument_storage(self):
        interpreter, source, call, _ = self._fixture()
        before = call.args
        interpreter.env[source] = 4
        interpreter.map_nodes_to_values(call.args, call)
        self.assertEqual(call.args, before)
        self.assertIs(call.args[0], source)


if __name__ == "__main__":
    run_tests()
