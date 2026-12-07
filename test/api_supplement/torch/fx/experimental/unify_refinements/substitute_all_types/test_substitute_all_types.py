# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unify_refinements.substitute_all_types 接口功能正确性
API 名称：torch.fx.experimental.unify_refinements.substitute_all_types
API 签名：substitute_all_types(graph, mapping) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | graph、mapping 均为必传参数 |
| 等价类/边界值 | 已覆盖：空映射和未绑定类型变量；嵌套输出类型；较长绑定链；空图的映射闭包 |
| 正常传参场景 | 已覆盖：传递替换先收敛再更新所有节点类型 |
| 异常传参场景 | 不适用：有效图和元数据输入 |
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

from torch.fx.tensor_type import TensorType
from torch.fx.experimental.unification.variable import Var
from torch.fx.experimental.unify_refinements import substitute_all_types


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_transitive_mapping_closes_before_updating_graph_types(self):
        first, second = Var("first"), Var("second")
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.type = TensorType((first, 2))
        result = graph.call_function(torch.neg, (source,))
        result.type = TensorType((first, second))
        graph.output(result)
        mapping = {first: second, second: 3}
        substitute_all_types(graph, mapping)
        self.assertEqual(source.type, TensorType((3, 2)))
        self.assertEqual(result.type, TensorType((3, 3)))
        self.assertEqual(mapping, {first: 3, second: 3})

    def test_empty_mapping_keeps_unbound_types(self):
        variable = Var("unbound")
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.type = TensorType((variable, 2))
        graph.output(source)
        substitute_all_types(graph, {})
        self.assertEqual(source.type, TensorType((variable, 2)))

    def test_nested_output_container_types_are_substituted(self):
        from torch.fx.experimental.unify_refinements import substitute_all_types as target
        variable = Var("output")
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        output = graph.output(source)
        source.type = TensorType((variable, 3))
        output.type = [TensorType((variable, 3)), (variable,)]
        target(graph, {variable: 0})
        self.assertEqual(output.type, [TensorType((0, 3)), (0,)])

    def test_longer_binding_chain_is_closed_before_applying_types(self):
        from torch.fx.experimental.unify_refinements import substitute_all_types as target
        first, second, third = Var("first"), Var("second"), Var("third")
        graph = torch.fx.Graph()
        node = graph.placeholder("source")
        node.type = TensorType((first, second, third))
        mapping = {first: second, second: third, third: 4}
        target(graph, mapping)
        self.assertEqual(node.type, TensorType((4, 4, 4)))
        self.assertEqual(mapping, {first: 4, second: 4, third: 4})

    def test_empty_graph_still_closes_the_supplied_mapping(self):
        from torch.fx.experimental.unify_refinements import substitute_all_types as target
        first, second = Var("first"), Var("second")
        mapping = {first: second, second: 3}
        target(torch.fx.Graph(), mapping)
        self.assertEqual(mapping, {first: 3, second: 3})


if __name__ == "__main__":
    run_tests()
