# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.GraphTypeChecker.type_check_node 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.GraphTypeChecker.type_check_node
API 签名：GraphTypeChecker.type_check_node(self, n) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | n 为必传参数 |
| 等价类/边界值 | 已覆盖：没有注册规则的函数；未知注解；参数属性；嵌套输出结构 |
| 正常传参场景 | 已覆盖：placeholder、函数与结构化输出的类型传播 |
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

from torch.fx.experimental.graph_gradual_typechecker import GraphTypeChecker
from torch.fx.tensor_type import TensorType


from torch.fx.tensor_type import Dyn

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_annotated_placeholder_keeps_its_declared_type(self):
        graph = torch.fx.Graph()
        arg = graph.placeholder("x", type_expr=TensorType((2, 3)))
        graph.output(arg)
        checker = GraphTypeChecker({}, torch.fx.GraphModule({}, graph))
        self.assertEqual(checker.type_check_node(arg), TensorType((2, 3)))

    def test_registered_function_sets_its_output_type(self):
        graph = torch.fx.Graph()
        first = graph.placeholder("first", type_expr=TensorType((2, 3)))
        second = graph.placeholder("second", type_expr=TensorType((2, 3)))
        added = graph.call_function(torch.add, (first, second))
        graph.output(added)
        checker = GraphTypeChecker({}, torch.fx.GraphModule({}, graph))
        self.assertEqual(checker.type_check_node(added), TensorType((2, 3)))
        self.assertEqual(added.type, TensorType((2, 3)))

    def test_unregistered_target_raises(self):
        graph = torch.fx.Graph()
        argument = graph.placeholder("x", type_expr=TensorType((2, 3)))
        node = graph.call_function(torch.sin, (argument,))
        graph.output(node)
        checker = GraphTypeChecker({}, torch.fx.GraphModule(torch.nn.Module(), graph))
        with self.assertRaises(RuntimeError):
            checker.type_check_node(node)

    def test_unannotated_placeholder_defaults_to_dynamic(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        graph.output(source)
        checker = GraphTypeChecker({}, torch.fx.GraphModule({}, graph))
        self.assertEqual(checker.type_check_node(source), Dyn)
        self.assertEqual(source.type, Dyn)

    def test_get_attr_node_infers_a_real_parameter_shape(self):
        root = torch.nn.Module()
        root.weight = torch.nn.Parameter(torch.empty((2, 3), device="meta"))
        graph = torch.fx.Graph()
        node = graph.get_attr("weight")
        graph.output(node)
        checker = GraphTypeChecker({}, torch.fx.GraphModule(root, graph))
        self.assertEqual(checker.type_check_node(node), TensorType((2, 3)))

    def test_nested_output_structure_keeps_each_leaf_annotation(self):
        graph = torch.fx.Graph()
        left = graph.placeholder("left", type_expr=TensorType((2, 3)))
        right = graph.placeholder("right", type_expr=int)
        output = graph.output({"items": [left, (right,)]})
        checker = GraphTypeChecker({}, torch.fx.GraphModule({}, graph))
        self.assertEqual(checker.type_check_node(output), {"items": [TensorType((2, 3)), (int,)]})


if __name__ == "__main__":
    run_tests()
