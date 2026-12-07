# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.linear_refinement_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.linear_refinement_rule
API 签名：linear_refinement_rule(n) -> list[typing.Any]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | n 为必传参数 |
| 等价类/边界值 | 已覆盖：Dyn 无批次绑定；符号等式端点；未知输出注解；错误 IR 输入 |
| 正常传参场景 | 已覆盖：批次等式的具体端点及仅单个约束 |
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

from torch.fx.experimental.graph_gradual_typechecker import linear_refinement_rule
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.refinement_types import Equality
from sympy import Symbol


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _node(self, input_type, target=torch.relu, arguments=(), module=False):
        graph = torch.fx.Graph()
        argument = graph.placeholder("x", type_expr=input_type)
        if module:
            node = graph.call_module("layer", (argument, *arguments), {})
        else:
            node = graph.call_function(target, (argument, *arguments), {})
        node.type = Dyn
        graph.output(node)
        return argument, node

    def test_linear_refinement_rule_batch_dimension_constraint_has_correct_endpoints(self):
        _, node = self._node(TensorType((2, 3, 8, 10)), module=True)
        batch = Symbol("batch")
        node.type = TensorType((batch, 5, 4, 5))
        self.assertEqual(linear_refinement_rule(node), [Equality(2, batch)])

    def test_linear_refinement_rule_unknown_annotation_has_no_batch_binding(self):
        _, node = self._node(Dyn, module=True)
        self.assertFalse(linear_refinement_rule(node))

    def test_symbolic_input_and_output_keep_their_equality_endpoints(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_refinement_rule as target
        input_dims = tuple(Symbol("input_" + str(i)) for i in range(4))
        output_dims = tuple(Symbol("output_" + str(i)) for i in range(4))
        _, node = self._node(TensorType(input_dims), module=True)
        node.type = TensorType(output_dims)
        self.assertEqual(target(node), [Equality(input_dims[i], output_dims[i]) for i in range(1)])

    def test_unknown_output_annotation_does_not_fabricate_equalities(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_refinement_rule as target
        _, node = self._node(TensorType((2, 3, 4, 5)), module=True)
        node.type = Dyn
        self.assertFalse(target(node))

    def test_literal_source_is_not_a_valid_refinement_input(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_refinement_rule as target
        graph = torch.fx.Graph()
        node = graph.call_function(tuple, (3,))
        node.type = TensorType((2, 3))
        with self.assertRaises(AssertionError):
            target(node)


if __name__ == "__main__":
    run_tests()
