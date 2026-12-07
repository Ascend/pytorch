# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.flatten_refinement_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.flatten_refinement_rule
API 签名：flatten_refinement_rule(n) -> list[typing.Any]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | n 为必传参数 |
| 等价类/边界值 | 已覆盖：Dyn 注解；省略轴；全部展平；轴参数类型错误 |
| 正常传参场景 | 已覆盖：没有展开的前缀维度等式 |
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

from torch.fx.experimental.graph_gradual_typechecker import flatten_refinement_rule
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

    def test_flatten_refinement_rule_unflattened_prefix_is_bound(self):
        _, node = self._node(TensorType((2, 3, 4)), target=torch.flatten, arguments=(1, -1))
        batch = Symbol("batch")
        node.type = TensorType((batch, 12))
        self.assertEqual(flatten_refinement_rule(node), [Equality(batch, 2)])

    def test_flatten_refinement_rule_unknown_type_produces_no_constraint(self):
        _, node = self._node(Dyn, target=torch.flatten, arguments=(1, -1))
        self.assertEqual(flatten_refinement_rule(node), [])

    def test_omitted_axes_follow_the_batch_preserving_rule(self):
        from torch.fx.experimental.graph_gradual_typechecker import flatten_refinement_rule as target
        _, node = self._node(TensorType((2, 3, 4)), target=torch.flatten)
        batch = Symbol("batch")
        node.type = TensorType((batch, 12))
        self.assertEqual(target(node), [Equality(batch, 2)])

    def test_flattening_all_axes_does_not_keep_a_batch_equality(self):
        from torch.fx.experimental.graph_gradual_typechecker import flatten_refinement_rule as target
        _, node = self._node(TensorType((2, 3, 4)), target=torch.flatten, arguments=(0, -1))
        node.type = TensorType((24,))
        self.assertEqual(target(node), [])

    def test_non_integer_start_axis_is_rejected(self):
        from torch.fx.experimental.graph_gradual_typechecker import flatten_refinement_rule as target
        _, node = self._node(TensorType((2, 3, 4)), target=torch.flatten, arguments=("first", -1))
        with self.assertRaises(AssertionError):
            target(node)


if __name__ == "__main__":
    run_tests()
