# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.adaptive_inference_rule 生成形状约束的行为
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.adaptive_inference_rule
API 签名：adaptive_inference_rule(n: Node, module_instance: torch.nn.AdaptiveAvgPool2d,
    symbols: _SymbolDict, constraints: list[Constraint], counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空约束列表和非空约束列表；符号表包含输入绑定 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX 节点、AdaptiveAvgPool2d、符号表、约束列表、整数计数器 |
| 传参与不传参 | 不适用：接口形参均为必传 |
| 等价类/边界值 | 已覆盖：矩形元组与含单位维的列表目标尺寸 |
| 正常传参场景 | 已覆盖：四维输入匹配、输出保留批次和通道、非负尺寸约束和新变量绑定 |
| 异常传参场景 | 已覆盖：非图节点输入抛出 AssertionError |
| 混合设备类型 | 不适用：FX 节点和形状约束不含设备张量 |

未覆盖项及原因：
- 只验证主机侧约束生成，无设备代码生成或 eager 数值对照。
- 输出目标使用目标版本规则支持的两项序列。标量或序列含 None 的情形不纳入。
"""
import os
import unittest

import torch
from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, BinConstraintT, DVar, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import adaptive_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_eq, op_leq, op_matching
from torch.fx.tensor_type import TensorType

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAdaptiveInferenceRule(unittest.TestCase):
    def _pool_node(self, operand_is_node=True):
        graph = Graph()
        value = graph.placeholder("value")
        operand = value if operand_is_node else 1
        return value, graph.call_module("pool", (operand,))

    def test_input_matches_four_dimensional_tensor(self):
        value, node = self._pool_node()
        symbols = {value: TVar(1)}
        constraints, _ = adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d((2, 3)), symbols, [], 1)
        expected_dims = [DVar(3), DVar(4), DVar(5), DVar(6)]
        self.assertEqual(constraints[0], BinConstraintT(symbols[value], TensorType(expected_dims), op_matching))

    def test_rectangular_target_replaces_only_spatial_dimensions(self):
        value, node = self._pool_node()
        symbols = {value: TVar(1)}
        constraints, _ = adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d((3, 5)), symbols, [], 1)
        expected_type = TensorType([DVar(3), DVar(4), 3, 5])
        self.assertEqual(constraints[1], BinConstraintT(symbols[node], expected_type, op_eq))

    def test_list_target_can_set_a_unit_height(self):
        value, node = self._pool_node()
        symbols = {value: TVar(1)}
        constraints, _ = adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d([1, 7]), symbols, [], 1)
        self.assertEqual(constraints[1].rhs, TensorType([DVar(3), DVar(4), 1, 7]))

    def test_input_dimensions_are_nonnegative(self):
        value, node = self._pool_node()
        constraints, _ = adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d((2, 3)), {value: TVar(1)}, [], 1)
        dims = constraints[0].rhs.dims
        self.assertEqual(constraints[2:], [BinConstraintD(0, dim, op_leq) for dim in dims])

    def test_output_is_fresh_when_constraints_already_exist(self):
        value, node = self._pool_node()
        symbols = {value: TVar(7)}
        prior = BinConstraintD(0, DVar(10), op_leq)
        existing = [prior]
        generated, counter = adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d((2, 3)), symbols, existing, 10)
        self.assertEqual(existing, [prior])
        self.assertNotIn(prior, generated)
        self.assertEqual(symbols[value], TVar(7))
        self.assertEqual(symbols[node], TVar(11))
        self.assertEqual(counter, 15)

    def test_rejects_input_that_is_not_an_fx_node(self):
        _, node = self._pool_node(operand_is_node=False)
        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            adaptive_inference_rule(node, torch.nn.AdaptiveAvgPool2d((2, 3)), {}, [], 0)


if __name__ == "__main__":
    unittest.main()
