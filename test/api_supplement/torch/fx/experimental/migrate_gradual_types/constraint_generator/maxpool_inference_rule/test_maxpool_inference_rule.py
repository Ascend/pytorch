# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.maxpool_inference_rule 生成形状约束的行为
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.maxpool_inference_rule
API 签名：maxpool_inference_rule(n: Node, module_instance: torch.nn.MaxPool2d,
    symbols: _SymbolDict, constraints: list[Constraint], counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空和非空约束列表；符号表包含输入绑定 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX 节点、MaxPool2d、整数或二元组配置、符号表、约束列表、计数器 |
| 传参与不传参 | 不适用：接口形参均为必传 |
| 等价类/边界值 | 已覆盖：默认和显式步长、零和非零填充、默认和显式膨胀率 |
| 正常传参场景 | 已覆盖：四维输入匹配、池化属性和输入输出变量传递、非负尺寸约束 |
| 异常传参场景 | 已覆盖：非图节点输入抛出 AssertionError |
| 混合设备类型 | 不适用：FX 节点和形状约束不含设备张量 |

未覆盖项及原因：
- 只验证主机侧约束生成，无设备代码生成或 eager 数值对照。
- 此规则只生成 CalcMaxPool 形状约束。ceil_mode 和 return_indices 未纳入约束生成覆盖。
"""
import os
import unittest

import torch
from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import (
    BinConstraintD,
    BinConstraintT,
    CalcMaxPool,
    DVar,
    TVar,
)
from torch.fx.experimental.migrate_gradual_types.constraint_generator import maxpool_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_leq, op_matching
from torch.fx.tensor_type import TensorType

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMaxpoolInferenceRule(unittest.TestCase):
    def _pool_node(self, operand_is_node=True):
        graph = Graph()
        value = graph.placeholder("value")
        operand = value if operand_is_node else 1
        return value, graph.call_module("pool", (operand,))

    def test_input_matches_four_dimensional_tensor(self):
        value, node = self._pool_node()
        symbols = {value: TVar(1)}
        constraints, _ = maxpool_inference_rule(node, torch.nn.MaxPool2d(2), symbols, [], 1)
        expected_dims = [DVar(3), DVar(4), DVar(5), DVar(6)]
        self.assertEqual(constraints[0], BinConstraintT(symbols[value], TensorType(expected_dims), op_matching))

    def test_scalar_configuration_carries_default_stride(self):
        value, node = self._pool_node()
        symbols = {value: TVar(1)}
        constraints, _ = maxpool_inference_rule(node, torch.nn.MaxPool2d(3), symbols, [], 1)
        pool = constraints[1]
        self.assertIsInstance(pool, CalcMaxPool)
        self.assertEqual((pool.kernel, pool.padding, pool.stride, pool.dilation), (3, 0, 3, 1))

    def test_asymmetric_configuration_is_carried_to_pool_constraint(self):
        value, node = self._pool_node()
        module = torch.nn.MaxPool2d((3, 5), stride=(2, 3), padding=(1, 2), dilation=(1, 2))
        constraints, _ = maxpool_inference_rule(node, module, {value: TVar(1)}, [], 1)
        pool = constraints[1]
        self.assertEqual((pool.kernel, pool.padding, pool.stride, pool.dilation), ((3, 5), (1, 2), (2, 3), (1, 2)))

    def test_pool_constraint_shares_input_dims_with_matching_constraint(self):
        value, node = self._pool_node()
        symbols = {value: TVar(7)}
        prior = BinConstraintD(0, DVar(10), op_leq)
        existing = [prior]
        constraints, counter = maxpool_inference_rule(node, torch.nn.MaxPool2d(2), symbols, existing, 10)
        match, pool = constraints[:2]
        self.assertEqual(pool.matching_constraint, match.rhs.dims)
        self.assertEqual(pool.input_var, symbols[value])
        self.assertEqual(pool.maxpool_result, symbols[node])
        self.assertEqual(symbols[node], TVar(11))
        self.assertEqual(counter, 15)
        self.assertEqual(existing, [prior])

    def test_input_dimensions_are_nonnegative(self):
        value, node = self._pool_node()
        constraints, _ = maxpool_inference_rule(node, torch.nn.MaxPool2d(2), {value: TVar(1)}, [], 1)
        dims = constraints[0].rhs.dims
        self.assertEqual(constraints[2:], [BinConstraintD(0, dim, op_leq) for dim in dims])

    def test_rejects_input_that_is_not_an_fx_node(self):
        _, node = self._pool_node(operand_is_node=False)
        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            maxpool_inference_rule(node, torch.nn.MaxPool2d(2), {}, [], 0)


if __name__ == "__main__":
    unittest.main()
