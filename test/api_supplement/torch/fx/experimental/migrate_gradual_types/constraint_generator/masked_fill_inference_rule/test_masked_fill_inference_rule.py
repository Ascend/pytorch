# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.masked_fill_inference_rule 生成形状约束的行为
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.masked_fill_inference_rule
API 签名：masked_fill_inference_rule(n: Node, symbols: _SymbolDict, constraints: list[Constraint],
    counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：非空约束列表；空符号表配合非法节点输入验证校验顺序 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX Node、TVar 和非张量 DVar、符号表、约束列表、整数计数器 |
| 传参与不传参 | 不适用：接口形参均为必传 |
| 等价类/边界值 | 已覆盖：两个张量变量、任一图操作数为字面量、任一操作数绑定非张量变量 |
| 正常传参场景 | 已覆盖：分配输出形状变量、更新计数器、保留已有约束 |
| 异常传参场景 | 已覆盖：非法图操作数抛出 AssertionError，非张量变量抛出 NotImplementedError |
| 混合设备类型 | 不适用：FX 节点和形状约束不含设备张量 |

未覆盖项及原因：
- 只验证主机侧约束生成，无设备代码生成或 eager 数值对照。
- 规则只读取数据和掩码的符号类型，不通过填充值推导形状。
"""
import os
import unittest

from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import (
    BinConstraintD,
    DVar,
    TVar,
)
from torch.fx.experimental.migrate_gradual_types.constraint_generator import masked_fill_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_leq

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMaskedFillInferenceRule(unittest.TestCase):
    def _masked_fill_node(self, input_is_node=True, mask_is_node=True):
        graph = Graph()
        value = graph.placeholder("value")
        mask = graph.placeholder("mask")
        input_arg = value if input_is_node else 1
        mask_arg = mask if mask_is_node else True
        node = graph.call_method("masked_fill_", (input_arg, mask_arg, 2.0))
        return value, mask, node

    def test_fresh_variables_follow_current_counter(self):
        value, mask, node = self._masked_fill_node()
        symbols = {value: TVar(2), mask: TVar(7)}
        prior = BinConstraintD(0, DVar(10), op_leq)
        existing = [prior]
        generated, counter = masked_fill_inference_rule(node, symbols, existing, 10)
        self.assertEqual((symbols[value], symbols[mask]), (TVar(2), TVar(7)))
        self.assertEqual(symbols[node], TVar(11))
        self.assertEqual(counter, 13)
        self.assertEqual(existing, [prior])
        self.assertNotIn(prior, generated)

    def test_rejects_literal_input(self):
        _, _, node = self._masked_fill_node(input_is_node=False)
        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            masked_fill_inference_rule(node, {}, [], 0)

    def test_rejects_literal_mask(self):
        value, _, node = self._masked_fill_node(mask_is_node=False)
        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            masked_fill_inference_rule(node, {value: TVar(1)}, [], 1)

    def test_rejects_non_tensor_mask_variable(self):
        value, mask, node = self._masked_fill_node()
        with self.assertRaisesRegex(NotImplementedError, "Not yet implemented"):
            masked_fill_inference_rule(node, {value: TVar(1), mask: DVar(2)}, [], 2)

    def test_rejects_non_tensor_data_variable(self):
        value, mask, node = self._masked_fill_node()
        with self.assertRaisesRegex(NotImplementedError, "Not yet implemented"):
            masked_fill_inference_rule(node, {value: DVar(1), mask: TVar(2)}, [], 2)


if __name__ == "__main__":
    unittest.main()
