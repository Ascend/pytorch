# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.neq_inference_rule 的 FX 形状约束。
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.neq_inference_rule
API 签名：neq_inference_rule(n: Node, symbols: _SymbolDict, constraints: list[Constraint],
    counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：正常输入的非空符号映射及空约束列表；空映射用于节点参数类型检查。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX Node、整数字面量、三元组、形状符号及整数计数器。 |
| 传参与不传参 | 不适用：四个参数均为必选参数。 |
| 等价类/边界值 | 已覆盖：秩三张量的维度变量和常量。 |
| 正常传参场景 | 已覆盖：张量秩约束、维度不等的析取结构及对节点维度符号的引用。 |
| 异常传参场景 | 已覆盖：非 Node 左操作数及形状元组中的无效成员。 |
| 混合设备类型 | 不适用：输入为设备无关的 FX 节点和形状约束 |

未覆盖项及原因：
- 正常传参场景：仅验证秩三形状谓词的生成结构。
- 图执行方式：验证图约束结构，不运行设备内核。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import operator

from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, BVar, DVar, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import neq_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_eq, op_neq
from torch.fx.tensor_type import Dyn


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNeqInferenceRule(TestCase):
    def _graph(self):
        graph = Graph()
        source = graph.placeholder("source")
        return graph, source, {source: TVar(1)}

    def test_rank_three_disjunction_checks_each_axis(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(operator.ne, (source, (2, 3, 5)))

        (predicate,), _ = neq_inference_rule(node, symbols, [], 1)

        shape, unequal = predicate.rhs.conjucts
        self.assertEqual(shape.lhs, symbols[source])
        self.assertEqual(shape.op, op_eq)
        self.assertEqual(len(shape.rhs.dims), 3)
        self.assertEqual(len(unequal.disjuncts), 3)
        comparisons = [option.conjucts[-1] for option in unequal.disjuncts]
        self.assertEqual(
            comparisons,
            [BinConstraintD(size, axis, op_neq) for size, axis in zip((2, 3, 5), shape.rhs.dims)],
        )

    def test_symbolic_tuple_dimension_retains_its_inconsistency_guard(self):
        graph, source, symbols = self._graph()
        width = graph.placeholder("width")
        symbols[width] = DVar(2)
        node = graph.call_function(operator.ne, (source, (2, 3, width)))

        (predicate,), _ = neq_inference_rule(node, symbols, [], 2)

        shape, unequal = predicate.rhs.conjucts
        self.assertIn(BinConstraintD(symbols[width], Dyn, op_neq), unequal.disjuncts[2].conjucts)
        self.assertIn(BinConstraintD(symbols[width], shape.rhs.dims[2], op_neq), unequal.disjuncts[2].conjucts)

    def test_result_constraint_is_bound_to_a_fresh_boolean(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(operator.ne, (source, (2, 3, 5)))

        (left,), counter = neq_inference_rule(node, symbols, [], 20)
        (right,), _ = neq_inference_rule(node, symbols, [], counter)

        self.assertIsInstance(left.lhs, BVar)
        self.assertNotEqual(left.lhs, right.lhs)
        self.assertEqual(left.op, op_eq)

    def test_non_node_lhs_is_rejected(self):
        node = Graph().call_function(operator.ne, (2, (2, 3, 5)))

        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            neq_inference_rule(node, {}, [], 0)

    def test_noninteger_nonnodal_shape_item_is_rejected(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(operator.ne, (source, (2, 3, 5, "width")))

        with self.assertRaisesRegex(AssertionError, "Expected Node or int"):
            neq_inference_rule(node, symbols, [], 1)


if __name__ == "__main__":
    run_tests()
