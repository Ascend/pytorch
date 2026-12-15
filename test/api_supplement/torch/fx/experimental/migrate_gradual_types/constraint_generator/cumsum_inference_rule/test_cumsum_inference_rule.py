# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.cumsum_inference_rule 的 FX 形状约束。
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.cumsum_inference_rule
API 签名：cumsum_inference_rule(n: Node, symbols: _SymbolDict, constraints: list[Constraint],
    counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空和非空约束列表；符号表包含输入节点对应符号。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX Node、张量符号、约束列表和整数计数器。 |
| 传参与不传参 | 已覆盖：四个接口参数均必传；FX 节点的 dim 分别作为位置参数和关键字传入。 |
| 等价类/边界值 | 已覆盖：零维度索引、最大支持秩的最后一轴、超出秩的索引和动态形状。 |
| 正常传参场景 | 已覆盖：生成共享输入输出形状的约束，并保留累积的约束。 |
| 异常传参场景 | 已覆盖：非 Node 输入和非整数维度索引分别报 AssertionError。 |
| 混合设备类型 | 不适用：输入为设备无关的 FX 节点和形状约束 |

未覆盖项及原因：
- 等价类/边界值：负轴索引由当前版本 range_check 处理，未验证负轴归一化。
- 图执行方式：验证图约束结构，不运行设备内核。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, F, T, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import cumsum_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.tensor_type import Dyn


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCumsumInferenceRule(TestCase):
    def _graph(self):
        graph = Graph()
        source = graph.placeholder("source")
        return graph, source, {source: TVar(1)}

    def test_rank_two_input_and_output_share_shape_symbols(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source, 0))

        (root,), _ = cumsum_inference_rule(node, symbols, [], 1)

        input_shape, output_shape, valid_dim, *_ = root.disjuncts[1].disjuncts[1].conjucts
        self.assertEqual(input_shape, BinConstraintT(symbols[source], output_shape.rhs, op_eq))
        self.assertEqual(output_shape, BinConstraintT(symbols[node], input_shape.rhs, op_eq))
        self.assertNotEqual(symbols[node], symbols[source])
        self.assertEqual(len(output_shape.rhs.dims), 2)
        self.assertEqual(valid_dim, T())

    def test_keyword_dim_excludes_rank_one(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source,), {"dim": 1})

        (root,), _ = cumsum_inference_rule(node, symbols, [], 1)

        rank_one, rank_two, *_ = root.disjuncts[1].disjuncts
        self.assertEqual(rank_one.conjucts[2], F())
        self.assertEqual(rank_two.conjucts[2], T())

    def test_last_axis_is_valid_at_maximum_supported_rank(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source, 3))

        (root,), _ = cumsum_inference_rule(node, symbols, [], 1)

        candidates = root.disjuncts[1].disjuncts
        self.assertEqual([candidate.conjucts[2] for candidate in candidates], [F(), F(), F(), T()])

    def test_fully_dynamic_input_keeps_the_result_dynamic(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source, 0))

        (root,), _ = cumsum_inference_rule(node, symbols, [], 1)

        self.assertEqual(
            root.disjuncts[0].conjucts,
            [BinConstraintT(symbols[source], Dyn, op_eq), BinConstraintT(symbols[node], Dyn, op_eq)],
        )

    def test_existing_constraints_remain_available_to_the_caller(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source, 0))
        existing = BinConstraintT(symbols[source], Dyn, op_eq)
        accumulated = [existing]

        cumsum_inference_rule(node, symbols, accumulated, 1)

        self.assertEqual(accumulated, [existing])
        self.assertIs(accumulated[0], existing)

    def test_literal_input_is_rejected(self):
        node = Graph().call_function(torch.cumsum, (3, 0))

        with self.assertRaisesRegex(AssertionError, "Expected Node"):
            cumsum_inference_rule(node, {}, [], 0)

    def test_noninteger_dimension_is_rejected(self):
        graph, source, symbols = self._graph()
        node = graph.call_function(torch.cumsum, (source, "channels"))

        with self.assertRaisesRegex(AssertionError, "Expected int"):
            cumsum_inference_rule(node, symbols, [], 1)


if __name__ == "__main__":
    run_tests()
