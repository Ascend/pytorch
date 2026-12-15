# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.flatten_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.flatten_inference_rule
API 签名：flatten_inference_rule(
    n: Node,
    symbols: _SymbolDict,
    constraints: list[Constraint],
    counter: int,
) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：传入非空符号或非空类型；None 不属于入参域。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：FX Node、符号字典、约束列表和整数计数器，维度为整数。 |
| 传参与不传参 | 已覆盖：传入起始维度，并分别省略和传入结束维度。 |
| 等价类/边界值 | 已覆盖：动态分支、显式起始维度、输出符号注册和非法维度类型。 |
| 正常传参场景 | 已覆盖：生成或返回满足输入条件的约束。 |
| 异常传参场景 | 已覆盖：非整数的起止维度报 AssertionError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 只覆盖显式传入的非负 start_dim。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import flatten_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.tensor_type import Dyn

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _run_rule(self, *dims):
        graph = Graph()
        source = graph.placeholder("x")
        node = graph.call_function(torch.flatten, (source, *dims))
        symbols = {source: TVar(3)}
        (constraint,), _ = flatten_inference_rule(node, symbols, [], 3)
        return constraint, symbols[node]

    def test_dynamic_input_and_output_share_the_same_branch(self):
        constraint, output = self._run_rule(0, -1)
        self.assertEqual(constraint.disjuncts[0], Conj([BinConstraintT(TVar(3), Dyn, op_eq),
                                                       BinConstraintT(output, Dyn, op_eq)]))

    def test_registers_distinct_fresh_output_variable(self):
        constraint, output = self._run_rule(0, -1)
        self.assertEqual(output, TVar(4))
        self.assertEqual(constraint.disjuncts[3].conjucts[1].flattened, output)

    def test_explicit_start_with_default_end_covers_each_axis(self):
        constraint, _ = self._run_rule(0)
        product = constraint.disjuncts[3].conjucts[1]
        self.assertEqual((product.start, product.end), (0, 3))

    def test_explicit_end_stops_before_following_axis(self):
        constraint, _ = self._run_rule(0, 1)
        product = constraint.disjuncts[3].conjucts[1]
        self.assertEqual((product.start, product.end), (0, 2))

    def test_start_dimension_requires_integer(self):
        with self.assertRaisesRegex(AssertionError, "Expected int"):
            self._run_rule("1")

    def test_end_dimension_requires_integer(self):
        with self.assertRaisesRegex(AssertionError, "Expected int"):
            self._run_rule(0, "1")


if __name__ == "__main__":
    run_tests()
