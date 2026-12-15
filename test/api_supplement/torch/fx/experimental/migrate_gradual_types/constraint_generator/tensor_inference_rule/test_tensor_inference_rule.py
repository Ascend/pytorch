# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.tensor_inference_rule 的 FX 形状约束。
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.tensor_inference_rule
API 签名：tensor_inference_rule(n: Node, symbols: _SymbolDict, constraints: list[Constraint],
    counter: int) -> tuple[list[Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空符号表和约束列表；存在先前符号或约束的情形。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：构造标量的 FX Node、张量符号表、约束列表和整数计数器。 |
| 传参与不传参 | 不适用：四个参数均为必选参数。 |
| 等价类/边界值 | 已覆盖：已有求解状态时仍跳过标量构造；验证下一个图节点的符号分配不受影响。 |
| 正常传参场景 | 已覆盖：标量不添加约束或符号，不消耗计数器，不修改已累积的状态。 |
| 异常传参场景 | 不适用：目标版本的标量处理不校验输入，不声明其他输入的异常行为。 |
| 混合设备类型 | 不适用：输入为设备无关的 FX 节点和形状约束 |

未覆盖项及原因：
- 正常传参场景：上游规则目前仅声明跳过标量，未测试非标量数据的形状推导。
- 图执行方式：通过 ConstraintGenerator 调用已注册的规则，不运行设备内核。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx import Graph, GraphModule
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import ConstraintGenerator, tensor_inference_rule
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.tensor_type import Dyn


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestTensorInferenceRule(TestCase):
    def test_scalar_constructor_emits_no_constraints(self):
        node = Graph().call_function(torch.tensor, (3,))

        constraints, _ = tensor_inference_rule(node, {}, [], 0)

        self.assertEqual(constraints, [])

    def test_skipped_scalar_does_not_allocate_a_symbol(self):
        graph = Graph()
        source = graph.placeholder("source")
        node = graph.call_function(torch.tensor, (3,))
        symbols = {source: TVar(1)}

        tensor_inference_rule(node, symbols, [], 1)

        self.assertEqual(symbols, {source: TVar(1)})
        self.assertNotIn(node, symbols)

    def test_skipped_scalar_preserves_counter(self):
        node = Graph().call_function(torch.tensor, (3,))

        _, counter = tensor_inference_rule(node, {}, [], 24)

        self.assertEqual(counter, 24)

    def test_skipped_scalar_does_not_modify_existing_constraints(self):
        node = Graph().call_function(torch.tensor, (3,))
        constraint = BinConstraintT(TVar(1), Dyn, op_eq)
        accumulated = [constraint]

        tensor_inference_rule(node, {}, accumulated, 1)

        self.assertEqual(accumulated, [constraint])
        self.assertIs(accumulated[0], constraint)

    def test_generator_allocates_next_symbol_for_following_operation(self):
        graph = Graph()
        source = graph.placeholder("source")
        scalar = graph.call_function(torch.tensor, (3,))
        result = graph.call_function(torch.cumsum, (source, 0))
        graph.output(result)
        generator = ConstraintGenerator(GraphModule(torch.nn.Module(), graph))

        generator.generate_constraints()

        self.assertNotIn(scalar, generator.symbol_dict)
        self.assertEqual(generator.symbol_dict[result], TVar(2))


if __name__ == "__main__":
    run_tests()
