# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.lt_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.lt_inference_rule
API 签名：lt_inference_rule(n, symbols, constraints, counter) ->
    tuple[list[torch.fx.experimental.migrate_gradual_types.constraint.Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 未覆盖：本文件以非空有效输入验证约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Node、输入类型符号及适用的 nn.Module/函数参数 |
| 传参与不传参 | n、symbols、constraints、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：维度谓词的真/假两分支；两个维度变量的比较边界；补秩广播；符号种类不匹配 |
| 正常传参场景 | 已覆盖：Tensor 比较广播形状及维度 flow 条件 |
| 异常传参场景 | 已覆盖：RuntimeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- Z3 同时证明约束可满足及输出不可能为其他形状；不声明数值算子或 NPU codegen 覆盖。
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

import z3
from torch.fx.tensor_type import TensorType
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, TVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point, transform_to_z3, transform_var,
)

from torch.fx.experimental.migrate_gradual_types.constraint_generator import lt_inference_rule
import operator
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, DVar


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _inputs(self, shapes):
        graph = torch.fx.Graph()
        nodes = [graph.placeholder(f"input_{index}") for index in range(len(shapes))]
        symbols = {node: TVar(index + 1) for index, node in enumerate(nodes)}
        return graph, nodes, symbols

    def _prove_shape(self, nodes, shapes, symbols, output, constraints, counter, expected):
        bindings = [BinConstraintT(symbols[node], self._tensor_type(shape), op_eq)
                    for node, shape in zip(nodes, shapes)]
        normalized, counter = iterate_till_fixed_point(Conj([*constraints, *bindings]), counter)
        dimension_map = {}
        formula, counter = transform_to_z3(normalized, counter, dimension_map)
        actual, counter = transform_var(symbols[output], counter, dimension_map)
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat, f"Valid input shapes {shapes} should allow output {expected}")
        solver.add(z3.Not(self._shape_matches(actual, expected)))
        verdict = solver.check()
        details = (f"Expected shape {expected}; counterexample {solver.model().eval(actual, model_completion=True)}"
                   if verdict == z3.sat else solver.reason_unknown() if verdict == z3.unknown else "")
        self.assertEqual(verdict, z3.unsat, details)

    def _prove_boolean(self, constraints, counter, bindings, expected):
        boolean = constraints[-1].lhs
        normalized, counter = iterate_till_fixed_point(Conj([*constraints, *bindings]), counter)
        formula, _ = transform_to_z3(normalized, counter, {})
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat)
        solver.add(z3.Bool(boolean.c) != z3.BoolVal(expected))
        self.assertEqual(solver.check(), z3.unsat)

    def test_tensor_comparison_output_has_broadcast_shape(self):
        shapes = [[2, 1, 3], [1, 4, 3]]
        graph, nodes, symbols = self._inputs(shapes)
        node = graph.call_function(operator.lt, tuple(nodes))
        constraints, counter = lt_inference_rule(node, symbols, [], 50)
        self._prove_shape(nodes, shapes, symbols, node, constraints, counter, [2, 4, 3])

    def test_dimension_flow_predicate_has_correct_true_and_false_results(self):
        for value, expected in ((2, True), (4, False)):
            with self.subTest(value=value):
                graph = torch.fx.Graph()
                source = graph.placeholder("dimension")
                symbols = {source: DVar(1)}
                node = graph.call_function(operator.lt, (source, 3))
                constraints, counter = lt_inference_rule(node, symbols, [], 50)
                self._prove_boolean(constraints, counter, [BinConstraintD(DVar(1), value, op_eq)], expected)

    def test_two_dimension_variables_encode_the_comparison_boundary(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import lt_inference_rule as target
        import operator
        graph = torch.fx.Graph()
        left, right = graph.placeholder("left"), graph.placeholder("right")
        node = graph.call_function(operator.lt, (left, right))
        constraints, counter = target(node, {left: DVar(1), right: DVar(2)}, [], 50)
        bindings = [BinConstraintD(DVar(1), 3, op_eq), BinConstraintD(DVar(2), 3, op_eq)]
        self._prove_boolean(constraints, counter, bindings, False)

    def test_rank_padding_of_tensor_comparison_is_inferred(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import lt_inference_rule as target
        import operator
        shapes = [[3], [2, 1]]
        graph, nodes, symbols = self._inputs(shapes)
        node = graph.call_function(operator.lt, tuple(nodes))
        constraints, counter = target(node, symbols, [], 50)
        self._prove_shape(nodes, shapes, symbols, node, constraints, counter, [2, 3])

    def test_mixed_tensor_and_dimension_sorts_report_a_mismatch(self):
        graph, nodes, symbols = self._inputs([[2, 3], [3]])
        symbols[nodes[1]] = DVar(2)
        node = graph.call_function(operator.lt, tuple(nodes))
        with self.assertRaisesRegex(RuntimeError, "Sort Mismatch"):
            lt_inference_rule(node, symbols, [], 50)

    def test_tensor_and_integer_rhs_cannot_be_compared_as_shape_dimensions(self):
        graph, nodes, symbols = self._inputs([[2, 3]])
        node = graph.call_function(operator.lt, (nodes[0], 3))
        with self.assertRaises(NotImplementedError):
            lt_inference_rule(node, symbols, [], 50)

    def test_invalid_rhs_kind_is_rejected_before_inference(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(operator.lt, (source, "invalid"))
        with self.assertRaisesRegex(AssertionError, "Node or int"):
            lt_inference_rule(node, {source: DVar(1)}, [], 50)

    @staticmethod
    def _tensor_type(shape):
        from torch.fx.tensor_type import Dyn
        return Dyn if shape is Dyn else TensorType(shape)

    @staticmethod
    def _shape_matches(actual, expected):
        from torch.fx.tensor_type import Dyn
        from torch.fx.experimental.migrate_gradual_types.z3_types import dim, tensor_type, z3_dyn
        if expected is Dyn:
            return actual == z3_dyn
        rank = len(expected)
        matches = [tensor_type.recognizer(rank)(actual)]
        for index, size in enumerate(expected):
            actual_dim = tensor_type.accessor(rank, index)(actual)
            matches.append(dim.accessor(0, 0)(actual_dim) == (0 if size is Dyn else 1))
            # A dynamic dimension has no fixed numeric payload.
            if size is not Dyn:
                matches.append(dim.accessor(0, 1)(actual_dim) == size)
        return z3.And(matches)


if __name__ == "__main__":
    run_tests()
