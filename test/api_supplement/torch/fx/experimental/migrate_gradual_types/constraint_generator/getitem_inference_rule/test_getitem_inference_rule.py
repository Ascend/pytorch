# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.getitem_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.getitem_inference_rule
API 签名：getitem_inference_rule(n, symbols, constraints, counter) ->
    tuple[list[torch.fx.experimental.migrate_gradual_types.constraint.Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空元组索引和非空元组索引 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Node、输入类型符号及适用的 nn.Module/函数参数 |
| 传参与不传参 | n、symbols、constraints、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：正负整数索引、零尺寸全切片、空元组、None 新增轴 |
| 正常传参场景 | 已覆盖：shape 容器维度索引和 Tensor tuple 切片 |
| 异常传参场景 | 未覆盖：本文件仅验证支持的形状索引与完整切片 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- Z3 同时证明约束可满足及输出不可能为其他形状；不声明数值算子或 NPU codegen 覆盖。
- 未覆盖：单个 slice、带边界的切片和高级索引。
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

from torch.fx.experimental.migrate_gradual_types.constraint_generator import getitem_inference_rule
import operator
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_dimension


from torch.fx.tensor_type import Dyn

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


    def _prove_dimension(self, nodes, shapes, symbols, output, constraints, counter, expected):
        from torch.fx.tensor_type import Dyn
        from torch.fx.experimental.migrate_gradual_types.z3_types import dim
        bindings = [BinConstraintT(symbols[node], self._tensor_type(shape), op_eq)
                    for node, shape in zip(nodes, shapes)]
        normalized, counter = iterate_till_fixed_point(Conj([*constraints, *bindings]), counter)
        dimensions = {}
        formula, counter = transform_to_z3(normalized, counter, dimensions)
        actual, counter = transform_dimension(symbols[output], counter, dimensions)
        if expected is Dyn:
            matches = dim.accessor(0, 0)(actual) == 0
        else:
            encoded_expected, _ = transform_dimension(expected, counter, dimensions)
            matches = actual == encoded_expected
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat)
        solver.add(z3.Not(matches))
        self.assertEqual(solver.check(), z3.unsat)

    def test_shape_container_integer_index_returns_dimension(self):
        graph, nodes, symbols = self._inputs([[2, 3, 4]])
        size = graph.call_method("size", (nodes[0],))
        symbols[size] = symbols[nodes[0]]
        node = graph.call_function(operator.getitem, (size, 0))
        constraints, counter = getitem_inference_rule(node, symbols, [], 50)
        self._prove_dimension(nodes, [[2, 3, 4]], symbols, node, constraints, counter, 2)

    def test_tensor_full_slices_and_newaxis_return_tensor_shape(self):
        graph, nodes, symbols = self._inputs([[2, 3]])
        node = graph.call_function(operator.getitem, (nodes[0], (slice(None), None, slice(None))))
        constraints, counter = getitem_inference_rule(node, symbols, [], 50)
        self._prove_shape(nodes, [[2, 3]], symbols, node, constraints, counter, [2, 1, 3])

    def test_empty_tuple_index_preserves_tensor_dimensions(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import getitem_inference_rule as target
        graph, nodes, symbols = self._inputs([[2, Dyn]])
        node = graph.call_function(__import__("operator").getitem, (nodes[0], ()))
        constraints, counter = target(node, symbols, [], 50)
        self._prove_shape(nodes, [[2, Dyn]], symbols, node, constraints, counter, [2, Dyn])

    def test_newaxis_can_be_inserted_at_the_front(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import getitem_inference_rule as target
        import operator
        graph, nodes, symbols = self._inputs([[2, 3]])
        node = graph.call_function(operator.getitem, (nodes[0], (None, slice(None), slice(None))))
        constraints, counter = target(node, symbols, [], 50)
        self._prove_shape(nodes, [[2, 3]], symbols, node, constraints, counter, [1, 2, 3])

    def test_negative_shape_container_index_selects_last_dimension(self):
        graph, nodes, symbols = self._inputs([[2, 3, 4]])
        size = graph.call_method("size", (nodes[0],))
        symbols[size] = symbols[nodes[0]]
        node = graph.call_function(operator.getitem, (size, -1))
        constraints, counter = getitem_inference_rule(node, symbols, [], 50)
        self._prove_dimension(nodes, [[2, 3, 4]], symbols, node, constraints, counter, 4)

    def test_full_tuple_slice_preserves_zero_extent(self):
        graph, nodes, symbols = self._inputs([[2, 0]])
        node = graph.call_function(operator.getitem, (nodes[0], (slice(None), slice(None))))
        constraints, counter = getitem_inference_rule(node, symbols, [], 50)
        self._prove_shape(nodes, [[2, 0]], symbols, node, constraints, counter, [2, 0])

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
