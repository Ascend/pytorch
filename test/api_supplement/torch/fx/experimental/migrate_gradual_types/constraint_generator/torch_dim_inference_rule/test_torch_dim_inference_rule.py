# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.torch_dim_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.torch_dim_inference_rule
API 签名：torch_dim_inference_rule(n, symbols, constraints, counter) ->
    tuple[list[torch.fx.experimental.migrate_gradual_types.constraint.Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：非空和零长度维度输入 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Node、输入类型符号及适用的 nn.Module/函数参数 |
| 传参与不传参 | n、symbols、constraints、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：支持 rank 范围的 1/4 边界与零长度轴；未知秩；已知秩中的动态尺寸；错误 IR 输入 |
| 正常传参场景 | 已覆盖：具体 TensorType 的 rank 整数结果 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- Z3 同时证明约束可满足及输出不可能为其他形状；不声明数值算子或 NPU codegen 覆盖。
- 未覆盖：标量 rank=0；此约束系统的 TensorType 编码只支持 rank 1 至 4。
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
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import iterate_till_fixed_point, transform_to_z3

from torch.fx.experimental.migrate_gradual_types.constraint_generator import torch_dim_inference_rule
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

    def _run(self, shape, expected):
        graph, nodes, symbols = self._inputs([shape])
        node = graph.call_method("dim", (nodes[0],))
        constraints, counter = torch_dim_inference_rule(node, symbols, [], 50)
        self._prove_dimension(nodes, [shape], symbols, node, constraints, counter, expected)

    def test_rank_three_input_has_dimension_three(self):
        self._run([2, 3, 4], 3)

    def test_zero_length_axis_counts_towards_rank(self):
        self._run([0], 1)

    def test_rank_four_is_supported(self):
        self._run([2, 3, 4, 5], 4)

    def test_whole_dynamic_tensor_has_dynamic_rank(self):
        self._run(Dyn, Dyn)

    def test_partially_dynamic_sizes_still_have_a_known_rank(self):
        self._run([2, Dyn], 2)

    def test_literal_in_place_of_a_required_input_node_is_rejected(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import torch_dim_inference_rule as target
        graph = torch.fx.Graph()
        node = graph.call_function(tuple, (7,))
        symbols = {}
        with self.assertRaises(AssertionError):
            target(node, symbols, [], 50)

    @staticmethod
    def _tensor_type(shape):
        from torch.fx.tensor_type import Dyn
        return Dyn if shape is Dyn else TensorType(shape)


if __name__ == "__main__":
    run_tests()
