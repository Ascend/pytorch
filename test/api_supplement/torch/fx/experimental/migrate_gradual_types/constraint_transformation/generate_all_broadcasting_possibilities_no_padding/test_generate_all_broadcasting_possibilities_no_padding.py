# -*- coding: utf-8 -*-
"""
测试目的：验证
    torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_all_broadcasting_possibilities_no_padding
    接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_all_broadcasting_possibilities
    _no_padding
API 签名：generate_all_broadcasting_possibilities_no_padding(d1, d2, d11, d12) ->
    torch.fx.experimental.migrate_gradual_types.constraint.Constraint

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：非空和零尺寸输出 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | d1、d2、d11、d12 均为必传参数 |
| 等价类/边界值 | 已覆盖：零尺寸与 singleton 的广播；动态维度；零秩；不广播的渐进类型分量保持独立 |
| 正常传参场景 | 已覆盖：两个输入在不同轴上分别广播 |
| 异常传参场景 | 未覆盖：错误约束类的异常；本文件检查正确类型下的 SAT/UNSAT 或唯一结果 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- Dyn 维度只检查动态标签，不约束其无语义的 payload；不声明数值算子或 NPU codegen 覆盖。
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
from torch.fx.tensor_type import Dyn
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, Conj, DVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point,
    transform_dimension,
    transform_to_z3,
)

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_all_broadcasting_possibilities_no_padding


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _dimension_bindings(self, values):
        return [BinConstraintD(DVar(identifier), value, op_eq) for identifier, value in values.items()]

    def _formula(self, constraint, counter, bindings):
        normalized, counter = iterate_till_fixed_point(Conj([constraint, *bindings]), counter)
        dimensions = {}
        formula, counter = transform_to_z3(normalized, counter, dimensions)
        return formula, counter, dimensions

    def _check_predicate(self, formula, predicate, details):
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat, details)
        solver.add(z3.Not(predicate))
        verdict = solver.check()
        self.assertEqual(verdict, z3.unsat, details + (str(solver.model()) if verdict == z3.sat else ""))

    def _sat(self, constraint, counter, bindings, expected):
        formula, _, _ = self._formula(constraint, counter, bindings)
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)

    def _dimension_results(self, constraint, counter, bindings, expected):
        formula, counter, dimensions = self._formula(constraint, counter, bindings)
        predicates = []
        for identifier, value in expected.items():
            actual, counter = transform_dimension(DVar(identifier), counter, dimensions)
            predicates.append(actual.arg(0) == (0 if value == Dyn else 1))
            if value != Dyn:
                predicates.append(actual.arg(1) == value)
        self._check_predicate(formula, z3.And(predicates), f"Expected dimension types {expected}; ")


    def _run(self, first_size):
        first = [DVar(1), DVar(2)]
        second = [DVar(3), DVar(4)]
        result1 = [DVar(5), DVar(6)]
        result2 = [DVar(7), DVar(8)]
        source = generate_all_broadcasting_possibilities_no_padding(first, second, result1, result2)
        bindings = self._dimension_bindings({1: first_size, 2: 1, 3: 1, 4: 3})
        self._dimension_results(source, 50, bindings, {5: first_size, 6: 3, 7: first_size, 8: 3})

    def test_generate_all_broadcasting_possibilities_no_padding_each_operand_broadcasts_a_different_axis(self):
        self._run(2)

    def test_generate_all_broadcasting_possibilities_no_padding_zero_dimension_with_singleton(self):
        self._run(0)

    def test_dynamic_dimensions_are_preserved_on_both_results(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_broadcasting_possibilities_no_padding as target,
        )
        source = target([DVar(1)], [DVar(2)], [DVar(3)], [DVar(4)])
        self._dimension_results(source, 50, self._dimension_bindings({1: Dyn, 2: Dyn}), {3: Dyn, 4: Dyn})

    def test_rank_zero_has_no_dimension_constraints(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_broadcasting_possibilities_no_padding as target,
        )
        source = target([], [], [], [])
        self._sat(source, 50, [], True)

    def test_non_singleton_gradual_dimensions_remain_separate(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_broadcasting_possibilities_no_padding as target,
        )
        source = target([DVar(1)], [DVar(2)], [DVar(3)], [DVar(4)])
        self._dimension_results(source, 50, self._dimension_bindings({1: 2, 2: 5}), {3: 2, 4: 5})


if __name__ == "__main__":
    run_tests()
