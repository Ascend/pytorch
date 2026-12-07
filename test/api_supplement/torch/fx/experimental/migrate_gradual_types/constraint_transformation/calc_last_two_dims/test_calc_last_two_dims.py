# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.calc_last_two_dims 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.calc_last_two_dims
API 签名：calc_last_two_dims(constraint, d) -> tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    torch.fx.experimental.migrate_gradual_types.constraint.Constraint]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：膨胀有效卷积核；保持空间尺寸的填充；错误约束类型 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | constraint、d 均为必传参数 |
| 等价类/边界值 | 已覆盖：池化及不等轴的 kernel/stride/padding；膨胀有效卷积核；保持空间尺寸的填充；错误约束类型 |
| 正常传参场景 | 已覆盖：卷积最后两维的公式约束 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, Conj, DVar, TVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point,
    transform_dimension,
    transform_to_z3,
)

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import calc_last_two_dims

from torch.fx.experimental.migrate_gradual_types.constraint import CalcConv, CalcMaxPool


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

    def _dimension_results(self, constraint, counter, bindings, expected):
        formula, counter, dimensions = self._formula(constraint, counter, bindings)
        predicates = []
        for identifier, value in expected.items():
            actual, counter = transform_dimension(DVar(identifier), counter, dimensions)
            predicates.append(actual.arg(0) == (0 if value == Dyn else 1))
            if value != Dyn:
                predicates.append(actual.arg(1) == value)
        self._check_predicate(formula, z3.And(predicates), f"Expected dimension types {expected}; ")

    def _run(self, constraint, expected):
        output_dims = [DVar(index) for index in range(7, 11)]
        height, width = calc_last_two_dims(constraint, output_dims)
        bindings = self._dimension_bindings({5: 9, 6: 11})
        self._dimension_results(Conj([height, width]), 50, bindings, expected)

    def test_convolution_spatial_formula(self):
        dims = [DVar(index) for index in range(3, 7)]
        self._run(CalcConv(TVar(2), TVar(1), 5, 3, 0, 1, 1, dims), {9: 7, 10: 9})

    def test_maxpool_nonuniform_spatial_formula(self):
        dims = [DVar(index) for index in range(3, 7)]
        self._run(CalcMaxPool(TVar(2), TVar(1), (2, 3), (0, 1), (2, 3), 1, dims), {9: 4, 10: 4})

    def test_dilation_changes_effective_kernel_size(self):
        dims = [DVar(index) for index in range(3, 7)]
        self._run(CalcConv(TVar(2), TVar(1), 5, 3, 0, 1, 2, dims), {9: 5, 10: 7})

    def test_padding_preserves_spatial_extent_for_an_odd_kernel(self):
        dims = [DVar(index) for index in range(3, 7)]
        self._run(CalcConv(TVar(2), TVar(1), 5, 3, 1, 1, 1, dims), {9: 9, 10: 11})

    def test_unrelated_constraint_cannot_supply_spatial_parameters(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import calc_last_two_dims as target
        from torch.fx.experimental.migrate_gradual_types.constraint import T
        with self.assertRaises(AssertionError):
            target(T(), [DVar(index) for index in range(4)])


if __name__ == "__main__":
    run_tests()
