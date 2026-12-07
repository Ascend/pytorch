# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_all_reshape_possibilities 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_all_reshape_possibilities
API 签名：gen_all_reshape_possibilities(list_of_dims, target) ->
    torch.fx.experimental.migrate_gradual_types.constraint.Constraint

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 未覆盖：本文件以非空形状或有效逻辑约束为主 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | list_of_dims、target 均为必传参数 |
| 等价类/边界值 | 已覆盖：单个 Dyn 与已知维度的整除条件；全动态来源；单位因子；零元素数 |
| 正常传参场景 | 已覆盖：全静态元素数相等/不等 |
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
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import iterate_till_fixed_point, transform_to_z3

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_all_reshape_possibilities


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


    def _run(self, first, second, expected):
        constraint = gen_all_reshape_possibilities([DVar(1), DVar(2)], [2, 3])
        self._sat(constraint, 50, self._dimension_bindings({1: first, 2: second}), expected)

    def test_static_shape_matches_equal_element_count(self):
        self._run(2, 3, True)

    def test_static_shape_rejects_different_element_count(self):
        self._run(2, 4, False)

    def test_dynamic_factor_admits_divisible_target(self):
        self._run(Dyn, 2, True)

    def test_dynamic_factor_cannot_fix_indivisible_target(self):
        self._run(Dyn, 4, False)

    def test_all_dynamic_source_dimensions_keep_reshape_possible(self):
        self._run(Dyn, Dyn, True)

    def test_unit_factor_allows_a_single_dynamic_source_dimension(self):
        self._run(1, Dyn, True)

    def test_empty_static_source_can_match_an_empty_target_product(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            gen_all_reshape_possibilities as target,
        )
        constraint = target([DVar(1), DVar(2)], [0, 3])
        self._sat(constraint, 50, self._dimension_bindings({1: 0, 2: 2}), True)


if __name__ == "__main__":
    run_tests()
