# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_consistency_constraints 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_consistency_constraints
API 签名：gen_consistency_constraints(constraint, counter) ->
    tuple[list[torch.fx.experimental.migrate_gradual_types.constraint.Constraint], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 未覆盖：本文件以非空形状或有效逻辑约束为主 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | constraint、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：部分 Dyn 和不同 rank；全动态类型；零维度兼容；负维度不满足自然数约束 |
| 正常传参场景 | 已覆盖：静态 Tensor 形状的一致/冲突 |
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
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, TVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import iterate_till_fixed_point, transform_to_z3

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_consistency_constraints

from torch.fx.experimental.migrate_gradual_types.constraint import Disj
from torch.fx.experimental.migrate_gradual_types.operation import op_consistency


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _tensor_binding(self, identifier, shape):
        value = Dyn if shape == Dyn else TensorType(shape)
        return BinConstraintT(TVar(identifier), value, op_eq)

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


    def _run(self, left, right, expected):
        source = BinConstraintT(TVar(1), TVar(2), op_consistency)
        branches, counter = gen_consistency_constraints(source, 50)
        bindings = [self._tensor_binding(1, left), self._tensor_binding(2, right)]
        self._sat(Disj(branches), counter, bindings, expected)

    def test_equal_static_shapes_are_consistent(self):
        self._run([2, 3], [2, 3], True)

    def test_different_static_extents_are_inconsistent(self):
        self._run([2, 3], [2, 4], False)

    def test_partially_dynamic_dimensions_match_known_extents(self):
        self._run([2, Dyn], [2, 4], True)

    def test_inconsistent_rank_is_rejected(self):
        self._run([2, 3], [2, 3, 4], False)

    def test_all_dynamic_dimensions_are_consistent_with_static_dimensions(self):
        self._run([Dyn, Dyn], [2, 3], True)

    def test_zero_dimensions_are_consistent_only_with_zero_or_dynamic(self):
        self._run([0], [Dyn], True)
        self._run([0], [1], False)

    def test_negative_dimensions_do_not_satisfy_natural_constraints(self):
        self._run([-1, 3], [-1, 3], False)


if __name__ == "__main__":
    run_tests()
