# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.transform_to_z3.transform_to_z3 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.transform_to_z3.transform_to_z3
API 签名：transform_to_z3(constraint, counter, dimension_dict) -> tuple[typing.Any, int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空逻辑约束或映射；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实渐进类型约束、Z3 表达式、静态与动态维度 |
| 传参与不传参 | constraint、counter、dimension_dict 均为必传参数 |
| 等价类/边界值 | 已覆盖：真/假常量、空合取/析取及混合分支；维度冲突；秩不等；未降低约束的错误 |
| 正常传参场景 | 已覆盖：维度相等和嵌套算术约束的 SAT/UNSAT |
| 异常传参场景 | 已覆盖：NotImplementedError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 以 SMT 可满足性或可证明的形状作为 oracle，不声明数值算子或 NPU codegen 覆盖。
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
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_to_z3

from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, Conj, Disj, DVar, T, F
from torch.fx.experimental.migrate_gradual_types.operation import op_add, op_eq


from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT
from torch.fx.experimental.migrate_gradual_types.constraint import TVar
from torch.fx.tensor_type import TensorType

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _sat(self, formula, expected):
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)


    def test_dimension_equality_and_arithmetic_constraints(self):
        variable = DVar(3)
        constraint = Conj([BinConstraintD(variable, 3, op_eq),
                           BinConstraintD(BinConstraintD(variable, 2, op_add), 5, op_eq)])
        formula, counter = transform_to_z3(constraint, 20, {})
        self._sat(formula, True)
        self._sat(z3.And(formula, z3.Int(3) == 4), False)
        self.assertGreaterEqual(counter, 21)

    def test_constant_truth_is_satisfiable(self):
        formula, counter = transform_to_z3(T(), 20, {})
        self._sat(formula, True)
        self.assertEqual(counter, 20)

    def test_constant_false_is_unsatisfiable(self):
        formula, counter = transform_to_z3(F(), 20, {})
        self._sat(formula, False)
        self.assertEqual(counter, 20)

    def test_empty_conjunction_is_true(self):
        formula, counter = transform_to_z3(Conj([]), 20, {})
        self._sat(formula, True)
        self.assertEqual(counter, 20)

    def test_empty_disjunction_is_false(self):
        formula, counter = transform_to_z3(Disj([]), 20, {})
        self._sat(formula, False)
        self.assertEqual(counter, 20)

    def test_mixed_disjunction_accepts_a_true_child(self):
        formula, counter = transform_to_z3(Disj([F(), T()]), 20, {})
        self._sat(formula, True)
        self.assertEqual(counter, 20)

    def test_contradictory_dimension_bindings_are_unsatisfiable(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_to_z3 as target
        source = Conj([BinConstraintD(DVar(3), 2, op_eq), BinConstraintD(DVar(3), 3, op_eq)])
        formula, _ = target(source, 20, {})
        self._sat(formula, False)

    def test_tensor_equality_keeps_rank_and_dimension_values(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_to_z3 as target
        source = BinConstraintT(TensorType([2, 3]), TensorType([2, 3, 1]), op_eq)
        formula, _ = target(source, 20, {})
        self._sat(formula, False)

    def test_unlowered_consistency_constraint_must_be_transformed_first(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_to_z3 as target
        from torch.fx.experimental.migrate_gradual_types.operation import op_consistency
        with self.assertRaises(NotImplementedError):
            target(BinConstraintT(TVar(1), TVar(2), op_consistency), 20, {})


if __name__ == "__main__":
    run_tests()
