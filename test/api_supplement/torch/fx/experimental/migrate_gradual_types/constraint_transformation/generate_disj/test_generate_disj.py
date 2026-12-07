# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_disj 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_disj
API 签名：generate_disj(constraint, counter) -> tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空逻辑容器 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | constraint、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：空容器逻辑单位元和假子句；嵌套混合布尔逻辑；子约束共享变量计数器；错误类型 |
| 正常传参场景 | 已覆盖：递归转换子 precision 约束 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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
from torch.fx.tensor_type import TensorType
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, TVar
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import iterate_till_fixed_point, transform_to_z3

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_disj

from torch.fx.experimental.migrate_gradual_types.constraint import Disj, F
from torch.fx.experimental.migrate_gradual_types.operation import op_precision


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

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


    def test_child_precision_constraints_are_transformed(self):
        child = BinConstraintT(TensorType([2, 3]), TensorType([2, 3]), op_precision)
        source = Disj([child])
        transformed, counter = generate_disj(source, 50)
        self._sat(transformed, counter, [], True)

    def test_empty_disjunction_is_false(self):
        transformed, counter = generate_disj(Disj([]), 50)
        self._sat(transformed, counter, [], False)

    def test_single_false_child_stays_false(self):
        transformed, counter = generate_disj(Disj([F()]), 50)
        self._sat(transformed, counter, [], False)

    def test_nested_mixed_boolean_constraints_keep_their_logic(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_disj as target
        from torch.fx.experimental.migrate_gradual_types.constraint import Conj, Disj, T, F
        source = Disj([Conj([T(), T()]), Disj([F(), T()])])
        result, counter = target(source, 50)
        self._sat(result, counter, [], True)

    def test_children_which_allocate_dimensions_advance_one_shared_counter(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_disj as target
        from torch.fx.experimental.migrate_gradual_types.operation import op_leq
        source = Disj([BinConstraintT(TVar(1), 1, op_leq), BinConstraintT(TVar(2), 1, op_leq)])
        result, counter = target(source, 50)
        self.assertEqual(counter, 52)
        self.assertEqual(len(result.disjuncts), 2)

    def test_unrelated_constraint_class_is_rejected(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_disj as target
        from torch.fx.experimental.migrate_gradual_types.constraint import T
        with self.assertRaises(TypeError):
            target(T(), 50)


if __name__ == "__main__":
    run_tests()
