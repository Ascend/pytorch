# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_broadcasting_constraints 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_broadcasting_constraints
API 签名：gen_broadcasting_constraints(e1, e2, e11, e12, i, counter) ->
    tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    list[torch.fx.experimental.migrate_gradual_types.constraint.BinConstraintD], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 未覆盖：本文件以非空形状或有效逻辑约束为主 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | e1、e2、e11、e12、i、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：左/右操作数分别需要 padding；已广播操作数；补齐后的匹配尾部；自然数维度约束 |
| 正常传参场景 | 已覆盖：返回的等 rank 广播分支 |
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
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point,
    transform_to_z3,
    transform_var,
)

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_broadcasting_constraints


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

    def _tensor_results(self, constraint, counter, bindings, expected):
        formula, counter, dimensions = self._formula(constraint, counter, bindings)
        predicates = []
        for identifier, shape in expected.items():
            actual, counter = transform_var(TVar(identifier), counter, dimensions)
            if shape == Dyn:
                dynamic, counter = transform_var(Dyn, counter, dimensions)
                predicates.append(actual == dynamic)
                continue
            sort = actual.sort()
            constructor = next(index for index in range(sort.num_constructors())
                               if sort.constructor(index).name() == f"tensor{len(shape)}")
            predicates.append(sort.recognizer(constructor)(actual))
            for index, dimension in enumerate(shape):
                encoded = sort.accessor(constructor, index)(actual)
                dimension_sort = encoded.sort()
                tag = dimension_sort.accessor(0, 0)(encoded)
                value = dimension_sort.accessor(0, 1)(encoded)
                predicates.append(tag == (0 if dimension == Dyn else 1))
                if dimension != Dyn:
                    predicates.append(value == dimension)
        self._check_predicate(formula, z3.And(predicates), f"Expected tensor types {expected}; ")

    def _run(self, left, right, branch):
        plain, first_padded, second_padded, naturals, counter = gen_broadcasting_constraints(
            TVar(1), TVar(2), TVar(3), TVar(4), 2, 50)
        selected = (plain, first_padded, second_padded)[branch]
        constraint = Conj([selected, *naturals])
        bindings = [self._tensor_binding(1, left), self._tensor_binding(2, right)]
        self._tensor_results(constraint, counter, bindings, {3: [2, 3], 4: [2, 3]})

    def test_equal_rank_broadcast_branch(self):
        self._run([2, 1], [1, 3], 0)

    def test_left_operand_is_padded(self):
        self._run([3], [2, 1], 1)

    def test_right_operand_is_padded(self):
        self._run([2, 1], [3], 2)

    def test_equal_rank_branch_accepts_an_already_broadcasted_operand(self):
        self._run([2, 3], [1, 3], 0)

    def test_padded_left_operand_keeps_an_already_matching_tail(self):
        self._run([3], [2, 3], 1)

    def test_negative_dimension_is_rejected_by_natural_constraints(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            gen_broadcasting_constraints as target,
        )
        from torch.fx.experimental.migrate_gradual_types.constraint import Disj
        plain, first, second, naturals, counter = target(TVar(1), TVar(2), TVar(3), TVar(4), 2, 50)
        source = Conj([Disj([plain, first, second]), *naturals])
        self._sat(source, counter, [self._tensor_binding(1, [-2, 3]), self._tensor_binding(2, [1, 3])], False)


if __name__ == "__main__":
    run_tests()
