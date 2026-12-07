# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.apply_padding 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.apply_padding
API 签名：apply_padding(e1_var, e11, e2, e12, d2, d11, d12, counter) ->
    tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint, int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：非空和零尺寸输入/输出 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | e1_var、e11、e2、e12、d2、d11、d12、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：补两个前导维度及零尺寸；动态短操作数；最大支持秩；无可补齐轴的分支 |
| 正常传参场景 | 已覆盖：短输入补一个前导维度再广播 |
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
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, DVar, TVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point,
    transform_to_z3,
    transform_var,
)

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import apply_padding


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


    def _run(self, short_shape, long_shape, expected):
        rank = len(long_shape)
        second = [DVar(10 + index) for index in range(rank)]
        first_output = [DVar(20 + index) for index in range(rank)]
        second_output = [DVar(30 + index) for index in range(rank)]
        e11 = BinConstraintT(TVar(3), TensorType(first_output), op_eq)
        e2 = BinConstraintT(TVar(2), TensorType(second), op_eq)
        e12 = BinConstraintT(TVar(4), TensorType(second_output), op_eq)
        transformed, counter = apply_padding(TVar(1), e11, e2, e12, second, first_output, second_output, 50)
        bindings = [self._tensor_binding(1, short_shape), self._tensor_binding(2, long_shape)]
        self._tensor_results(transformed, counter, bindings, {3: expected, 4: expected})

    def test_apply_padding_one_leading_padding_dimension(self):
        self._run([3], [2, 1], [2, 3])

    def test_apply_padding_two_padding_dimensions_and_zero_length(self):
        self._run([0], [2, 4, 1], [2, 4, 0])

    def test_padding_preserves_dynamic_dimensions_in_the_short_operand(self):
        self._run([Dyn], [2, 1], [2, Dyn])

    def test_three_leading_axes_are_padded_at_the_supported_rank_limit(self):
        self._run([3], [2, 4, 5, 1], [2, 4, 5, 3])

    def test_equal_rank_has_no_padding_branch(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import apply_padding as target
        from torch.fx.experimental.migrate_gradual_types.constraint import Disj
        result, counter = target(TVar(1), None, None, None, [DVar(2)], [DVar(3)], [DVar(4)], 50)
        self.assertEqual(result, Disj([]))
        self.assertEqual(counter, 50)


if __name__ == "__main__":
    run_tests()
