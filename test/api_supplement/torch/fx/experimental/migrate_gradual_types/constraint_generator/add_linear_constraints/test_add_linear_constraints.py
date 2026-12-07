# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.add_linear_constraints 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.add_linear_constraints
API 签名：add_linear_constraints(dims1, dims2, in_features, out_features) ->
    list[torch.fx.experimental.migrate_gradual_types.constraint.Constraint]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空维度、空分支或空约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：维度变量、静态维度、动态类型或真实回调 |
| 传参与不传参 | dims1、dims2、in_features、out_features 均为必传参数 |
| 等价类/边界值 | 已覆盖：空维度和输入输出 rank 不等；无 batch 输入；符号特征参数；多个前导轴的约束 |
| 正常传参场景 | 已覆盖：batch 相等及输入/输出 feature 尺寸约束 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 约束场景使用 Z3 的 SAT/UNSAT 作为独立结果断言；不声明数值算子执行或 NPU codegen 覆盖。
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

from torch.fx.experimental.migrate_gradual_types.constraint_generator import add_linear_constraints


import z3
from torch.fx.experimental.migrate_gradual_types.constraint import Conj, DVar
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    D, iterate_till_fixed_point, transform_dimension, transform_to_z3,
)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _check(self, constraints, assignments, expected):
        normalized, counter = iterate_till_fixed_point(Conj(constraints), 50)
        dimensions = {}
        formula, counter = transform_to_z3(normalized, counter, dimensions)
        solver = z3.Solver()
        solver.add(formula)
        for variable, concrete in assignments.items():
            encoded, counter = transform_dimension(DVar(variable), counter, dimensions)
            solver.add(encoded == D(1, concrete))
        self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)

    def test_batch_and_feature_dimensions_have_correct_relations(self):
        constraints = add_linear_constraints([DVar(1), DVar(2)], [DVar(3), DVar(4)], 5, 7)
        self._check(constraints, {1: 2, 2: 5, 3: 2, 4: 7}, True)
        self._check(constraints, {1: 2, 2: 4, 3: 2, 4: 7}, False)
        self._check(constraints, {1: 2, 2: 5, 3: 3, 4: 7}, False)
        self._check(constraints, {1: 2, 2: 5, 3: 2, 4: 8}, False)

    def test_empty_dimension_lists_have_no_constraints(self):
        self.assertEqual(add_linear_constraints([], [], 5, 7), [])

    def test_unequal_ranks_are_rejected(self):
        with self.assertRaises(AssertionError):
            add_linear_constraints([DVar(1)], [DVar(2), DVar(3)], 5, 7)

    def test_feature_only_input_has_no_batch_constraints(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import add_linear_constraints as target
        constraints = target([DVar(1)], [DVar(2)], 3, 4)
        self._check(constraints, {1: 3, 2: 4}, True)
        self._check(constraints, {1: 3, 2: 5}, False)

    def test_symbolic_feature_parameters_are_bound_independently(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import add_linear_constraints as target
        constraints = target([DVar(1)], [DVar(2)], DVar(3), DVar(4))
        self._check(constraints, {1: 5, 2: 7, 3: 5, 4: 7}, True)
        self._check(constraints, {1: 5, 2: 7, 3: 6, 4: 7}, False)

    def test_every_leading_axis_must_match_the_output(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_generator import add_linear_constraints as target
        constraints = target([DVar(1), DVar(2), DVar(3)], [DVar(4), DVar(5), DVar(6)], 3, 4)
        self._check(constraints, {1: 0, 2: 2, 3: 3, 4: 0, 5: 2, 6: 4}, True)
        self._check(constraints, {1: 0, 2: 2, 3: 3, 4: 0, 5: 5, 6: 4}, False)


if __name__ == "__main__":
    run_tests()
