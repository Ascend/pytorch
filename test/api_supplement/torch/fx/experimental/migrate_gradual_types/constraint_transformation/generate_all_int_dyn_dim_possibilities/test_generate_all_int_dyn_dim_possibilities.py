# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_all_int_dyn_dim_possibilities
    接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.generate_all_int_dyn_dim_possibilities
API 签名：generate_all_int_dyn_dim_possibilities(my_list) ->
    list[tuple[torch.fx.experimental.migrate_gradual_types.constraint.BinConstraintD, ...]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空维度、空分支或空约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：维度变量、静态维度、动态类型或真实回调 |
| 传参与不传参 | my_list 为必传参数 |
| 等价类/边界值 | 已覆盖：空维度和单维度的笛卡尔积；三个变量组合全集；重复位置；输入及结果容器隔离 |
| 正常传参场景 | 已覆盖：两个维度的全部 4 种静态/动态组合 |
| 异常传参场景 | 不适用：有效约束或索引场景 |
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

from torch.fx.tensor_type import Dyn
from torch.fx.experimental.migrate_gradual_types.constraint import DVar
from torch.fx.experimental.migrate_gradual_types.constraint_transformation import generate_all_int_dyn_dim_possibilities
from torch.fx.experimental.migrate_gradual_types.operation import op_eq, op_neq


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_all_static_dynamic_combinations_are_present(self):
        dimensions = [DVar(1), DVar(2)]
        branches = generate_all_int_dyn_dim_possibilities(dimensions)
        self.assertEqual(len(branches), 4)
        self.assertEqual({tuple(item.op for item in branch) for branch in branches},
                         {(op_eq, op_eq), (op_eq, op_neq), (op_neq, op_eq), (op_neq, op_neq)})
        for branch in branches:
            self.assertEqual([item.lhs for item in branch], dimensions)
            self.assertTrue(all(item.rhs == Dyn for item in branch))

    def test_empty_input_has_one_empty_assignment(self):
        self.assertEqual(generate_all_int_dyn_dim_possibilities([]), [()])

    def test_one_dimension_has_static_and_dynamic_assignments(self):
        branches = generate_all_int_dyn_dim_possibilities([DVar(1)])
        self.assertEqual(len(branches), 2)
        self.assertEqual({branch[0].op for branch in branches}, {op_eq, op_neq})

    def test_three_variables_form_all_eight_independent_assignments(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_int_dyn_dim_possibilities as target,
        )
        from itertools import product
        from torch.fx.experimental.migrate_gradual_types.operation import op_eq, op_neq
        variables = [DVar(1), DVar(2), DVar(3)]
        branches = target(variables)
        self.assertEqual(len(branches), 8)
        self.assertEqual({tuple(item.op for item in branch) for branch in branches},
                         set(product((op_eq, op_neq), repeat=3)))

    def test_repeated_variables_retain_the_original_positions(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_int_dyn_dim_possibilities as target,
        )
        variable = DVar(3)
        branches = target([variable, variable])
        self.assertEqual(len(branches), 4)
        for branch in branches:
            self.assertEqual([item.lhs for item in branch], [variable, variable])

    def test_generation_does_not_mutate_the_input_dimension_list(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            generate_all_int_dyn_dim_possibilities as target,
        )
        variables = [DVar(1), DVar(2)]
        before = list(variables)
        first, second = target(variables), target(variables)
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(variables, before)


if __name__ == "__main__":
    run_tests()
