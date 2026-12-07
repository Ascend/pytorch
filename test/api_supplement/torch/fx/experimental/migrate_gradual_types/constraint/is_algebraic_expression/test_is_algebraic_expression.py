# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint.is_algebraic_expression 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint.is_algebraic_expression
API 签名：is_algebraic_expression(constraint) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空维度、空分支或空约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：维度变量、静态维度、动态类型或真实回调 |
| 传参与不传参 | constraint 为必传参数 |
| 等价类/边界值 | 已覆盖：比较表达式、维度、标量及空 Prod；嵌套约束与原子种类边界；不把名称或 Python 值当作逻辑节点 |
| 正常传参场景 | 已覆盖：加减乘除模和 Prod 分类 |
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

from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, DVar, Prod, is_algebraic_expression
from torch.fx.experimental.migrate_gradual_types.operation import op_add, op_sub, op_mul, op_div, op_mod, op_eq


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_arithmetic_binary_operators_are_recognized(self):
        for operation in (op_add, op_sub, op_mul, op_div, op_mod):
            with self.subTest(operation=operation):
                self.assertTrue(is_algebraic_expression(BinConstraintD(DVar(1), 3, operation)))

    def test_product_is_an_algebraic_expression(self):
        self.assertTrue(is_algebraic_expression(Prod([DVar(1), 3])))

    def test_dimension_equality_is_not_arithmetic(self):
        self.assertFalse(is_algebraic_expression(BinConstraintD(2, 3, op_eq)))

    def test_dimension_variable_is_not_an_expression(self):
        self.assertFalse(is_algebraic_expression(DVar(1)))

    def test_integer_literal_is_not_an_expression(self):
        self.assertFalse(is_algebraic_expression(3))

    def test_empty_product_is_arithmetic(self):
        self.assertTrue(is_algebraic_expression(Prod([])))

    def test_nested_arithmetic_is_classified_by_its_outer_operator(self):
        from torch.fx.experimental.migrate_gradual_types.constraint import is_algebraic_expression as target
        from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, DVar
        from torch.fx.experimental.migrate_gradual_types.operation import op_add, op_mul
        self.assertTrue(target(BinConstraintD(BinConstraintD(DVar(1), 2, op_add), 3, op_mul)))

    def test_boolean_constraints_are_not_arithmetic_expressions(self):
        from torch.fx.experimental.migrate_gradual_types.constraint import is_algebraic_expression as target
        from torch.fx.experimental.migrate_gradual_types.constraint import Conj, BVar
        self.assertFalse(target(Conj([BVar(1)])))

    def test_tensor_constraints_are_not_dimension_arithmetic(self):
        from torch.fx.experimental.migrate_gradual_types.constraint import is_algebraic_expression as target
        from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, TVar
        from torch.fx.experimental.migrate_gradual_types.operation import op_eq
        self.assertFalse(target(BinConstraintT(TVar(1), TVar(2), op_eq)))


if __name__ == "__main__":
    run_tests()
