# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.generate_flatten_constraints 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.generate_flatten_constraints
API 签名：generate_flatten_constraints(
    start_dim: int,
    end_dim: int,
    input: TVar,
    flattened: TVar,
    n: int,
    counter: int,
) -> tuple[Conj, int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：传入非空符号或非空类型；None 不属于入参域。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：整数维度、秩和计数器；输入和输出张量变量 TVar。 |
| 传参与不传参 | 不适用：均为必选参数。 |
| 等价类/边界值 | 已覆盖：完整区间、内部区间、负 end_dim、秩及计数器。 |
| 正常传参场景 | 已覆盖：生成或返回满足输入条件的约束。 |
| 异常传参场景 | 已覆盖：输出变量不是 TVar 时报 AssertionError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 负 start_dim 不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintD, BinConstraintT, CalcProduct, DVar, TVar
from torch.fx.experimental.migrate_gradual_types.constraint_generator import generate_flatten_constraints
from torch.fx.experimental.migrate_gradual_types.operation import op_eq, op_leq
from torch.fx.tensor_type import TensorType

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_associates_input_tensor_with_requested_rank(self):
        source = TVar(4)
        constraints, _ = generate_flatten_constraints(0, -1, source, TVar(5), 3, 5)
        self.assertEqual(constraints.conjucts[0], BinConstraintT(source, TensorType([DVar(6), DVar(7), DVar(8)]), op_eq))

    def test_middle_axis_uses_exclusive_upper_bound(self):
        output = TVar(9)
        constraints, _ = generate_flatten_constraints(1, 2, TVar(8), output, 4, 9)
        self.assertEqual(constraints.conjucts[1], CalcProduct(1, 3, output, [DVar(10), DVar(11), DVar(12), DVar(13)]))

    def test_negative_end_excludes_trailing_axis(self):
        constraints, _ = generate_flatten_constraints(0, -2, TVar(1), TVar(2), 4, 2)
        self.assertEqual(constraints.conjucts[1].end, 3)

    def test_rank_one_adds_one_nonnegative_dimension_constraint(self):
        constraints, _ = generate_flatten_constraints(0, -1, TVar(1), TVar(2), 1, 2)
        self.assertEqual(constraints.conjucts[2:], [BinConstraintD(0, DVar(3), op_leq)])

    def test_counter_advances_by_rank_from_nonzero_seed(self):
        _, counter = generate_flatten_constraints(0, -1, TVar(1), TVar(2), 4, 15)
        self.assertEqual(counter, 19)

    def test_product_requires_tensor_variable_output(self):
        with self.assertRaisesRegex(AssertionError, "Expected TVar"):
            generate_flatten_constraints(0, -1, TVar(1), DVar(2), 3, 2)


if __name__ == "__main__":
    run_tests()
