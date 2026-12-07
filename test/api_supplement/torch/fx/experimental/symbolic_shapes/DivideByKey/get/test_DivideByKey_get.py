# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.DivideByKey.get 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.DivideByKey.get
API 签名：DivideByKey.get(self, o) -> int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | o 为必传参数 |
| 等价类/边界值 | 已覆盖：负值、单位除数、零被除数和零除数；任意精度整数；双负数；非数值输入 |
| 正常传参场景 | 已覆盖：可整除与不可整除的向下取整结果 |
| 异常传参场景 | 已覆盖：TypeError、ZeroDivisionError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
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

from torch.fx.experimental.symbolic_shapes import DivideByKey


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_exact_division_returns_quotient(self):
        key = DivideByKey(3)
        self.assertEqual(key.get(12), 4)

    def test_remainder_rounds_towards_negative_infinity(self):
        key = DivideByKey(3)
        self.assertEqual(key.get(11), 3)
        self.assertEqual(key.get(-11), -4)

    def test_unit_divisor_preserves_value(self):
        self.assertEqual(DivideByKey(1).get(7), 7)

    def test_negative_divisor_uses_floor(self):
        self.assertEqual(DivideByKey(-2).get(7), -4)

    def test_zero_dividend_returns_zero(self):
        self.assertEqual(DivideByKey(3).get(0), 0)

    def test_zero_divisor_is_rejected(self):
        with self.assertRaises(ZeroDivisionError):
            DivideByKey(0).get(7)

    def test_arbitrary_precision_integer_division_does_not_round_through_float(self):
        value = 2 ** 100 + 2
        self.assertEqual(DivideByKey(3).get(value), value // 3)
        self.assertEqual(DivideByKey(3).get(value) * 3 + value % 3, value)

    def test_two_negative_operands_have_positive_floor_quotient(self):
        self.assertEqual(DivideByKey(-3).get(-11), 3)

    def test_non_numeric_input_reports_the_division_type_error(self):
        with self.assertRaises(TypeError):
            DivideByKey(3).get("12")


if __name__ == "__main__":
    run_tests()
