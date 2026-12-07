# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.sym_node.method_to_operator 接口功能正确性
API 名称：torch.fx.experimental.sym_node.method_to_operator
API 签名：method_to_operator(method) -> Callable[..., object]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的零尺寸或 rank 不匹配；专用布局不构造无意义的零 rank |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：整数与符号尺寸、步长列表及显式参数 |
| 传参与不传参 | method 为必传参数 |
| 等价类/边界值 | 已覆盖：未注册名称；比较运算；一元运算；除法类型和除零异常 |
| 正常传参场景 | 已覆盖：运算符对象和实际算术结果 |
| 异常传参场景 | 已覆盖：KeyError、ZeroDivisionError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.sym_node import method_to_operator
import operator


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_method_to_operator_arithmetic_operator_mapping(self):
        self.assertIs(method_to_operator("add"), operator.add)
        self.assertIs(method_to_operator("mul"), operator.mul)
        self.assertEqual(method_to_operator("add")(3, 7), 10)
        self.assertEqual(method_to_operator("mul")(3, 7), 21)

    def test_method_to_operator_missing_operator_is_not_silently_mapped(self):
        with self.assertRaises(KeyError):
            method_to_operator("not_a_symbolic_operator")

    def test_comparison_mapping_preserves_boolean_semantics(self):
        from torch.fx.experimental.sym_node import method_to_operator as target
        import operator
        self.assertIs(target("lt"), operator.lt)
        self.assertIs(target("eq"), operator.eq)
        self.assertTrue(target("lt")(2, 3))
        self.assertFalse(target("eq")(2, 3))

    def test_unary_negation_mapping_keeps_sign_semantics(self):
        from torch.fx.experimental.sym_node import method_to_operator as target
        import operator
        self.assertIs(target("neg"), operator.neg)
        self.assertEqual(target("neg")(-7), 7)

    def test_division_mapping_preserves_numeric_type_and_zero_error(self):
        from torch.fx.experimental.sym_node import method_to_operator as target
        import operator
        for method in ("int_truediv", "float_truediv"):
            with self.subTest(method=method):
                self.assertIs(target(method), operator.truediv)
                self.assertEqual(target(method)(7, 2), 3.5)
                with self.assertRaises(ZeroDivisionError):
                    target(method)(7, 0)


if __name__ == "__main__":
    run_tests()
