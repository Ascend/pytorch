# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.DimConstraints.rewrite_with_congruences 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.DimConstraints.rewrite_with_congruences
API 签名：DimConstraints.rewrite_with_congruences(self, s, expr) -> _SympyT

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空状态、约束或记录 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、SymPy 表达式及对应默认/显式参数 |
| 传参与不传参 | s、expr 均为必传参数 |
| 等价类/边界值 | 已覆盖：不同同余解、反例及不需重写的表达式；单位除数；仿射分子；常量表达式 |
| 正常传参场景 | 已覆盖：FloorDiv/模重写及同余约束的语义 |
| 异常传参场景 | 未覆盖：无稳定异常契约 |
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

import sympy
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import DimConstraints

from torch.utils._sympy.functions import FloorDiv, PythonMod


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _constraints(self, debug=True, dynamic=True):
        symbol = sympy.Symbol("s_ut", integer=True, positive=True)
        source = LocalSource("batch")
        constraints = DimConstraints({symbol: [source]}, {symbol: sympy.Integer(6)},
                                     {symbol} if dynamic else set(), {source.name: "batch"} if debug else {})
        return constraints, symbol, source

    def test_floor_division_records_congruence_and_keeps_matching_values(self):
        constraints, symbol, _ = self._constraints()
        expression = FloorDiv(symbol, 4)
        rewritten = constraints.rewrite_with_congruences(symbol, expression)
        self.assertEqual(sympy.simplify(rewritten - (symbol - 2) / 4), 0)
        self.assertTrue(constraints._congruences[symbol])
        for value in (2, 6, 10):
            self.assertEqual(expression.subs(symbol, value), rewritten.subs(symbol, value))
            self.assertTrue(all(item.subs(symbol, value) == 0 for item in constraints._congruences[symbol]))
        self.assertTrue(any(item.subs(symbol, 7) != 0 for item in constraints._congruences[symbol]))

    def test_modulo_is_specialized_to_the_hint_remainder(self):
        constraints, symbol, _ = self._constraints()
        self.assertEqual(constraints.rewrite_with_congruences(symbol, PythonMod(symbol, 4)), 2)
        self.assertTrue(constraints._congruences[symbol])

    def test_linear_expression_remains_unchanged(self):
        constraints, symbol, _ = self._constraints()
        linear = symbol * 3 + 1
        self.assertEqual(constraints.rewrite_with_congruences(symbol, linear), linear)

    def test_unit_divisor_needs_no_remainder_specialization(self):
        constraints, symbol, _ = self._constraints()
        result = constraints.rewrite_with_congruences(symbol, FloorDiv(symbol, 1))
        self.assertEqual(result, symbol)

    def test_affine_numerator_keeps_values_on_the_matching_congruence_class(self):
        constraints, symbol, _ = self._constraints()
        expression = FloorDiv(2 * symbol + 1, 4)
        rewritten = constraints.rewrite_with_congruences(symbol, expression)
        for value in (2, 6, 10):
            self.assertEqual(expression.subs(symbol, value), rewritten.subs(symbol, value))
        self.assertTrue(constraints._congruences[symbol])

    def test_constant_expression_remains_constant(self):
        constraints, symbol, _ = self._constraints()
        self.assertEqual(constraints.rewrite_with_congruences(symbol, sympy.Integer(7)), 7)


if __name__ == "__main__":
    run_tests()
