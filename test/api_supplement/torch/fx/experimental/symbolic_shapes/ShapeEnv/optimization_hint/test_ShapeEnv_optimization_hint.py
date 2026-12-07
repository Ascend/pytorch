# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.optimization_hint 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.optimization_hint
API 签名：ShapeEnv.optimization_hint(self, expr, fallback=None) -> int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | fallback 省略及显式提供估计值，验证已知值和未知表达式 |
| 等价类/边界值 | 已覆盖：unbacked fallback 和正无穷；按已知范围夹取估计值；NaN；复数错误 |
| 正常传参场景 | 已覆盖：backed 表达式和常量的无 guard 提示 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.symbolic_shapes import ShapeEnv, DimDynamic
import sys


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _env(self, **kwargs):
        env = ShapeEnv(**kwargs)
        self.addCleanup(env.cleanup)
        return env

    def _backed(self, env, value=7, name="value"):
        return env.create_unspecified_symint_and_symbol(value, LocalSource(name), DimDynamic.DYNAMIC)


    def test_backed_expression_uses_its_hint_without_guard(self):
        env = self._env()
        value = self._backed(env, 7)
        self.assertEqual(env.optimization_hint(value.node.expr * 2), 14)
        self.assertEqual(env.guards, [])

    def test_constant_integer_is_its_own_hint(self):
        env = self._env()
        self.assertEqual(env.optimization_hint(sympy.Integer(-2)), -2)

    def test_unbacked_symbol_uses_supplied_fallback(self):
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        self.assertEqual(env.optimization_hint(symbol, fallback=11), 11)
        self.assertEqual(env.guards, [])

    def test_positive_infinity_uses_largest_machine_integer(self):
        env = self._env()
        self.assertEqual(env.optimization_hint(sympy.oo), sys.maxsize)

    def test_fallback_is_clamped_to_a_known_symbol_range(self):
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        env.constrain_symbol_range(symbol, 2, 5)
        self.assertEqual(env.optimization_hint(symbol, fallback=99), 5)
        self.assertEqual(env.optimization_hint(symbol, fallback=0), 2)
        self.assertEqual(env.guards, [])

    def test_nan_uses_the_explicit_fallback(self):
        env = self._env()
        self.assertEqual(env.optimization_hint(sympy.nan, fallback=13), 13)

    def test_complex_expression_cannot_be_a_dimension_estimate(self):
        env = self._env()
        with self.assertRaises(ValueError):
            env.optimization_hint(sympy.I + 2, fallback=3)


if __name__ == "__main__":
    run_tests()
