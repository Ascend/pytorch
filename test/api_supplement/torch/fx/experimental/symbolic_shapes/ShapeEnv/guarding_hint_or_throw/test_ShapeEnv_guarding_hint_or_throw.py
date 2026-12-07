# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.guarding_hint_or_throw 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.guarding_hint_or_throw
API 签名：ShapeEnv.guarding_hint_or_throw(self, expr) -> int | bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | expr 为必传参数 |
| 等价类/边界值 | 已覆盖：常量与无 hint 数据相关错误；多个提示的表达式；优化估计不能作 guard 提示；布尔类型 |
| 正常传参场景 | 已覆盖：整数表达式及布尔表达式的精确 hint 类型 |
| 异常传参场景 | 已覆盖：GuardOnDataDependentSymNode；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode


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

    def test_backed_integer_expression_hint(self):
        env = self._env()
        value = self._backed(env, 7)
        self.assertEqual(env.guarding_hint_or_throw(value.node.expr + 2), 9)
        self.assertEqual(env.guards, [])

    def test_backed_comparisons_return_boolean_hints(self):
        env = self._env()
        value = self._backed(env, 7)
        self.assertIs(env.guarding_hint_or_throw(sympy.Gt(value.node.expr, 3)), True)
        self.assertIs(env.guarding_hint_or_throw(sympy.Lt(value.node.expr, 3)), False)
        self.assertEqual(env.guards, [])

    def test_constant_integer_hint(self):
        env = self._env()
        self.assertEqual(env.guarding_hint_or_throw(sympy.Integer(-2)), -2)

    def test_unbacked_symbol_has_no_hint(self):
        env = self._env()
        with self.assertRaises(GuardOnDataDependentSymNode):
            env.guarding_hint_or_throw(env.create_unbacked_symint().node.expr)

    def test_multi_symbol_expression_combines_backed_hints(self):
        env = self._env()
        left, right = self._backed(env, 7, "left"), self._backed(env, -3, "right")
        self.assertEqual(env.guarding_hint_or_throw(left.node.expr * right.node.expr), -21)
        self.assertEqual(env.guards, [])

    def test_an_unbacked_dependency_cannot_be_replaced_by_an_optimization_estimate(self):
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        self.assertEqual(env.optimization_hint(symbol, fallback=8), 8)
        with self.assertRaises(GuardOnDataDependentSymNode):
            env.guarding_hint_or_throw(symbol)

    def test_symbolic_boolean_constants_keep_python_boolean_result_types(self):
        env = self._env()
        self.assertIs(env.guarding_hint_or_throw(sympy.true), True)
        self.assertIs(env.guarding_hint_or_throw(sympy.false), False)


if __name__ == "__main__":
    run_tests()
