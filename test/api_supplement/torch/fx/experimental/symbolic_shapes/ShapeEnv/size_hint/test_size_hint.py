# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.size_hint 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.size_hint
API 签名：ShapeEnv.size_hint(self, expr, *, allow_none=False) -> sympy.Basic | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | allow_none 缺省及显式允许返回 None，区分已知尺寸和未知尺寸 |
| 等价类/边界值 | 已覆盖：无 hint 时 allow_none 和异常分支；存在的零提示；符号消去；弃用警告控制 |
| 正常传参场景 | 已覆盖：带 backing 值的表达式与常量提示 |
| 异常传参场景 | 已覆盖：FutureWarning、GuardOnDataDependentSymNode；各异常的触发条件见测试方法 |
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

    def test_backed_expression_returns_numeric_hint(self):
        env = self._env()
        value = self._backed(env, 7)
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertEqual(env.size_hint(value.node.expr * 2), 14)
        self.assertEqual(env.guards, [])

    def test_constant_hint_is_guard_free(self):
        env = self._env()
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertEqual(env.size_hint(sympy.Integer(0)), 0)
        self.assertEqual(env.guards, [])

    def test_allow_none_for_unknown_size(self):
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertIsNone(env.size_hint(symbol, allow_none=True))

    def test_unknown_size_raises_by_default(self):
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        with unittest.TestCase.assertWarns(self, FutureWarning):
            with self.assertRaises(GuardOnDataDependentSymNode):
                env.size_hint(symbol)

    def test_allow_none_does_not_discard_an_available_zero_hint(self):
        import warnings
        env = self._env()
        value = self._backed(env, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual(env.size_hint(value.node.expr, allow_none=True), 0)
        self.assertEqual(env.guards, [])

    def test_cancelling_an_unbacked_symbol_has_a_known_constant_hint(self):
        import warnings
        env = self._env()
        symbol = env.create_unbacked_symint().node.expr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual(env.size_hint(sympy.expand(symbol - symbol + 2)), 2)

    def test_deprecation_warning_can_be_promoted_to_an_error(self):
        import warnings
        env = self._env()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                env.size_hint(sympy.Integer(7))


if __name__ == "__main__":
    run_tests()
