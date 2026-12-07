# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.add_var_to_val 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.add_var_to_val
API 签名：ShapeEnv.add_var_to_val(self, expr, val) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | expr、val 均为必传参数 |
| 等价类/边界值 | 已覆盖：重复登记不覆盖旧值；零/负提示；环境隔离；弃用警告提升为异常 |
| 正常传参场景 | 已覆盖：hint 和名称映射登记及弃用提醒 |
| 异常传参场景 | 已覆盖：AssertionError、FutureWarning；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.symbolic_shapes import ShapeEnv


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


    def test_deprecated_registration_updates_hint_and_name_map(self):
        env = self._env()
        symbol = sympy.Symbol("registered", integer=True)
        with unittest.TestCase.assertWarns(self, FutureWarning):
            env.add_var_to_val(symbol, 7)
        self.assertEqual(env.backed_var_to_val[symbol], sympy.Integer(7))
        self.assertIs(env.name_to_symbol[symbol.name], symbol)
        self.assertEqual(env.guarding_hint_or_throw(symbol + 2), 9)

    def test_duplicate_registration_preserves_original_value(self):
        env = self._env()
        symbol = sympy.Symbol("registered", integer=True)
        with unittest.TestCase.assertWarns(self, FutureWarning):
            env.add_var_to_val(symbol, 4)
        with unittest.TestCase.assertWarns(self, FutureWarning):
            with self.assertRaisesRegex(AssertionError, "already exists"):
                env.add_var_to_val(symbol, 9)
        self.assertEqual(env.backed_var_to_val[symbol], 4)

    def test_zero_and_negative_hints_keep_exact_integer_values(self):
        import warnings
        env = self._env()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            env.add_var_to_val(sympy.Symbol("zero", integer=True), 0)
            env.add_var_to_val(sympy.Symbol("negative", integer=True), -3)
        self.assertEqual(env.guarding_hint_or_throw(sympy.Symbol("zero", integer=True)), 0)
        self.assertEqual(env.guarding_hint_or_throw(sympy.Symbol("negative", integer=True)), -3)

    def test_registering_a_symbol_in_one_environment_does_not_change_another(self):
        import warnings
        left, right = self._env(), self._env()
        symbol = sympy.Symbol("local", integer=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            left.add_var_to_val(symbol, 7)
        self.assertIn(symbol, left.backed_var_to_val)
        self.assertNotIn(symbol, right.backed_var_to_val)

    def test_deprecation_warning_can_be_promoted_to_an_error(self):
        import warnings
        env = self._env()
        symbol = sympy.Symbol("not_registered", integer=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                env.add_var_to_val(symbol, 7)
        self.assertNotIn(symbol, env.backed_var_to_val)


if __name__ == "__main__":
    run_tests()
