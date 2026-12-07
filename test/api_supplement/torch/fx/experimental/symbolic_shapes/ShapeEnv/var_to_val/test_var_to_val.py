# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.var_to_val 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.var_to_val
API 签名：ShapeEnv.var_to_val: dict[sympy.Symbol, sympy.Integer]（只读属性）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 只读属性，读取时无调用参数 |
| 等价类/边界值 | 已覆盖：后续符号登记在旧视图中可见；排除无提示符号；环境视图独立；弃用警告控制 |
| 正常传参场景 | 已覆盖：兼容属性与 backing map 的同一视图 |
| 异常传参场景 | 已覆盖：FutureWarning；各异常的触发条件见测试方法 |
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

    def test_var_to_val_deprecated_view_exposes_backed_value_map(self):
        env = self._env()
        value = self._backed(env, 7)
        with unittest.TestCase.assertWarns(self, FutureWarning):
            values = env.var_to_val
        self.assertIs(values, env.backed_var_to_val)
        self.assertEqual(values[value.node.expr], 7)

    def test_var_to_val_view_tracks_later_symbol_registrations(self):
        env = self._env()
        with unittest.TestCase.assertWarns(self, FutureWarning):
            values = env.var_to_val
        before = len(values)
        value = self._backed(env, -3)
        self.assertEqual(len(values), before + 1)
        self.assertEqual(values[value.node.expr], sympy.Integer(-3))

    def test_unbacked_symbols_are_not_reported_as_backed_values(self):
        import warnings
        env = self._env()
        value = env.create_unbacked_symint()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            values = env.var_to_val
        self.assertNotIn(value.node.expr, values)

    def test_separate_environments_do_not_share_the_deprecated_value_view(self):
        import warnings
        left, right = self._env(), self._env()
        self._backed(left, 7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertIsNot(left.var_to_val, right.var_to_val)
            self.assertEqual(right.var_to_val, {})

    def test_deprecation_warning_can_be_promoted_to_an_error(self):
        import warnings
        env = self._env()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                _ = env.var_to_val


if __name__ == "__main__":
    run_tests()
