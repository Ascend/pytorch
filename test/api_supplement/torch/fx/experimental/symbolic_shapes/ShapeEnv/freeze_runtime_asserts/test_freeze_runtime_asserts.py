# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.freeze_runtime_asserts 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.freeze_runtime_asserts
API 签名：ShapeEnv.freeze_runtime_asserts(self) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：空状态、重复冻结和普通 guard 策略独立；冻结后静态断言；普通 guard 策略；冻结标志与延迟断言记录 |
| 正常传参场景 | 已覆盖：runtime assert 冻结策略位及已有断言保留 |
| 异常传参场景 | 不适用：有效符号状态操作 |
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

from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import ShapeEnv, DimDynamic
from torch.fx.experimental.symbolic_shapes import expect_true


from torch.fx.experimental.symbolic_shapes import guard_scalar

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

    def test_freeze_runtime_asserts_runtime_assert_policy_is_frozen_without_clearing_existing_assertions(self):
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertTrue(expect_true(value > 3))
        before = {symbol: list(items) for symbol, items in env.deferred_runtime_asserts.items()}
        self.assertFalse(env.runtime_asserts_frozen)
        env.freeze_runtime_asserts()
        self.assertTrue(env.runtime_asserts_frozen)
        self.assertEqual(env.deferred_runtime_asserts, before)

    def test_freezing_empty_environment_is_idempotent(self):
        env = self._env()
        env.freeze_runtime_asserts()
        env.freeze_runtime_asserts()
        self.assertTrue(env.runtime_asserts_frozen)
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_static_assertion_is_still_allowed_after_freezing(self):
        env = self._env()
        env.freeze_runtime_asserts()
        self.assertTrue(expect_true(True))
        self.assertEqual(env.deferred_runtime_asserts, {})

    def test_freezing_runtime_assertions_does_not_freeze_ordinary_guards(self):
        env = self._env()
        value = self._backed(env, 7)
        env.freeze_runtime_asserts()
        self.assertEqual(guard_scalar(value), 7)
        self.assertTrue(env.guards)

    def test_deferred_assertion_is_recorded_after_freezing(self):
        import sympy
        env = self._env()
        value = env.create_unbacked_symint()
        predicate = value > 2
        self.assertIsInstance(predicate, torch.SymBool)
        env.freeze_runtime_asserts()
        before = env.num_deferred_runtime_asserts
        self.assertTrue(expect_true(predicate))
        self.assertTrue(env.runtime_asserts_frozen)
        self.assertEqual(env.num_deferred_runtime_asserts, before + 1)
        recorded = env.deferred_runtime_asserts[value.node.expr]
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0].expr.subs(value.node.expr, 1), sympy.false)
        self.assertEqual(recorded[0].expr.subs(value.node.expr, 3), sympy.true)


if __name__ == "__main__":
    run_tests()
