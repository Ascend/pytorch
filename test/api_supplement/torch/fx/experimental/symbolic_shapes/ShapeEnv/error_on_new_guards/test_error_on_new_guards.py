# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.error_on_new_guards 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.error_on_new_guards
API 签名：ShapeEnv.error_on_new_guards(self) -> Generator[None, None, None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：嵌套上下文与异常退出状态恢复；静态谓词；异常恢复；环境间 guard 策略隔离 |
| 正常传参场景 | 已覆盖：真实 guard 安装被拒绝以及随后可正常安装 |
| 异常传参场景 | 冻结期间新增 guard 触发 _ShapeEnvGuardError；另测用户异常后的恢复 |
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
from torch.fx.experimental.symbolic_shapes import _ShapeEnvGuardError, guard_scalar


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

    def test_error_on_new_guards_actual_guard_attempt_raises_and_context_restores_state(self):
        env = self._env()
        value = self._backed(env, 7)
        with self.assertRaises(_ShapeEnvGuardError):
            with env.error_on_new_guards():
                guard_scalar(value)
        self.assertFalse(env.frozen)
        self.assertFalse(env._error_on_new_guards)
        self.assertEqual(guard_scalar(value), 7)
        self.assertTrue(env.guards)

    def test_error_on_new_guards_nested_context_restores_outer_freeze_flags(self):
        env = self._env()
        with env.error_on_new_guards():
            self.assertTrue(env.frozen)
            with env.error_on_new_guards():
                self.assertTrue(env._error_on_new_guards)
            self.assertTrue(env.frozen)
            self.assertTrue(env._error_on_new_guards)
        self.assertFalse(env.frozen)
        self.assertFalse(env._error_on_new_guards)

    def test_statically_true_predicate_is_allowed_in_a_frozen_guard_scope(self):
        env = self._env()
        value = env.create_unbacked_symint()
        with env.error_on_new_guards():
            self.assertTrue(bool(value + 1 > value))
        self.assertEqual(env.guards, [])

    def test_user_exception_restores_the_previous_guard_policy(self):
        env = self._env()
        with self.assertRaisesRegex(ValueError, "inside guard scope"):
            with env.error_on_new_guards():
                raise ValueError("inside guard scope")
        self.assertFalse(env.frozen)
        self.assertFalse(env._error_on_new_guards)

    def test_one_environment_freeze_does_not_prevent_another_from_guarding(self):
        left, right = self._env(), self._env()
        value = self._backed(right, 7)
        with left.error_on_new_guards():
            self.assertEqual(guard_scalar(value), 7)
        self.assertTrue(right.guards)
        self.assertEqual(left.guards, [])


if __name__ == "__main__":
    run_tests()
