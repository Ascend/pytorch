# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.suppress_guards 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.suppress_guards
API 签名：ShapeEnv.suppress_guards(self) -> _GeneratorContextManager[None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：嵌套和异常退出的 TLS 恢复；保留已有 guard；线程隔离；不凭空提供提示 |
| 正常传参场景 | 已覆盖：返回 guard 数值但不安装 guard，退出后恢复安装 |
| 异常传参场景 | 无提示值的未绑定整数触发 GuardOnDataDependentSymNode；另测作用域异常后的恢复 |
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
from torch.fx.experimental.symbolic_shapes import guard_scalar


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


    def test_guard_values_are_returned_without_accumulation(self):
        env = self._env()
        value = self._backed(env, 7)
        with env.suppress_guards():
            self.assertEqual(guard_scalar(value), 7)
            with env.suppress_guards():
                self.assertEqual(guard_scalar(value + 1), 8)
        self.assertEqual(env.guards, [])
        self.assertEqual(guard_scalar(value + 2), 9)
        self.assertTrue(env.guards)

    def test_thread_local_policy_restores_after_exception(self):
        env = self._env()
        before = env._suppress_guards_tls()
        with self.assertRaisesRegex(ValueError, "inside suppression"):
            with env.suppress_guards():
                self.assertTrue(env._suppress_guards_tls())
                raise ValueError("inside suppression")
        self.assertEqual(env._suppress_guards_tls(), before)

    def test_existing_guards_are_kept_when_new_guards_are_suppressed(self):
        env = self._env()
        value = self._backed(env, 7)
        self.assertTrue(bool(value > 3))
        before = list(env.guards)
        with env.suppress_guards():
            self.assertEqual(guard_scalar(value), 7)
        self.assertEqual(env.guards, before)

    def test_suppression_does_not_affect_guards_in_another_thread(self):
        from concurrent.futures import ThreadPoolExecutor
        env = self._env()

        def evaluate_in_worker():
            worker_env = ShapeEnv()
            try:
                value = self._backed(worker_env, 7)
                return guard_scalar(value), bool(worker_env.guards)
            finally:
                worker_env.cleanup()
        with env.suppress_guards():
            with ThreadPoolExecutor(max_workers=1) as executor:
                self.assertEqual(executor.submit(evaluate_in_worker).result(), (7, True))
        self.assertEqual(env.guards, [])

    def test_suppression_does_not_invent_a_hint_for_an_unbacked_integer(self):
        env = self._env()
        value = env.create_unbacked_symint()
        with env.suppress_guards():
            with self.assertRaises(GuardOnDataDependentSymNode):
                guard_scalar(value)
        self.assertEqual(env.guards, [])


if __name__ == "__main__":
    run_tests()
