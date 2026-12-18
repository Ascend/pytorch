# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed._watchdog.init 初始化、定时回调触发与退出清理
API 名称：torch.distributed._watchdog.init
API 签名：init(*, poll_interval=None, health_interval=None, stuck_action=None) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 显式参数与回调 | 配置 poll_interval/health_interval/stuck_action 并验证定时回调真实触发 | 已覆盖（init_and_cpu_timeout_callback） |
| 默认参数 | 默认初始化后再次调用 init，验证实例替换并正常 shutdown | 已覆盖（init_default_args） |
| 异常传参 | 非法位置参数抛出 TypeError | 已覆盖（init_positional_arg_rejected） |
| 混合设备类型 | 仅验证主机侧看门狗初始化与 CPU 定时回调，未覆盖设备流卡死诊断 | 未覆盖（不适用） |

未覆盖项及原因：
- 设备流卡死诊断：本用例聚焦 init 生命周期与 CPU 定时回调触发，不制造设备通信 hang。
"""
import os
import threading
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestWatchdogInit(TestCase):
    """Single-process tests for torch.distributed._watchdog.init."""

    def test_init_and_cpu_timeout_callback(self):
        import torch.distributed._watchdog as wd

        wd.shutdown()
        fired = threading.Event()
        try:
            wd.init(poll_interval=0.05, health_interval=1.0, stuck_action="log")
            # cpu_timeout lazily initializes the watchdog, so check init first.
            instance = wd._watchdog
            self.assertIsNotNone(instance)
            self.assertEqual(instance._poll_interval, 0.05)
            self.assertEqual(instance._health_interval, 1.0)
            self.assertEqual(instance._stuck_action, "log")
            handle = wd.cpu_timeout(0.15, fired.set)
            self.assertIsNotNone(handle)
            self.assertTrue(fired.wait(4.0), "Expected watchdog cpu_timeout callback to fire")
        finally:
            wd.shutdown()

    def test_init_default_args(self):
        import torch.distributed._watchdog as wd

        wd.shutdown()
        try:
            self.assertIsNone(wd.init())
            first = wd._watchdog
            self.assertIsNotNone(first)
            self.assertIsNone(wd.init())
            self.assertIsNotNone(wd._watchdog)
            self.assertIsNot(wd._watchdog, first)
        finally:
            wd.shutdown()

    def test_init_positional_arg_rejected(self):
        import torch.distributed._watchdog as wd

        with self.assertRaises(TypeError):
            wd.init(0.1)


if __name__ == "__main__":
    run_tests()
