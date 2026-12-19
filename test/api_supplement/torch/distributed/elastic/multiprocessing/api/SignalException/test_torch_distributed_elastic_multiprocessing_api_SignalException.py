# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.multiprocessing.api.SignalException 异常构造与属性
API 名称：torch.distributed.elastic.multiprocessing.api.SignalException
API 签名：SignalException(msg, sigval)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 正常构造与抛出 | 检查继承关系、异常文本及 SIGTERM/SIGINT 信号值属性 | 已覆盖（raise_and_inspect_attributes） |
| 异常传参 | 缺少必填参数时抛出 TypeError | 已覆盖（missing_arguments） |
| 混合设备类型 | 纯主机侧进程信号异常类，无张量与设备计算 | 未覆盖（不适用） |

未覆盖项及原因：
- 混合设备类型：SignalException 为纯 Python 异常类，不涉及设备计算。
"""
import os
import signal
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestSignalException(TestCase):
    """Single-process tests for torch.distributed.elastic.multiprocessing.api.SignalException."""

    def test_raise_and_inspect_attributes(self):
        from torch.distributed.elastic.multiprocessing.api import SignalException

        self.assertTrue(issubclass(SignalException, Exception))
        for sig in (signal.SIGTERM, signal.SIGINT):
            msg = f"received {sig.name}"
            with self.assertRaises(SignalException) as cm:
                raise SignalException(msg, sig)
            self.assertEqual(str(cm.exception), msg)
            self.assertEqual(cm.exception.sigval, sig)

    def test_missing_arguments(self):
        from torch.distributed.elastic.multiprocessing.api import SignalException

        with self.assertRaises(TypeError):
            SignalException("only message")


if __name__ == "__main__":
    run_tests()
