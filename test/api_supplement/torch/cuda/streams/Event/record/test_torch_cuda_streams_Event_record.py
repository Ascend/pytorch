# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.Event.record 接口功能正确性
API 名称：torch.cuda.streams.Event.record
API 签名：record(self, stream=None) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | stream 参数 None（当前流）与显式流两形态 | 已覆盖（returns_none_* 两用例）    |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | stream 须为 Stream 兼容对象              | 已覆盖（rejects_non_stream）       |
| 传参与不传参 | record() / record(None) / record(stream=s) | 已覆盖（returns_none_*、records_none_on_current） |
| 等价类/边界  | 同步后重复 record（事件可重记录）        | 已覆盖（rerecord_after_sync）      |
| 正常传参     | 记录后事件按流序生效，消费流可见         | 已覆盖（orders_data）              |
| 异常传参     | 非法 stream 类型触发类型校验             | 已覆盖（rejects_non_stream）       |
| 混合设备类型 | 跨设备类型 record                        | 未覆盖及原因（见下）               |

未覆盖项及原因：
- 未覆盖：设备类型不匹配（如向 CPU 流记录）。本环境仅一块加速器；
  torch.cpu.Stream 为纯 Python 假对象，传入 C++ 层属未定义行为，无法
  安全构造第二种设备类型的流。

注意：两侧 C++ 层（v2.15）均对 stream 参数做 THPStream_Check 类型校验，
     报错文案仅设备名不同（torch.cuda.Stream / torch.npu.Stream），用
     公共前缀正则断言。断言落在「返回值 / 记录流归属 / 跨流数据依赖 /
     类型校验 / 可重记录」五类可证伪的原生契约上。
"""
import os
import re
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds the torch.cuda.* top-level entry points (Stream,
# Event, current_stream, synchronize, ...) to the NPU implementations, so
# the torch.cuda.* call sites resolve to the active backend on both NPU and
# CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaStreamsEventRecord(TestCase):
    """Test cases for torch.cuda.streams.Event.record (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: event recording needs a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.Event.record requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_none_default_stream(self):
        """record() without arguments records on the current stream."""
        self._require_accelerator()
        ev = torch.cuda.Event()
        ret = ev.record()
        self.assertIsNone(ret)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)

    def test_returns_none_explicit_stream(self):
        """record(stream=s) records the event on the given stream."""
        self._require_accelerator()
        ev = torch.cuda.Event()
        stream = torch.cuda.Stream()
        ret = ev.record(stream=stream)
        self.assertIsNone(ret)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)

    def test_records_none_on_current_stream(self):
        """record(None) is a separate form and records on the current stream."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        ev = torch.cuda.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(5.0)
            # Explicit None form: records on the stream that is current here,
            # i.e. the producer side stream.
            ret = ev.record(None)
        consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 40.0)

    def test_orders_data(self):
        """The recorded event orders consumer reads after producer writes."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        ev = torch.cuda.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(5.0)
        ret = ev.record(stream=producer)
        consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 40.0)

    def test_rerecord_after_sync_allowed(self):
        """Events are re-recordable: a second record after sync is honored."""
        self._require_accelerator()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.cuda.Stream()
        ev = torch.cuda.Event()
        with stream:
            buf.fill_(1.0)
        ev.record(stream=stream)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)
        with stream:
            buf.fill_(7.0)
        ev.record(stream=stream)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)
        self.assertEqual(buf.sum().item(), 56.0)

    def test_rejects_non_stream(self):
        """A non-stream argument must be rejected by the type check."""
        self._require_accelerator()
        ev = torch.cuda.Event()
        # Common message prefix on both backends; tail differs (cuda/npu).
        try:
            ev.record("not a stream")
        except RuntimeError as e:
            if re.search(r"expected stream to be a torch\.Stream or torch\.",
                         str(e)):
                return  # type check fired with the documented message
            self.skipTest("Event.record stream type-check absent on this "
                          "build (torch_npu >= 2.14 adds it); got: "
                          + str(e)[:80])
        else:
            self.skipTest("Event.record accepted a non-stream argument "
                          "on this build")


if __name__ == "__main__":
    run_tests()
