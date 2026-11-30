# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Event.record 接口功能正确性
API 名称：torch.Event.record
API 签名：record(self, stream=None) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                             |
|--------------|------------------------------------------|--------------------------------------|
| 空/非空      | stream 参数 None（当前流）与显式流两形态 | 已覆盖（returns_none_current_stream、|
|              |                                          | explicit_stream）                    |
| 枚举选项     | 本接口无枚举入参                         | 不适用                               |
| 参数类型     | stream 须为 torch.Stream 兼容对象        | 已覆盖（三形态均传真实流对象）       |
| 传参与不传参 | record() / record(stream=None) /         | 已覆盖（returns_none_* 三用例）      |
|              | record(stream=s) 三形态独立成例          |                                      |
| 等价类/边界  | 同步后重复 record（事件可重记录）        | 已覆盖（rerecord_after_sync）        |
| 正常传参     | 记录后事件按流序生效，消费流可见         | 已覆盖（orders_* 两用例）            |
| 异常传参     | 非法 stream 类型触发稳定异常             | 未覆盖及原因（见下）                 |
| 混合设备类型 | 跨设备类型 record                        | 未覆盖及原因（见下）                 |

未覆盖项及原因：
- 未覆盖：非法 stream 类型入参。C++ 层 THPEvent_record 对 stream 参数按
  THPStream 布局直接解引用（无类型校验），传入非流对象属未定义行为，
  禁止构造此类用例。
- 未覆盖：设备类型不匹配（如向 CPU 流记录加速器事件）。本环境仅一块
  加速器；torch.cpu.Stream 为纯 Python 假对象，传入 C++ 层属未定义行为，
  无法安全构造第二种设备类型的流。

注意：本接口为泛型 torch.Event 的记录副作用契约，不存在 CPU/NPU 浮点
     结果对照场景：断言全部落在「返回值 / 记录流归属 / 跨流数据依赖 /
     可重记录」四类可证伪的原生契约上。
"""
import os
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

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEventRecord(TestCase):
    """Test cases for torch.Event.record with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: event recording needs a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Event.record requires an accelerator event timeline")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_record_returns_none_and_marks_completed(self):
        """record() without arguments returns None and the event completes."""
        self._require_accelerator()
        ev = torch.Event()
        ret = ev.record()
        self.assertIsNone(ret)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)

    def test_record_with_none_stream_returns_none(self):
        """record(stream=None) explicitly selects the current stream."""
        self._require_accelerator()
        ev = torch.Event()
        ret = ev.record(stream=None)
        self.assertIsNone(ret)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)

    def test_record_on_current_stream_orders_data(self):
        """record() inside a stream context records on that current stream."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            # Capture the default stream BEFORE entering the producer context
            # and order the producer after the buffer initialization.
            producer.wait_stream(default_stream)
            buf.fill_(5.0)
            ret = ev.record()
        consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        # The clone is ordered after the fill via the recorded event, so the
        # consumer must observe the written value (8 * 5.0).
        self.assertEqual(copied.sum().item(), 40.0)

    def test_record_with_explicit_stream_orders_data(self):
        """record(stream=s) records the event on the given stream."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(6.0)
        ret = ev.record(stream=producer)
        consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 48.0)

    def test_rerecord_after_sync_allowed(self):
        """Events are re-recordable: a second record after sync is honored."""
        self._require_accelerator()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.Stream()
        ev = torch.Event()
        with stream:
            buf.fill_(1.0)
        ev.record(stream=stream)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        with stream:
            buf.fill_(7.0)
        ev.record(stream=stream)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        self.assertEqual(buf.sum().item(), 56.0)


if __name__ == "__main__":
    run_tests()
