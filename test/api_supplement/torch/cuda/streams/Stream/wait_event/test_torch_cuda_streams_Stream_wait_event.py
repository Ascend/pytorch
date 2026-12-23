# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.Stream.wait_event 接口功能正确性
API 名称：torch.cuda.streams.Stream.wait_event
API 签名：wait_event(self, event) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | event 为必填位置参数                     | 已覆盖（unrecorded_noop、orders_*）|
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | event 须为 Event 兼容对象                | 已覆盖（orders_* 两用例）          |
| 传参与不传参 | 事件侧 record + 流侧 wait_event 对称骨架 | 已覆盖（orders_via_event_record、  |
|              |                                          | orders_via_record_event）          |
| 等价类 | 未记录 no-op；三流链式 event 依赖；返回 None 且 consumer 后续可用 | 已覆盖 |
| 正常传参     | 等待后本流按事件序读到生产流写入值       | 已覆盖（orders_* 两用例）          |
| 异常传参     | 非法 event 类型触发稳定异常              | 未覆盖及原因（见下）               |
| 混合设备类型 | 跨设备类型事件等待                       | 未覆盖及原因（见下）               |

未覆盖项及原因：
- 未覆盖：非法 event 类型入参。CUDA 侧 Python 包装 wait_event 直接调用
  event.wait(self)，非事件对象为 Python 层属性错误；非法对象传入 C++ 层
  属未定义行为，不构造此类用例。
- 未覆盖：跨设备类型事件等待。本环境仅一块加速器，无法安全构造第二种
  设备类型的事件。

注意：torch.cuda.* 顶层入口经 transfer_to_npu 在 NPU 上重定向为 torch.npu.* 实现
     （torch.cuda.streams 子模块不重定向），同一份代码双端运行。
     断言落在「返回值 / 未记录态 no-op / 跨流数据依赖」三类可证伪契约上。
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

# transfer_to_npu rebinds the torch.cuda.* top-level entry points (Stream,
# Event, current_stream, synchronize, ...) to the NPU implementations, so
# the torch.cuda.* call sites resolve to the active backend on both NPU and
# CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaStreamsStreamWaitEvent(TestCase):
    """Test cases for torch.cuda.streams.Stream.wait_event (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream waits need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.Stream.wait_event requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_unrecorded_noop(self):
        """Waiting on a never-recorded event is a no-op on both backends."""
        self._require_accelerator()
        ev = torch.cuda.Event()
        consumer = torch.cuda.Stream()
        # Must neither block nor raise; if the backend raises here the
        # no-op contract is broken and this test fails.
        ret = consumer.wait_event(ev)
        self.assertIsNone(ret)

    def test_orders_via_event_record(self):
        """wait_event orders the consumer stream after the recorded event."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        ev = torch.cuda.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(9.0)
        ev.record(stream=producer)
        ret = consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 72.0)

    def test_orders_via_record_event(self):
        """Symmetric skeleton: stream-side record_event feeds wait_event."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(4.0)
        ev = producer.record_event()
        ret = consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(ret)
        self.assertIsInstance(ev, torch.cuda.Event)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 32.0)

    def test_wait_event_chains_across_three_streams(self):
        """An event recorded on A and waited by B, then a second event from
        B waited by C, delivers the write along the whole chain."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        s_a = torch.cuda.Stream()
        s_b = torch.cuda.Stream()
        s_c = torch.cuda.Stream()
        ev_ab = torch.cuda.Event()
        ev_bc = torch.cuda.Event()
        with s_a:
            s_a.wait_stream(default_stream)
            buf.fill_(4.0)
        ev_ab.record(stream=s_a)
        s_b.wait_event(ev_ab)
        with s_b:
            buf.mul_(2.0)
            ev_bc.record(stream=s_b)
        s_c.wait_event(ev_bc)
        with s_c:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertEqual(copied.sum().item(), 64.0)

    def test_return_none_and_consumer_still_queryable(self):
        """wait_event returns None; the consumer stays usable afterwards."""
        self._require_accelerator()
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        buf = torch.zeros(4, device=self.device_name)
        ev = torch.cuda.Event()
        with producer:
            buf.fill_(2.0)
        ev.record(stream=producer)
        ret = consumer.wait_event(ev)
        self.assertIsNone(ret)
        with consumer:
            copied = buf.clone()
        consumer.synchronize()
        self.assertIs(consumer.query(), True)
        self.assertEqual(copied.sum().item(), 8.0)


if __name__ == "__main__":
    run_tests()
