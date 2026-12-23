# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Stream.wait_event 接口功能正确性
API 名称：torch.Stream.wait_event
API 签名：wait_event(self, event) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | event 为必填位置参数（无 None 默认形态） | 已覆盖（unrecorded_noop、orders_*）|
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | event 须为 torch.Event 兼容对象          | 已覆盖（orders_* 两用例）          |
| 传参与不传参 | 事件侧 record + 流侧 wait_event 对称骨架 | 已覆盖（orders_via_event_record、  |
|              |                                          | orders_via_record_event）          |
| 等价类 | 未记录 no-op；三流链式；返回 None 且 consumer 后续可用 | 已覆盖 |
| 正常传参     | 等待后本流按事件序读到生产流写入值       | 已覆盖（orders_* 两用例）          |
| 异常传参     | 非法 event 类型触发稳定异常              | 未覆盖及原因（见下）               |
| 混合设备类型 | 跨设备类型 wait_event                    | 未覆盖及原因（见下）               |

未覆盖项及原因：
- 未覆盖：非法 event 类型入参。C++ 层 THPStream_wait_event 为 METH_O 且
  对 event 参数按 THPEvent 布局直接解引用（无类型校验），传入非事件对象
  属未定义行为，禁止构造此类用例。
- 未覆盖：跨设备类型事件等待。本环境仅一块加速器；CPU 侧无事件执行路径，
  无法安全构造第二种设备类型的事件。
- 未覆盖：本流等待本流事件（self-wait）。该形态依赖后端对同流
  wait-event 的处理方式，上游未提供稳定断言，不做伪对照。

注意：本接口为泛型 torch.Stream 的等待副作用契约（流侧），与事件侧
     Event.wait 对称。不存在 CPU/NPU 浮点结果对照场景：断言全部落在
     「返回值 / 未记录态 no-op / 跨流数据依赖」三类可证伪的原生契约上。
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
class TestStreamWaitEvent(TestCase):
    """Test cases for torch.Stream.wait_event with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream waits need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Stream.wait_event requires an accelerator stream")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_unrecorded_noop(self):
        """Upstream contract: waiting on a never-recorded event is a no-op."""
        self._require_accelerator()
        ev = torch.Event()
        consumer = torch.Stream()
        # Must neither block nor raise; if the backend raises here the
        # no-op contract is broken and this test fails.
        ret = consumer.wait_event(ev)
        self.assertIsNone(ret)

    def test_orders_via_event_record(self):
        """wait_event orders the consumer stream after the recorded event."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(9.0)
        ev.record(stream=producer)
        ret = consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)
        # The clone is ordered after the recorded event, so the consumer must
        # observe the written value (8 * 9.0).
        self.assertEqual(copied.sum().item(), 72.0)

    def test_orders_via_record_event(self):
        """Symmetric skeleton: stream-side record_event feeds wait_event."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(4.0)
        ev = producer.record_event()
        ret = consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        self.assertIsInstance(ev, torch.Event)
        self.assertIs(ev.query(), True)
        self.assertEqual(copied.sum().item(), 32.0)

    def test_wait_event_chains_across_three_streams(self):
        """An event recorded on A and waited by B, then a second event from
        B waited by C, delivers the write along the whole chain."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        s_a = torch.Stream()
        s_b = torch.Stream()
        s_c = torch.Stream()
        ev_ab = torch.Event()
        ev_bc = torch.Event()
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
        torch.accelerator.synchronize()
        self.assertEqual(copied.sum().item(), 64.0)

    def test_return_none_and_consumer_still_queryable(self):
        """wait_event returns None; the consumer stays usable afterwards."""
        self._require_accelerator()
        producer = torch.Stream()
        consumer = torch.Stream()
        buf = torch.zeros(4, device=self.device_name)
        ev = torch.Event()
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
