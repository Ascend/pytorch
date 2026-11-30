# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Stream.record_event 接口功能正确性
API 名称：torch.Stream.record_event
API 签名：record_event(self, event=None) -> torch.Event

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | event 参数 None（内部新建）与显式事件    | 已覆盖（creates_new_event、        |
|              |                                          | returns_same_object）              |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | event 须为 torch.Event（精确类型校验）   | 已覆盖（rejects_non_event）        |
| 传参与不传参 | record_event() / record_event(event=e)  | 已覆盖（creates_new_event、        |
|              | 两形态独立成例                           | returns_same_object）              |
| 等价类/边界  | 默认事件的 disable-timing 标记契约       | 已覆盖（default_flag_disables_*）  |
| 正常传参     | 事件确实记录在本流上，消费流按序可见     | 已覆盖（records_on_this_stream）   |
| 异常传参     | 非 Event 对象（位置/关键字两形态）       | 已覆盖（rejects_non_event）        |
| 混合设备类型 | 单流单设备语义，不涉及多设备输入         | 不适用                             |

未覆盖项及原因：
- 未覆盖：后端专属 Event 子类（如 torch.npu.Event）被精确类型校验拒绝
  的行为。NPU 与 CUDA 两侧的后端专属类型不同，无法在同一份双端代码中
  稳定构造该形态；NPU 侧经 transfer_to_npu 的 torch.Event 已回退为基类
  实例，不会触发该校验。

注意：本接口为泛型 torch.Stream 的事件记录副作用契约（流侧），与事件侧
     record 对称。不存在 CPU/NPU 浮点结果对照场景：断言全部落在「返回
     对象 / 记录流归属 / disable-timing 默认标记 / 参数校验」四类可证伪
     的原生契约上。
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
class TestStreamRecordEvent(TestCase):
    """Test cases for torch.Stream.record_event with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream event recording needs an accelerator stream."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Stream.record_event requires an accelerator stream")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_creates_new_event(self):
        """record_event() with no argument creates and returns a new event."""
        self._require_accelerator()
        stream = torch.Stream()
        ev = stream.record_event()
        self.assertIsInstance(ev, torch.Event)
        ev2 = stream.record_event()
        # Each call with no argument must create a distinct event object.
        self.assertIsNot(ev, ev2)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        self.assertIs(ev2.query(), True)

    def test_default_flag_disables_timing(self):
        """Events created by record_event() carry the disable-timing flag."""
        self._require_accelerator()
        stream = torch.Stream()
        ev1 = stream.record_event()
        ev2 = stream.record_event()
        torch.accelerator.synchronize()
        # The default flag is PYTORCH_DEFAULT (disable timing), so elapsed
        # time must be rejected instead of silently returning a number.
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            ev1.elapsed_time(ev2)

    def test_returns_same_object(self):
        """record_event(event=e) records the given event and returns it."""
        self._require_accelerator()
        stream = torch.Stream()
        ev = torch.Event()
        ret = stream.record_event(ev)
        self.assertIs(ret, ev)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)

    def test_records_on_this_stream(self):
        """The returned event is recorded on this stream, not the current one."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(5.0)
        ev = producer.record_event()
        consumer.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        # The event was recorded on the producer stream after the fill, so
        # the consumer must observe the written value (8 * 5.0).
        self.assertEqual(copied.sum().item(), 40.0)

    def test_rejects_non_event(self):
        """A non-event argument must be rejected for positional and kwarg form."""
        self._require_accelerator()
        stream = torch.Stream()
        # C++ layer checks the exact type: "expected event to be a
        # torch.Event object" (RuntimeError via TORCH_CHECK).
        with self.assertRaisesRegex(
            RuntimeError,
            "expected event to be a torch.Event object",
        ):
            stream.record_event("not an event")
        with self.assertRaisesRegex(
            RuntimeError,
            "expected event to be a torch.Event object",
        ):
            stream.record_event(event=123)


if __name__ == "__main__":
    run_tests()
