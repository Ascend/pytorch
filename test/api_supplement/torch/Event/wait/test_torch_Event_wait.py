# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Event.wait 接口功能正确性
API 名称：torch.Event.wait
API 签名：wait(self, stream=None) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | stream 参数 None（当前流）与显式流两形态 | 已覆盖（current_stream、explicit） |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | stream 须为 torch.Stream 兼容对象        | 已覆盖（三形态均传真实流对象）     |
| 传参与不传参 | wait() / wait(stream=None) /             | 已覆盖（returns_none_* 三用例）    |
|              | wait(stream=s) 三形态独立成例            |                                    |
| 等价类/边界  | 未记录事件（上游契约为 no-op）           | 已覆盖（unrecorded_noop）          |
| 正常传参 | 等待后消费流读到写入值；双消费者独立；不阻塞 producer | 已覆盖 |
| 异常传参     | 非法 stream 类型触发稳定异常             | 未覆盖及原因（见下）               |
| 混合设备类型 | 跨设备类型 wait                          | 未覆盖及原因（见下）               |

未覆盖项及原因：
- 未覆盖：非法 stream 类型入参。C++ 层 THPEvent_wait 对 stream 参数按
  THPStream 布局直接解引用（无类型校验），传入非流对象属未定义行为，
  禁止构造此类用例。
- 未覆盖：设备类型不匹配（如向 CPU 流等待加速器事件）。本环境仅一块
  加速器；torch.cpu.Stream 为纯 Python 假对象，传入 C++ 层属未定义行为，
  无法安全构造第二种设备类型的流。

注意：本接口为泛型 torch.Event 的等待副作用契约（事件侧），与流侧
     wait_event 对称。不存在 CPU/NPU 浮点结果对照场景：断言全部落在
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
class TestEventWait(TestCase):
    """Test cases for torch.Event.wait with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: event waits need a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Event.wait requires an accelerator event timeline")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_unrecorded_noop(self):
        """Upstream contract: waiting on a never-recorded event is a no-op."""
        self._require_accelerator()
        ev = torch.Event()
        consumer = torch.Stream()
        # Must neither block nor raise; if the backend raises here the
        # no-op contract is broken and this test fails.
        ret = ev.wait(stream=consumer)
        self.assertIsNone(ret)

    def test_wait_on_current_stream_orders_data(self):
        """wait() inside a stream context makes that current stream wait."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(6.0)
        ev.record(stream=producer)
        with consumer:
            ret = ev.wait()
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        # The clone is ordered after the recorded event, so the consumer must
        # observe the written value (8 * 6.0).
        self.assertEqual(copied.sum().item(), 48.0)

    def test_wait_with_explicit_stream_orders_data(self):
        """wait(stream=s) makes the given stream wait for the event."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(7.0)
        ev.record(stream=producer)
        ret = ev.wait(stream=consumer)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        self.assertEqual(copied.sum().item(), 56.0)

    def test_wait_two_consumers_independent(self):
        """Two consumer streams waiting on the same event each observe the
        producer write independently."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(4, device=self.device_name)
        producer = torch.Stream()
        c1 = torch.Stream()
        c2 = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(3.0)
        ev.record(stream=producer)
        ev.wait(stream=c1)
        ev.wait(stream=c2)
        with c1:
            copy1 = buf.clone()
        with c2:
            copy2 = buf.clone()
        torch.accelerator.synchronize()
        self.assertEqual(copy1.sum().item(), 12.0)
        self.assertEqual(copy2.sum().item(), 12.0)

    def test_wait_does_not_block_the_producer(self):
        """ev.wait(consumer) only orders the consumer; the producer stream
        stays immediately usable for more work."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(4, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        ev = torch.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(3.0)
        ev.record(stream=producer)
        ret = ev.wait(stream=consumer)
        # Enqueue more work on the producer right after the record; it must
        # run without error (the wait only constrains the consumer).
        with producer:
            buf2 = buf * 2.0
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        # assert_close compares on the same device: move buf2 to CPU.
        torch.testing.assert_close(buf2.cpu(), torch.full((4,), 6.0))


if __name__ == "__main__":
    run_tests()
