# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Stream.wait_stream 接口功能正确性
API 名称：torch.Stream.wait_stream
API 签名：wait_stream(self, other) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | other 为必填位置参数（无 None 默认形态） | 已覆盖（orders_streams、repeated） |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | other 须为 torch.Stream 兼容对象         | 已覆盖（orders_* 两用例）          |
| 传参与不传参 | 无可选参数形态，仅单参调用               | 已覆盖（orders_streams）           |
| 等价类 | 多次独立依赖；三流链式；返回 None；默认流等待后读可见 | 已覆盖 |
| 正常传参     | 等待后本流按 other 流序读到其写入值      | 已覆盖（orders_streams）           |
| 异常传参     | 非法 other 类型触发稳定异常              | 未覆盖及原因（见下）               |
| 混合设备类型 | 跨设备类型 wait_stream                   | 未覆盖及原因（见下）               |

未覆盖项及原因：
- 未覆盖：非法 other 类型入参。C++ 层 THPStream_wait_stream 为 METH_O 且
  对 other 参数按 THPStream 布局直接解引用（无类型校验），传入非流对象
  属未定义行为，禁止构造此类用例。
- 未覆盖：跨设备类型流等待。本环境仅一块加速器；torch.cpu.Stream 为纯
  Python 假对象，传入 C++ 层属未定义行为，无法构造第二种设备类型的流。
- 未覆盖：本流等待本流（self-wait）。该形态依赖后端对同流 wait 的处理
  方式，上游未提供稳定断言，不做伪对照。

注意：本接口为泛型 torch.Stream 的等待副作用契约（流对流），内部为
     other 流新建事件并使本流等待，与 wait_event 共享同一依赖语义。
     不存在 CPU/NPU 浮点结果对照场景：断言全部落在「返回值 / 跨流数据
     依赖 / 重复调用依赖独立性」三类可证伪的原生契约上。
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
class TestStreamWaitStream(TestCase):
    """Test cases for torch.Stream.wait_stream with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream waits need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Stream.wait_stream requires an accelerator stream")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_orders_streams(self):
        """wait_stream orders this stream after the producer stream work."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer = torch.Stream()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(7.0)
        ret = consumer.wait_stream(producer)
        with consumer:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret)
        # The clone is ordered after the fill via the wait_stream dependency,
        # so the consumer must observe the written value (8 * 7.0).
        self.assertEqual(copied.sum().item(), 56.0)

    def test_repeated_calls_each_order(self):
        """Each wait_stream call establishes an independent dependency."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        consumer_a = torch.Stream()
        consumer_b = torch.Stream()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(7.0)
        ret_a = consumer_a.wait_stream(producer)
        ret_b = consumer_b.wait_stream(producer)
        with consumer_a:
            copied_a = buf.clone()
        with consumer_b:
            copied_b = buf.clone()
        torch.accelerator.synchronize()
        self.assertIsNone(ret_a)
        self.assertIsNone(ret_b)
        # Every call creates a fresh event on the producer stream, so both
        # consumers independently observe the written value (8 * 7.0).
        self.assertEqual(copied_a.sum().item(), 56.0)
        self.assertEqual(copied_b.sum().item(), 56.0)

    def test_chained_wait_stream_orders_across_three_streams(self):
        """An A -> B -> C wait_stream chain delivers the write to the last
        consumer in order."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        s_a = torch.Stream()
        s_b = torch.Stream()
        s_c = torch.Stream()
        with s_a:
            s_a.wait_stream(default_stream)
            buf.fill_(3.0)
        s_b.wait_stream(s_a)
        s_c.wait_stream(s_b)
        with s_c:
            copied = buf.clone()
        torch.accelerator.synchronize()
        self.assertEqual(copied.sum().item(), 24.0)

    def test_return_none_and_consumer_still_usable(self):
        """wait_stream returns None; the consumer stays fully usable after."""
        self._require_accelerator()
        producer = torch.Stream()
        consumer = torch.Stream()
        buf = torch.zeros(4, device=self.device_name)
        with producer:
            buf.fill_(2.0)
        ret = consumer.wait_stream(producer)
        self.assertIsNone(ret)
        with consumer:
            copied = buf.clone()
        consumer.synchronize()
        self.assertIs(consumer.query(), True)
        self.assertEqual(copied.sum().item(), 8.0)

    def test_default_stream_wait_then_read(self):
        """The default accelerator stream can wait too: after the wait, its
        own timeline reads observe the producer's write."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.Stream()
        with producer:
            buf.fill_(9.0)
        default_stream.wait_stream(producer)
        torch.accelerator.synchronize()
        self.assertEqual(buf.sum().item(), 72.0)


if __name__ == "__main__":
    run_tests()
