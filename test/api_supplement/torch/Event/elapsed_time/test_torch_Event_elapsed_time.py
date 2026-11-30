# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Event.elapsed_time 接口功能正确性
API 名称：torch.Event.elapsed_time
API 签名：elapsed_time(self, end_event: Event) -> float

覆盖维度表：
| 覆盖维度     | 说明                                       | 覆盖情况                             |
|--------------|--------------------------------------------|--------------------------------------|
| 空/非空      | 无空值语义；end_event 必填，缺参即报错      | 已覆盖（rejects_missing_end_event）   |
| 枚举选项     | 本接口无枚举入参                           | 不适用                               |
| 参数类型     | end_event 须为 Event 实例；非事件对象须拒  | 已覆盖（rejects_non_event_argument） |
| 传参与不传参 | enable_timing 显式传入与省略默认两种形态   | 已覆盖（requires_enable_timing 等）   |
| 等价类/边界  | enable_timing 与 recorded 的各种组合       | 已覆盖（enable_timing 4 例 + recorded 3 例） |
| 正常传参     | 两事件启用计时且均已记录，返回毫秒差值      | 已覆盖（positive_duration）          |
| 异常传参     | 未启用计时、未记录、类型错误、缺少参数     | 已覆盖（其余用例）                   |
| 混合设备类型 | 单事件单设备语义，不涉及多设备输入         | 不适用                               |

未覆盖项及原因：
- 未覆盖：enable_timing=True 但事件在 record 之前调用 elapsed_time 的竞态窗口
  （记录与计时的先后由设备时间线决定，无法在测试中稳定构造）。
- 未覆盖：同一事件自比（event.elapsed_time(event)）的返回值语义。该形态依赖底层
  CUPTI 事件时间戳的同事件处理方式，上游未提供既有断言，本机无 NPU 环境无法确认
  原生返回值，故不凭空断言。
- 未覆盖：跨设备（不同 NPU 卡）事件之间的 elapsed_time。该形态要求多卡环境，
  按环境不具备处理，不做伪对照。

注意：对可在 CPU/NPU 两侧执行的非图模式浮点 Tensor 输出，以 CPU 结果为 Golden；
     将待比较的输出移至 CPU 后使用 torch.testing.assert_close 进行浮点对照；
     其他结果按 API 语义使用结构、类型、副作用或异常断言。
     本接口返回的是设备时间线上的毫秒差值，不存在 CPU/NPU 浮点结果对照场景：
     同一段工作负载在 NPU 与 CUDA 上耗时本就不同，CPU 时间线也不存在加速器事件，
     因此断言全部落在「返回类型 / 数值语义 / 异常契约 / 跨流数据依赖」四类可证伪
     的原生契约上。
"""
import os
import time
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
    # TestCase. IMPORTANT: the stdlib TestCase has no assertRtolEqual; this
    # test does not compare floating point tensors at all, so the fallback is
    # safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses the torch.cuda.* entry points
# unmodified on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEventElapsedTime(TestCase):
    """Test cases for torch.Event.elapsed_time with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: elapsed_time needs a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Event.elapsed_time requires an accelerator event timeline")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def _measure(self, gap_seconds):
        """Return the elapsed milliseconds between two events separated by a host sleep."""
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        time.sleep(gap_seconds)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    def test_elapsed_time_positive_duration(self):
        """Elapsed time of a real workload is a positive float number of milliseconds."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        x = torch.randn(512, 512, device=self.device_name)
        y = torch.randn(512, 512, device=self.device_name)
        torch.matmul(x, y)
        end.record()
        torch.cuda.synchronize()

        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertGreater(elapsed, 0.0)

    def test_elapsed_time_reflects_host_gap(self):
        """The measured interval covers the host side gap between the two records."""
        self._require_accelerator()
        elapsed = self._measure(0.2)
        self.assertGreater(elapsed, 100.0)
        self.assertLess(elapsed, 10000.0)

    def test_elapsed_time_gap_scales_with_interval(self):
        """A longer interval between the two events reports a larger elapsed time."""
        self._require_accelerator()
        elapsed_short = self._measure(0.05)
        elapsed_long = self._measure(0.25)
        self.assertGreater(elapsed_long, elapsed_short)

    def test_elapsed_time_requires_enable_timing(self):
        """Both events must be created with enable_timing=True."""
        self._require_accelerator()
        start = torch.Event(enable_timing=False)
        end = torch.Event(enable_timing=False)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_requires_enable_timing_on_start(self):
        """A start event without timing enabled is rejected even if the end event has it."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=False)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_requires_enable_timing_on_end(self):
        """An end event without timing enabled is rejected even if the start event has it."""
        self._require_accelerator()
        start = torch.Event(enable_timing=False)
        end = torch.Event(enable_timing=True)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_default_enable_timing_is_false(self):
        """enable_timing defaults to False, so the default constructed events are rejected."""
        self._require_accelerator()
        start = torch.Event()
        end = torch.Event()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_requires_recorded_events(self):
        """Both events must be recorded before the elapsed time can be computed."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be recorded before calculating elapsed time",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_requires_end_event_recorded(self):
        """An end event that was never recorded is rejected."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        torch.cuda.synchronize()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be recorded before calculating elapsed time",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_requires_start_event_recorded(self):
        """A start event that was never recorded is rejected."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        end.record()
        torch.cuda.synchronize()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be recorded before calculating elapsed time",
        ):
            start.elapsed_time(end)

    def test_elapsed_time_record_on_current_stream(self):
        """record() without a stream argument records on the current stream."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        record_result = start.record()
        torch.cuda.synchronize()
        end.record()
        torch.cuda.synchronize()
        self.assertIsNone(record_result)
        self.assertTrue(start.query())
        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_elapsed_time_record_with_explicit_none_stream(self):
        """record(None) explicitly selects the current stream."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        record_result = start.record(None)
        torch.cuda.synchronize()
        end.record()
        torch.cuda.synchronize()
        self.assertIsNone(record_result)
        self.assertTrue(start.query())
        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_elapsed_time_record_with_explicit_stream(self):
        """record(stream=...) records on the given stream."""
        self._require_accelerator()
        producer = torch.cuda.Stream()
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        with torch.cuda.stream(producer):
            record_result = start.record(stream=producer)
        torch.cuda.synchronize()
        with torch.cuda.stream(producer):
            end.record(stream=producer)
        torch.cuda.synchronize()
        self.assertIsNone(record_result)
        self.assertTrue(start.query())
        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_elapsed_time_cross_stream_dependency(self):
        """The recorded event really orders the producer stream before the consumer stream."""
        self._require_accelerator()
        producer = torch.cuda.Stream()
        consumer = torch.cuda.Stream()
        buf = torch.zeros(8, device=self.device_name)
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        # Capture the default stream BEFORE entering the producer context:
        # inside the context torch.cuda.current_stream() is the producer
        # itself, and wait_stream(self) would be a no-op that drops the
        # dependency on the default stream that initialized buf.
        default_stream = torch.cuda.current_stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(producer):
            producer.wait_stream(default_stream)
            record_result = start.record(producer)
            buf.add_(1.0)
            end.record(producer)
        with torch.cuda.stream(consumer):
            consumer.wait_event(end)
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(record_result)
        self.assertTrue(end.query())
        self.assertEqual(copied.sum().item(), 8.0)
        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_elapsed_time_rejects_non_event_argument(self):
        """A non-event argument must be rejected instead of being silently accepted."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        with self.assertRaises((TypeError, RuntimeError)):
            start.elapsed_time("not an event")

    def test_elapsed_time_rejects_missing_end_event(self):
        """end_event is a required positional argument."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True)
        with self.assertRaises(TypeError):
            start.elapsed_time()


if __name__ == "__main__":
    run_tests()
