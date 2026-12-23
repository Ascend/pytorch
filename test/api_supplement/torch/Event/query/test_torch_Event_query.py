# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Event.query 接口功能正确性
API 名称：torch.Event.query
API 签名：query(self) -> bool

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                 | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（METH_NOARGS）                  | 已覆盖（returns_bool_*）           |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类 | 未记录 vs 已记录；计时事件覆盖工作后 True；重复 query 稳定 | 已覆盖 |
| 正常传参     | 记录并同步后必须返回 True              | 已覆盖（true_after_record_*）      |
| 异常传参     | 无异常路径（无入参不触发参数校验）     | 不适用                             |
| 混合设备类型 | 单事件单设备语义，不涉及多设备输入     | 不适用                             |

未覆盖项及原因：
- 未覆盖：record 入队后、设备完成前的中间态查询结果。该状态依赖设备执行
  进度，查询结果可能为 True 或 False，无法构造稳定断言，不做伪对照。

注意：本接口为泛型 torch.Event 的记录态查询契约，不存在 CPU/NPU 浮点结果
     对照场景：查询结果由设备事件时间线决定，CPU 时间线不存在加速器事件，
     因此断言全部落在「返回类型 / 未记录态契约 / 同步后可见性」三类可证伪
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
class TestEventQuery(TestCase):
    """Test cases for torch.Event.query with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: event queries need a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Event.query requires an accelerator event timeline")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_query_returns_bool_before_record(self):
        """query() returns a bool and reports True for a never-recorded event."""
        self._require_accelerator()
        ev = torch.Event()
        self.assertIsInstance(ev.query(), bool)
        # Upstream contract (InlineEvent::query): an event that has never been
        # marked for recording reports query() == True.
        self.assertIs(ev.query(), True)

        timed = torch.Event(enable_timing=True)
        self.assertIs(timed.query(), True)

    def test_query_true_after_record_and_sync(self):
        """query() must report True once the recorded event has completed."""
        self._require_accelerator()
        ev = torch.Event()
        ret = ev.record()
        self.assertIsNone(ret)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)

    def test_query_true_after_record_on_stream_with_work(self):
        """query() reports True after the recorded stream work has completed."""
        self._require_accelerator()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.Stream()
        ev = torch.Event()
        with stream:
            buf.fill_(3.0)
            ev.record(stream=stream)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        # The recorded event really covered the fill work on the stream.
        self.assertEqual(buf.sum().item(), 24.0)

    def test_query_repeated_stable_after_sync(self):
        """After record + device sync, repeated query() calls all report True."""
        self._require_accelerator()
        ev = torch.Event()
        ev.record()
        torch.accelerator.synchronize()
        self.assertEqual({ev.query() for _ in range(20)}, {True})

    def test_query_true_for_timed_event_with_work(self):
        """An enable_timing event recorded over stream work completes and
        queries True; the covered fill is observable on the host."""
        self._require_accelerator()
        buf = torch.zeros(4, device=self.device_name)
        stream = torch.Stream()
        ev = torch.Event(enable_timing=True)
        with stream:
            buf.fill_(2.0)
            ev.record(stream=stream)
        torch.accelerator.synchronize()
        self.assertIs(ev.query(), True)
        self.assertEqual(buf.sum().item(), 8.0)


if __name__ == "__main__":
    run_tests()
