# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.Stream.synchronize 接口功能正确性
API 名称：torch.cuda.streams.Stream.synchronize
API 签名：synchronize(self) -> None

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                   | 不适用                             |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | 无入参（包装转发 super().synchronize()） | 已覆盖（returns_none_idle）        |
| 传参与不传参 | 无参形态，仅默认调用                     | 已覆盖（各用例）                   |
| 等价类 | 空闲 vs 多阶段负载；阶段间同步可见中间值；重复同步幂等 | 已覆盖 |
| 正常传参     | 同步返回后流上全部工作对 host 可见       | 已覆盖（waits_for_enqueued_work、  |
|              |                                          | on_current_stream）                |
| 异常传参     | 无异常路径（无入参不触发参数校验）       | 不适用                             |
| 混合设备类型 | 单流单设备语义，不涉及多设备输入         | 不适用                             |

未覆盖项及原因：
- 未覆盖：设备侧耗时极大负载下的同步耗时语义。同步耗时受设备性能影响，
  只能断言同步后效果可见，不对耗时本身做数值断言。

注意：torch.cuda.* 顶层入口经 transfer_to_npu 在 NPU 上重定向为 torch.npu.* 实现
     （torch.cuda.streams 子模块不重定向），同一份代码双端运行。
     断言落在「返回值 / 同步后数据可见 / 流空闲态」三类可证伪契约上。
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
class TestCudaStreamsStreamSynchronize(TestCase):
    """Test cases for torch.cuda.streams.Stream.synchronize (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream sync needs a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.Stream.synchronize requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_none_idle(self):
        """synchronize() on an idle fresh stream returns None."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ret = stream.synchronize()
        self.assertIsNone(ret)

    def test_waits_for_enqueued_work(self):
        """synchronize() waits for ALL work enqueued on the stream."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.cuda.Stream()
        with stream:
            stream.wait_stream(default_stream)
            buf.fill_(1.0)
            buf.fill_(2.0)
        ret = stream.synchronize()
        self.assertIsNone(ret)
        self.assertIs(stream.query(), True)
        # Both fills (1.0 then 2.0) must have completed: a sync that only
        # waited for the first stage would observe 1.0 here.
        self.assertEqual(buf.sum().item(), 16.0)

    def test_on_current_stream(self):
        """synchronize() works on the stream returned by current_stream()."""
        self._require_accelerator()
        current = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        buf.fill_(3.0)
        ret = current.synchronize()
        self.assertIsNone(ret)
        self.assertIs(current.query(), True)
        self.assertEqual(buf.sum().item(), 24.0)

    def test_sync_between_stages_sees_intermediate_value(self):
        """Synchronizing between stages yields the intermediate value."""
        self._require_accelerator()
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.cuda.Stream()
        with stream:
            stream.wait_stream(default_stream)
            buf.fill_(5.0)
        stream.synchronize()
        self.assertEqual(buf.sum().item(), 40.0)
        with stream:
            buf.fill_(6.0)
        stream.synchronize()
        self.assertEqual(buf.sum().item(), 48.0)

    def test_repeated_synchronize_is_idempotent(self):
        """Repeated synchronize calls on the same stream raise nothing."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        buf = torch.zeros(4, device=self.device_name)
        with stream:
            buf.fill_(1.0)
        stream.synchronize()
        stream.synchronize()
        stream.synchronize()
        self.assertIs(stream.query(), True)
        self.assertEqual(buf.sum().item(), 4.0)


if __name__ == "__main__":
    run_tests()
