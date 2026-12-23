# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Stream.query 接口功能正确性
API 名称：torch.Stream.query
API 签名：query(self) -> bool

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                   | 不适用                             |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | 无入参（METH_NOARGS）                    | 已覆盖（returns_bool_idle）        |
| 传参与不传参 | 无参形态，仅默认调用                     | 已覆盖（各用例）                   |
| 等价类 | 空闲 vs 负载后同步；back-to-back 后仍 True；重复 query 稳定 | 已覆盖 |
| 正常传参     | 同步后流上全部工作完成，必须返回 True    | 已覆盖（true_after_synchronize、   |
|              |                                          | on_current_stream）                |
| 异常传参     | 无异常路径（无入参不触发参数校验）       | 不适用                             |
| 混合设备类型 | 单流单设备语义，不涉及多设备输入         | 不适用                             |

未覆盖项及原因：
- 未覆盖：流上有在途负载时的中间态查询结果。该状态依赖设备执行进度，
  查询结果可能为 True 或 False，无法构造稳定断言，不做伪对照。

注意：本接口为泛型 torch.Stream 的空闲态查询契约，不存在 CPU/NPU 浮点
     结果对照场景：断言全部落在「返回类型 / 空闲态契约 / 同步后可见性」
     三类可证伪的原生契约上。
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
class TestStreamQuery(TestCase):
    """Test cases for torch.Stream.query with device awareness (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: stream queries need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Stream.query requires an accelerator stream")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_bool_idle(self):
        """query() returns a bool and reports True for an idle fresh stream."""
        self._require_accelerator()
        stream = torch.Stream()
        self.assertIsInstance(stream.query(), bool)
        self.assertIs(stream.query(), True)

    def test_true_after_synchronize(self):
        """query() must report True once stream.synchronize() has returned."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        stream = torch.Stream()
        with stream:
            stream.wait_stream(default_stream)
            buf.fill_(4.0)
        stream.synchronize()
        self.assertIs(stream.query(), True)
        self.assertEqual(buf.sum().item(), 32.0)

    def test_on_current_stream(self):
        """query() works on the current stream obtained from the accelerator."""
        self._require_accelerator()
        current = torch.accelerator.current_stream()
        self.assertIsInstance(current.query(), bool)
        torch.accelerator.synchronize()
        self.assertIs(current.query(), True)

    def test_query_after_back_to_back_work(self):
        """query() stays consistent with the stream's own enqueued work:
        after synchronize it must be True even after back-to-back fills."""
        self._require_accelerator()
        default_stream = torch.accelerator.current_stream()
        buf = torch.zeros(16, device=self.device_name)
        stream = torch.Stream()
        with stream:
            stream.wait_stream(default_stream)
            for v in range(1, 5):
                buf.fill_(float(v))
        stream.synchronize()
        # All four fills completed: the final value is the last fill (16*4.0).
        self.assertIs(stream.query(), True)
        self.assertEqual(buf.sum().item(), 64.0)

    def test_repeated_query_stable_after_sync(self):
        """After synchronize, repeated query() calls all report True."""
        self._require_accelerator()
        buf = torch.zeros(4, device=self.device_name)
        stream = torch.Stream()
        with stream:
            buf.fill_(2.0)
        stream.synchronize()
        self.assertEqual({stream.query() for _ in range(20)}, {True})


if __name__ == "__main__":
    run_tests()
