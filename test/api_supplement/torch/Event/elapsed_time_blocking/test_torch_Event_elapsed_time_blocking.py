# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.Event 组合 enable_timing 与 blocking 时计时能力不受影响
API 名称：torch.Event / torch.Event.elapsed_time
API 签名：Event(device=None, enable_timing=False, blocking=False, interprocess=False)
         elapsed_time(self, end_event: Event) -> float

上游语义：blocking 参数与 enable_timing 参数可任意组合；后端不支持的 flag 位应被
忽略（见上游事件契约注释 Note [Flags defining the behavior of events]），不得因
组合位的存在而改变 enable_timing 位决定的事件时间线能力。具体到本用例：
enable_timing=True 与 blocking=True 组合时，事件仍必须具备计时能力，
elapsed_time 返回有限且 >= 1ms 的真实差值。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 枚举选项     | enable_timing/blocking 组合形态             | 已覆盖（本用例；其余组合见既有用例）  |
| 等价类/边界  | TIMING|BLOCKING 组合下计时可用              | 已覆盖（test_torch_Event_elapsed_time_with_blocking） |
| 正常传参     | 组合事件记录后返回有限且 >= 1ms 的真实差值          | 已覆盖（同上）                        |
| 异常传参     | 未启用计时/未记录等异常契约                 | 既有 elapsed_time 用例覆盖，不重复    |
| 混合设备类型 | 单事件单设备语义，不涉及多设备输入          | 不适用                                |

未覆盖项及原因：
- 未覆盖：blocking=True 对 host 同步等待行为的可观测差异。NPU 后端无自旋等待
  对应旗标，按上游契约该位应被忽略，无法在 NPU 上构造稳定差异。
- 未覆盖：跨设备（不同卡）事件间 elapsed_time，需多卡且属既有用例范围，不重复。

注意：本接口返回设备时间线上的毫秒差值，不存在 CPU/NPU 浮点张量对照场景；
     断言落在「返回类型 / 数值语义 / 异常契约」类可证伪的原生契约上。
"""
import math
import os
import time
import unittest

import torch

TORCH_VERSION = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
SKIP_REASON_VERSION = ("c10::EventFlag has no TIMING bitmask before canon PR #189017 "
                       "(torch >= 2.16)")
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
    # TestCase. This test does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.Event and torch.cuda.* to the NPU
# implementations, so the test body uses the torch.* entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
@unittest.skipIf(TORCH_VERSION < (2, 16), SKIP_REASON_VERSION)
class TestEventElapsedTimeBlocking(TestCase):
    """Test cases for torch.Event with enable_timing and blocking combined (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: the combined-flag contract needs a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.Event flag combination requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_torch_Event_elapsed_time_with_blocking(self):
        """Events created with enable_timing=True and blocking=True keep the
        timeline capability: elapsed_time returns a finite non-negative value."""
        self._require_accelerator()
        start = torch.Event(enable_timing=True, blocking=True)
        end = torch.Event(enable_timing=True, blocking=True)
        start.record()
        # Force a real gap on the device timeline so that
        # elapsed_time must reflect a non-trivial interval.
        time.sleep(0.01)
        x = torch.randn(256, 256, device=self.device_name)
        y = torch.randn(256, 256, device=self.device_name)
        torch.matmul(x, y)
        end.record()
        torch.cuda.synchronize()
        self.assertTrue(end.query())
        elapsed = start.elapsed_time(end)
        self.assertIsInstance(elapsed, float)
        self.assertTrue(math.isfinite(elapsed))
        # Host sleep(0.01) keeps >= 10 ms between the two records on the device
        # timeline, so the 1.0 ms threshold carries a ~10x margin. The assertion
        # targets the bogus 0.0 ms a SYNC-only event returns after losing the
        # timing flag, not precise timing.
        self.assertGreaterEqual(elapsed, 1.0)


if __name__ == "__main__":
    run_tests()
