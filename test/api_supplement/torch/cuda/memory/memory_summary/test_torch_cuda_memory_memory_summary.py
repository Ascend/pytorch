# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.memory_summary 接口功能正确性
API 名称：torch.cuda.memory.memory_summary
API 签名：memory_summary(device: Device | None = None, abbreviated: bool = False) -> str

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 返回非空的人类可读报表                      | 已覆盖（summary_contains_table）      |
| 枚举选项     | abbreviated 布尔开关两种取值                | 已覆盖（summary_contains_table、      |
|              |                                             | abbreviated_omits_pool_breakdown）    |
| 参数类型     | 返回 str                                    | 已覆盖（summary_contains_table）      |
| 传参与不传参 | device 缺省（落到当前设备）与显式传参两形态 | 已覆盖（default_device_matches_       |
|              |                                             | explicit、其余用例显式传 device）     |
| 等价类 | abbreviated 更短；torch.device 形态等价；同状态两次输出一致 | 已覆盖 |
| 正常传参     | 报表含源码定义的全部度量行与表头列名        | 已覆盖（summary_contains_table）      |
| 异常传参     | 无异常路径（参数仅影响展示粒度）            | 不适用                                |
| 混合设备类型 | 报表按 device 参数输出对应设备；保留行标签  | 已覆盖（default_device_matches_       |
|              | 由主线按设备自适应（GPU/NPU reserved）      | explicit 断言缺省与显式一致）         |

未覆盖项及原因：
- 未覆盖：报表数值与 memory_stats 数值的逐项换算对照（数值经过 KiB/MiB 单位
  缩放与对齐格式化，解析脆弱；键结构一致性已由 memory_stats 专项覆盖）。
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
class TestCudaMemorySummary(TestCase):
    """Test cases for torch.cuda.memory.memory_summary."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_summary(self):
        if not hasattr(torch.cuda, 'memory_summary'):
            self.skipTest("torch.cuda.memory_summary is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; memory summary needs an "
                          "initialized device")

    def test_summary_contains_table(self):
        """The full summary carries the documented metric rows and table headers."""
        self._require_summary()
        summary = torch.cuda.memory_summary(device=self.device_name)
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary), 0)
        self.assertIn("=" * 75, summary)
        for token in ("Allocated memory", "Active memory",
                      "Cur Usage", "Peak Usage", "Tot Alloc", "Tot Freed"):
            self.assertIn(token, summary)
        # The reserved-memory row label is device-adaptive ("GPU reserved memory"
        # on CUDA, "NPU reserved memory" on NPU); the row itself must exist.
        self.assertTrue(
            "GPU reserved memory" in summary or "NPU reserved memory" in summary,
            f"missing reserved-memory row in summary: {summary[:200]!r}")

    def test_abbreviated_omits_pool_breakdown(self):
        """abbreviated=True drops per-pool rows and yields a shorter report."""
        self._require_summary()
        full = torch.cuda.memory_summary(device=self.device_name)
        abbreviated = torch.cuda.memory_summary(device=self.device_name, abbreviated=True)
        self.assertIn("from large pool", full)
        self.assertNotIn("from large pool", abbreviated)
        self.assertLess(len(abbreviated), len(full))

    def test_default_device_matches_explicit(self):
        """The no-argument summary equals the explicit current-device summary."""
        self._require_summary()
        default_summary = torch.cuda.memory_summary()
        explicit_summary = torch.cuda.memory_summary(device=torch.cuda.current_device())
        self.assertEqual(default_summary, explicit_summary)

    def test_summary_accepts_device_object(self):
        """A torch.device argument is accepted like the index form."""
        self._require_summary()
        s_idx = torch.cuda.memory_summary(device=torch.cuda.current_device())
        s_obj = torch.cuda.memory_summary(device=torch.device(self.device_name))
        self.assertEqual(s_idx, s_obj)

    def test_summary_is_deterministic_for_same_state(self):
        """Two consecutive summaries with no interleaved allocation agree."""
        self._require_summary()
        s1 = torch.cuda.memory_summary(device=self.device_name)
        s2 = torch.cuda.memory_summary(device=self.device_name)
        self.assertEqual(s1, s2)

    def test_reset_peak_reflects_in_summary(self):
        """Resetting peak memory stats drops the Allocated memory row's Peak
        back to Cur Usage in the summary (a stale-summary implementation
        would fail this check). The perturbation uses the sibling
        reset_peak_memory_stats API, which is available on both backends
        (the original reset_memory_stats is missing on both)."""
        self._require_summary()
        if not hasattr(torch.cuda, 'reset_peak_memory_stats'):
            self.skipTest("torch.cuda.reset_peak_memory_stats is not provided by "
                          "this backend")
        x = torch.zeros(65536, dtype=torch.uint8, device=self.device_name)
        torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
        summary = torch.cuda.memory_summary(device=self.device_name)
        row = next(ln for ln in summary.splitlines()
                   if ln.strip().startswith("| Allocated memory"))
        cells = [c.strip() for c in row.split("|") if c.strip()]
        self.assertGreaterEqual(len(cells), 3)
        self.assertEqual(cells[1], cells[2])  # Peak Usage == Cur Usage


if __name__ == "__main__":
    run_tests()
