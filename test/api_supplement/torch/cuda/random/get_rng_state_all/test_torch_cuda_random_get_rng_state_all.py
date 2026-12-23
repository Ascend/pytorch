# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.random.get_rng_state_all 接口功能正确性
API 名称：torch.cuda.random.get_rng_state_all
API 签名：get_rng_state_all() -> list[Tensor]（全部设备 RNG 状态 ByteTensor 列表）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 每个设备状态张量非空（numel > 0）           | 已覆盖（returns_state_per_device）    |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 返回 list[Tensor]，元素为 1 维 uint8 状态   | 已覆盖（returns_state_per_device）    |
| 传参与不传参 | 无参形态（遍历全部设备）                    | 已覆盖（各用例）                      |
| 等价类 | 长度==device_count；种子改变状态；无消费两次读取一致 | 已覆盖 |
| 正常传参 | 取态-消费-还态复现序列；整组还原重放首个 draw | 已覆盖 |
| 异常传参     | 无异常路径（无入参不触发参数校验）          | 不适用                                |
| 混合设备类型 | 状态按设备索引逐一保存与还原                | 已覆盖（roundtrip_restores_sequence   |
|              |                                             | 按 device index set_rng_state）       |

未覆盖项及原因：
- 未覆盖：多卡环境下各卡状态彼此独立的对照（需要多卡环境，单卡仅能覆盖
  单元素列表路径）。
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
class TestCudaRandomGetRngStateAll(TestCase):
    """Test cases for torch.cuda.random.get_rng_state_all."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_rng(self):
        if not hasattr(torch.cuda, 'get_rng_state_all') or not hasattr(
                torch.cuda, 'set_rng_state'):
            self.skipTest("device RNG state APIs are not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; device RNG state needs an "
                          "initialized device")

    def test_returns_state_per_device(self):
        """One non-empty 1-D uint8 state tensor per device, in device order."""
        self._require_rng()
        states = torch.cuda.get_rng_state_all()
        expected = torch.cuda.device_count()
        self.assertIsInstance(states, list)
        self.assertEqual(len(states), expected)
        for state in states:
            self.assertIsInstance(state, torch.Tensor)
            self.assertEqual(state.dtype, torch.uint8)
            self.assertEqual(state.dim(), 1)
            self.assertGreater(state.numel(), 0)

    def test_roundtrip_restores_sequence(self):
        """Backup -> consume RNG -> restore reproduces the exact random sequence."""
        self._require_rng()
        torch.cuda.manual_seed(2026)
        backup = torch.cuda.get_rng_state_all()
        first = torch.rand(1000, device=self.device_name)
        # Capture the state AFTER the first draw: the restore+redraw must land
        # the generator exactly here (not at the backup point).
        state_after_first = torch.cuda.get_rng_state_all()
        second = torch.rand(1000, device=self.device_name)
        for index, state in enumerate(backup):
            torch.cuda.set_rng_state(state, index)
        restored = torch.rand(1000, device=self.device_name)
        torch.testing.assert_close(restored, first)
        self.assertFalse(torch.equal(first, second))
        # The generator must now sit exactly where it was after the original
        # first draw — comparing against the backup point would be wrong (a
        # draw has been consumed since the restore).
        states_after = torch.cuda.get_rng_state_all()
        for index in range(len(state_after_first)):
            self.assertTrue(torch.equal(states_after[index], state_after_first[index]))

    def test_manual_seed_changes_state(self):
        """A fresh manual_seed changes the returned state bytes."""
        self._require_rng()
        torch.cuda.manual_seed(111)
        s1 = torch.cuda.get_rng_state_all()
        torch.cuda.manual_seed(222)
        s2 = torch.cuda.get_rng_state_all()
        self.assertFalse(torch.equal(s1[0], s2[0]))

    def test_two_reads_without_draw_agree(self):
        """Two consecutive reads without an intervening draw agree exactly."""
        self._require_rng()
        s1 = torch.cuda.get_rng_state_all()
        s2 = torch.cuda.get_rng_state_all()
        for a, b in zip(s1, s2):
            self.assertTrue(torch.equal(a, b))

    def test_restore_all_states_replays_first_draw(self):
        """Restoring the full state list replays the exact first draw."""
        self._require_rng()
        torch.cuda.manual_seed(7)
        backup = torch.cuda.get_rng_state_all()
        first = torch.rand(10, device=self.device_name)
        for index, state in enumerate(backup):
            torch.cuda.set_rng_state(state, index)
        again = torch.rand(10, device=self.device_name)
        torch.testing.assert_close(again, first)


if __name__ == "__main__":
    run_tests()
