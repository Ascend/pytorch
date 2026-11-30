# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.random.get_rng_state_all 接口功能正确性
API 名称：torch.accelerator.random.get_rng_state_all
API 签名：get_rng_state_all() -> list[torch.Tensor]
        （torch/accelerator/random.py L46-L56；返回所有设备默认 Generator
        的 RNG 状态列表，元素 dtype 为 torch.uint8）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 列表长度等于 device_count 且元素非空   | 已覆盖（returns_list_matching_device_count）|
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（无参方法）                     | 不适用                             |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类/边界  | 列表元素与按 index 逐设备查询一致      | 已覆盖（elements_match_per_device_state）|
| 正常传参     | 返回 uint8 状态张量列表                | 已覆盖（returns_list_matching_device_count）|
| 异常传参     | 无异常路径（无入参不触发参数校验）     | 不适用                             |
| 混合设备类型 | 覆盖所有加速器设备的状态聚合           | 已覆盖（elements_match_per_device_state）|

未覆盖项及原因：
- 无（本接口的可稳定断言契约已全部落在上述用例）。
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
class TestRandomGetRngStateAll(TestCase):
    """Test cases for torch.accelerator.random.get_rng_state_all."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not hasattr(torch.accelerator, "random"):
            self.skipTest("torch.accelerator.random requires torch >= 2.14 "
                          "(namespace absent on this build)")

    def _require_accelerator(self):
        """Guard: RNG state queries need a real accelerator default generator."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.random.get_rng_state_all requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_list_matching_device_count(self):
        """get_rng_state_all() returns device_count uint8 state tensors."""
        self._require_accelerator()
        states = torch.accelerator.random.get_rng_state_all()
        self.assertIsInstance(states, list)
        self.assertEqual(len(states), torch.accelerator.device_count())
        for state in states:
            self.assertIsInstance(state, torch.Tensor)
            # Documented dtype contract (torch/accelerator/random.py L47-L48).
            self.assertEqual(state.dtype, torch.uint8)
            self.assertGreater(state.numel(), 0)

    def test_elements_match_per_device_state(self):
        """Each list element equals the per-index get_rng_state result."""
        self._require_accelerator()
        states = torch.accelerator.random.get_rng_state_all()
        num_devices = torch.accelerator.device_count()
        for idx in range(num_devices):
            per_state = torch.accelerator.random.get_rng_state(idx)
            # No RNG consumption happens between the two queries, so the
            # byte states must match exactly (integer tensors).
            self.assertTrue(torch.equal(states[idx], per_state))


if __name__ == "__main__":
    run_tests()
