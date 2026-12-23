# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.get_per_process_memory_fraction 接口功能正确性
API 名称：torch.cuda.memory.get_per_process_memory_fraction
API 签名：get_per_process_memory_fraction(device: Device | None = None) -> float

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | device=None 缺省落到当前设备                | 已覆盖（returns_float_in_range）      |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 返回值必须是 float 且在 0~1 区间            | 已覆盖（returns_float_in_range）      |
| 传参与不传参 | 不传 device 与显式传 device 两种形态        | 已覆盖（returns_float_in_range、      |
|              |                                             | explicit_device_matches_default）     |
| 等价类/边界  | set(0.5) 后读回一致（区间中值往返）         | 已覆盖（roundtrip_after_set）         |
| 正常传参     | set/get 往返一致且恢复原值                  | 已覆盖（roundtrip_after_set）         |
| 异常传参 | 越界 fraction 由 setter 拒绝（CUDA RuntimeError/NPU ValueError） | 已覆盖 |
| 混合设备类型 | 按 device 参数返回对应设备的比例            | 已覆盖（explicit_device_matches_default）|

未覆盖项及原因：
- 未覆盖：多卡环境下不同设备各自设置比例后的独立读回（需要多卡环境）。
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
class TestCudaMemoryGetPerProcessMemoryFraction(TestCase):
    """Test cases for torch.cuda.memory.get_per_process_memory_fraction."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._original_fraction = None
        if RUN_FLAG and torch.cuda.is_available() and hasattr(
                torch.cuda, 'get_per_process_memory_fraction'):
            self._original_fraction = torch.cuda.get_per_process_memory_fraction(
                torch.cuda.current_device())

    def tearDown(self):
        if self._original_fraction is not None and hasattr(
                torch.cuda, 'set_per_process_memory_fraction'):
            torch.cuda.set_per_process_memory_fraction(
                self._original_fraction, torch.cuda.current_device())
        super().tearDown()

    def _require_fraction_api(self):
        if not hasattr(torch.cuda, 'get_per_process_memory_fraction'):
            self.skipTest("torch.cuda.get_per_process_memory_fraction is not provided "
                          "by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; memory fraction needs an "
                          "initialized device")

    def test_returns_float_in_range(self):
        """The fraction is a float within [0, 1] for the current device."""
        self._require_fraction_api()
        value = torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device())
        self.assertIsInstance(value, float)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)

    def test_roundtrip_after_set(self):
        """set(0.5) then get returns exactly 0.5; tearDown restores the original."""
        self._require_fraction_api()
        if not hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            self.skipTest("torch.cuda.set_per_process_memory_fraction is not provided "
                          "by this backend")
        torch.cuda.set_per_process_memory_fraction(0.5, torch.cuda.current_device())
        self.assertEqual(
            torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device()), 0.5)

    def test_explicit_device_matches_default(self):
        """Passing the current device explicitly equals the no-argument form."""
        self._require_fraction_api()
        default_value = torch.cuda.get_per_process_memory_fraction()
        explicit_value = torch.cuda.get_per_process_memory_fraction(
            torch.cuda.current_device())
        self.assertEqual(default_value, explicit_value)

    def test_set_get_roundtrip_for_upper_bound(self):
        """set(1.0) then get returns exactly 1.0 (tearDown restores)."""
        self._require_fraction_api()
        if not hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            self.skipTest("torch.cuda.set_per_process_memory_fraction is not provided "
                          "by this backend")
        torch.cuda.set_per_process_memory_fraction(1.0, torch.cuda.current_device())
        self.assertEqual(
            torch.cuda.get_per_process_memory_fraction(torch.cuda.current_device()), 1.0)

    def test_set_rejects_out_of_range(self):
        """set() with a fraction outside [0, 1] must be rejected: CUDA raises
        RuntimeError (TORCH_CHECK); NPU raises ValueError — both are stable
        documented rejections, so either type satisfies this contract."""
        self._require_fraction_api()
        if not hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            self.skipTest("torch.cuda.set_per_process_memory_fraction is not provided "
                          "by this backend")
        with self.assertRaises((ValueError, RuntimeError)):
            torch.cuda.set_per_process_memory_fraction(
                -0.5, torch.cuda.current_device())


if __name__ == "__main__":
    run_tests()
