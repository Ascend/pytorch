# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.random.get_rng_state 接口功能正确性
API 名称：torch.accelerator.random.get_rng_state
API 签名：get_rng_state(device=None, /) -> torch.Tensor
        （torch/accelerator/random.py L27-L43；返回指定加速器设备默认
        Generator 的 RNG 状态，dtype 为 torch.uint8）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 返回的状态张量非空（numel > 0）        | 已覆盖（returns_uint8_state_tensor）|
| 枚举选项     | device 支持 None/int/torch.device 形态 | 已覆盖（device_object_form_matches_default）|
| 参数类型     | device 仅位置传参，关键字传参 → TypeError | 已覆盖（positional_only_signature）|
| 传参与不传参 | 不传参（当前设备）与设备对象/int 传参对照 | 已覆盖（device_object_form_matches_default）|
| 等价类/边界  | 同种子状态一致；不同种子状态必须不同   | 已覆盖（same_seed_restores_same_state、different_seeds_yield_different_states）|
| 正常传参     | 返回 uint8 状态张量                    | 已覆盖（returns_uint8_state_tensor）|
| 异常传参     | 关键字传参 → TypeError                 | 已覆盖（positional_only_signature）|
| 混合设备类型 | 状态取自当前加速器设备默认 Generator   | 不适用                             |

未覆盖项及原因：
- 状态张量本身的设备位置：接口契约只约束 dtype 与内容，未约束返回
  张量落在哪个设备，不做伪断言。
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
class TestRandomGetRngState(TestCase):
    """Test cases for torch.accelerator.random.get_rng_state."""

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
                          "torch.accelerator.random.get_rng_state requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_uint8_state_tensor(self):
        """get_rng_state() returns a non-empty torch.uint8 state tensor."""
        self._require_accelerator()
        state = torch.accelerator.random.get_rng_state()
        self.assertIsInstance(state, torch.Tensor)
        # Documented dtype contract (torch/accelerator/random.py L28-L29).
        self.assertEqual(state.dtype, torch.uint8)
        self.assertGreater(state.numel(), 0)

    def test_same_seed_restores_same_state(self):
        """Reseeding with the same seed restores the exact same RNG state."""
        self._require_accelerator()
        torch.manual_seed(123)
        state1 = torch.accelerator.random.get_rng_state()
        # Consume accelerator RNG so any leak between seeds would show up.
        torch.rand(8, device=self.device)
        torch.manual_seed(123)
        state2 = torch.accelerator.random.get_rng_state()
        # Integer byte tensors: exact equality is the stable assertion.
        self.assertTrue(torch.equal(state1, state2))

    def test_device_object_form_matches_default(self):
        """Passing the current accelerator device equals the no-argument form."""
        self._require_accelerator()
        state_default = torch.accelerator.random.get_rng_state()
        state_device = torch.accelerator.random.get_rng_state(self.device)
        # Both resolve to the current device index
        # (torch/accelerator/random.py L41-L42 + _get_device_index optional path).
        self.assertTrue(torch.equal(state_default, state_device))
        # int index 0 and typed device "name:0" both resolve to device 0
        # (_get_device_index accepts int and torch.device forms).
        state_int = torch.accelerator.random.get_rng_state(0)
        state_named = torch.accelerator.random.get_rng_state(
            torch.device(f"{self.device_name}:0"))
        self.assertTrue(torch.equal(state_int, state_named))
        self.assertEqual(state_int.dtype, torch.uint8)
        self.assertGreater(state_int.numel(), 0)

    def test_different_seeds_yield_different_states(self):
        """States captured under different seeds differ (state tracks the generator)."""
        self._require_accelerator()
        torch.manual_seed(2026)
        state_a = torch.accelerator.random.get_rng_state()
        torch.manual_seed(2027)
        state_b = torch.accelerator.random.get_rng_state()
        # The byte state must reflect the generator seed: distinct seeds must
        # not serialize to identical states (a leak would hide seeding bugs).
        self.assertFalse(torch.equal(state_a, state_b))

    def test_positional_only_signature(self):
        """device is positional-only; keyword passing raises TypeError."""
        self._require_accelerator()
        # Signature "get_rng_state(device=None, /)" forbids keyword arguments
        # (torch/accelerator/random.py L27).
        with self.assertRaises(TypeError):
            torch.accelerator.random.get_rng_state(device=0)


if __name__ == "__main__":
    run_tests()
