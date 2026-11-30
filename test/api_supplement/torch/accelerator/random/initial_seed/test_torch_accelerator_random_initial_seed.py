# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.random.initial_seed 接口功能正确性
API 名称：torch.accelerator.random.initial_seed
API 签名：initial_seed(device=None, /) -> int
        （torch/accelerator/random.py L8-L24；返回指定加速器设备默认
        Generator 的初始种子，torch.manual_seed 会同时设置该值）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（返回标量 int）             | 不适用                             |
| 枚举选项     | device 支持 None/int/torch.device 形态 | 已覆盖（device_object_form_matches_default）|
| 参数类型     | device 仅位置传参，关键字传参 → TypeError | 已覆盖（positional_only_signature）|
| 传参与不传参 | 不传参（当前设备）与设备对象/int 传参对照 | 已覆盖（device_object_form_matches_default）|
| 等价类/边界  | manual_seed 后读取值必须与所设种子一致 | 已覆盖（manual_seed_sets_initial_seed）|
| 正常传参     | 返回 int 且同种子随机序列可复现        | 已覆盖（seed_reproducibility_of_rand）|
| 异常传参     | 关键字传参 → TypeError                 | 已覆盖（positional_only_signature）|
| 混合设备类型 | 种子取自当前加速器设备默认 Generator   | 不适用                             |

未覆盖项及原因：
- 多卡设备上各 index 种子的独立性：torch.manual_seed 对所有设备写入
  同一种子，逐设备差异依赖硬件配置，不做伪对照。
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
class TestRandomInitialSeed(TestCase):
    """Test cases for torch.accelerator.random.initial_seed."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not hasattr(torch.accelerator, "random"):
            self.skipTest("torch.accelerator.random requires torch >= 2.14 "
                          "(namespace absent on this build)")

    def _require_accelerator(self):
        """Guard: seed queries need a real accelerator default generator."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.random.initial_seed requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_int(self):
        """initial_seed() returns a Python int."""
        self._require_accelerator()
        seed = torch.accelerator.random.initial_seed()
        self.assertIsInstance(seed, int)
        self.assertNotIsInstance(seed, bool)

    def test_manual_seed_sets_initial_seed(self):
        """torch.manual_seed(seed) is reflected by initial_seed()."""
        self._require_accelerator()
        torch.manual_seed(2026)
        self.assertEqual(torch.accelerator.random.initial_seed(), 2026)

    def test_device_object_form_matches_default(self):
        """Passing the current accelerator device equals the no-argument form."""
        self._require_accelerator()
        seed_default = torch.accelerator.random.initial_seed()
        seed_device = torch.accelerator.random.initial_seed(self.device)
        # Both resolve to the current device index
        # (torch/accelerator/random.py L22-L23 + _get_device_index optional path).
        self.assertEqual(seed_default, seed_device)
        # int index 0 and typed device "name:0" both resolve to device 0
        # (_get_device_index accepts int and torch.device forms).
        seed_int = torch.accelerator.random.initial_seed(0)
        seed_named = torch.accelerator.random.initial_seed(
            torch.device(f"{self.device_name}:0"))
        self.assertEqual(seed_int, seed_named)

    def test_seed_reproducibility_of_rand(self):
        """The same accelerator seed yields the same torch.rand sequence."""
        self._require_accelerator()
        torch.manual_seed(2026)
        first = torch.rand(8, device=self.device)
        torch.manual_seed(2026)
        second = torch.rand(8, device=self.device)
        torch.testing.assert_close(first, second)

    def test_positional_only_signature(self):
        """device is positional-only; keyword passing raises TypeError."""
        self._require_accelerator()
        # Signature "initial_seed(device=None, /)" forbids keyword arguments
        # (torch/accelerator/random.py L8).
        with self.assertRaises(TypeError):
            torch.accelerator.random.initial_seed(device=0)


if __name__ == "__main__":
    run_tests()
