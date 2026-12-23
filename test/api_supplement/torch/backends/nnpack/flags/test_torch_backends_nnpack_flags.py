# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.nnpack.flags 接口功能正确性
API 名称：torch.backends.nnpack.flags
API 签名：flags(enabled: bool = False) -> 上下文管理器
          （torch/backends/nnpack/__init__.py:24；进入时 set_flags(enabled) 保存并设置，
            退出时（含异常路径）还原原值）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔上下文开关）                  | 不适用                                          |
| 枚举选项     | enabled 取值仅 True/False 两态                | 已覆盖（sets_and_restores、default_disabled）   |
| 参数类型     | 仅接受 bool enabled；返回上下文管理器         | 已覆盖（sets_and_restores、returns_context_manager）|
| 传参与不传参 | 不传参（默认 False）vs 显式传 True            | 已覆盖（default_disabled、sets_and_restores）   |
| 等价类/边界  | with 内设置、退出还原、异常退出还原           | 已覆盖（sets_and_restores、exception_inside_still_restores）|
| 正常传参 | with 内生效、退出还原；嵌套块 LIFO 还原 | 已覆盖 |
| 异常传参     | with 块内抛异常时仍还原原值                   | 已覆盖（exception_inside_still_restores）       |
| 混合设备类型 | 纯全局开关上下文，与设备无关                  | 不适用                                          |

未覆盖项及原因：
- 未覆盖：NNPACK 加速是否因该开关实际生效。该行为依赖 NNPACK 内核执行，
  属下游算子行为而非本上下文管理器契约，不做伪对照。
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
class TestNnpackFlags(TestCase):
    """Test cases for torch.backends.nnpack.flags."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_nnpack_bindings(self):
        """Guard: the NNPACK enable-state C bindings ship per backend build."""
        if not (hasattr(torch._C, "_get_nnpack_enabled")
                and hasattr(torch._C, "_set_nnpack_enabled")):
            self.skipTest("torch.backends.nnpack.flags requires the NNPACK enable-state C "
                          "bindings; not available on this backend")

    def test_sets_and_restores(self):
        """Inside the block the flag is enabled; after exit the original returns."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        with torch.backends.nnpack.flags(enabled=True):
            self.assertIs(torch._C._get_nnpack_enabled(), True)
        self.assertIs(torch._C._get_nnpack_enabled(), orig)

    def test_default_disabled(self):
        """Calling flags() without arguments disables NNPACK inside the block."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        with torch.backends.nnpack.flags():
            self.assertIs(torch._C._get_nnpack_enabled(), False)
        self.assertIs(torch._C._get_nnpack_enabled(), orig)

    def test_returns_context_manager(self):
        """flags() returns a context manager usable in a with statement."""
        self._require_nnpack_bindings()
        cm = torch.backends.nnpack.flags(enabled=False)
        self.assertTrue(hasattr(cm, "__enter__"))
        self.assertTrue(hasattr(cm, "__exit__"))
        with cm:
            pass

    def test_exception_inside_still_restores(self):
        """An exception inside the block must not leak the temporary state."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        with self.assertRaises(RuntimeError):
            with torch.backends.nnpack.flags(enabled=True):
                raise RuntimeError("boom")
        self.assertIs(torch._C._get_nnpack_enabled(), orig)

    def test_nested_flags_blocks_restore_in_order(self):
        """Nested flags blocks restore the enable state per level (LIFO)."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        with torch.backends.nnpack.flags(enabled=False):
            self.assertIs(torch._C._get_nnpack_enabled(), False)
            with torch.backends.nnpack.flags(enabled=True):
                self.assertIs(torch._C._get_nnpack_enabled(), True)
            self.assertIs(torch._C._get_nnpack_enabled(), False)
        self.assertIs(torch._C._get_nnpack_enabled(), orig)


if __name__ == "__main__":
    run_tests()
