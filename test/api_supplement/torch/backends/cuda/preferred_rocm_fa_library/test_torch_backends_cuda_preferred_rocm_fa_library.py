# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.preferred_rocm_fa_library 接口功能正确性
API 名称：torch.backends.cuda.preferred_rocm_fa_library
API 签名：preferred_rocm_fa_library(backend: None | str | torch._C._ROCmFABackend = None) -> torch._C._ROCmFABackend
          （torch/backends/cuda/__init__.py:457，ROCm 专用：无参查询当前偏好，传参设置并返回新值；
            合法字符串 default/aotriton/ck；类型非法时抛 ValueError，字符串非法时抛 RuntimeError）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | backend=None 即查询语义                       | 已覆盖（no_arg_returns_current）                |
| 枚举选项     | 合法字符串 default/aotriton/ck                | 已覆盖（set_string_and_restore、default_string_option）|
| 参数类型     | 仅 str/枚举/None；其他类型抛 ValueError       | 已覆盖（invalid_type_raises_value_error）       |
| 传参与不传参 | 不传参查询 vs 传参设置并返回新值              | 已覆盖（no_arg_returns_current、set_string_*）  |
| 等价类/边界  | ROCm 专用接口在非 ROCm 构建上缺失时跳过       | 已覆盖（能力探测守卫 skipTest）                 |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_string_and_restore）                |
| 异常传参     | 非法字符串抛 RuntimeError、非法类型抛 ValueError | 已覆盖（invalid_string_raises、invalid_type_*） |
| 混合设备类型 | ROCm 专用全局偏好，非 ROCm 后端不可用即跳过   | 已覆盖（能力探测守卫 skipTest）                 |

未覆盖项及原因：
- 未覆盖：设置后 FlashAttention 是否实际路由到 AOTriton/CK。该行为依赖
  ROCm 设备与后端库执行，属下游算子行为而非本接口契约，不做伪对照。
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
class TestPreferredRocmFaLibrary(TestCase):
    """Test cases for torch.backends.cuda.preferred_rocm_fa_library."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_rocm_fa_bindings(self):
        """Guard: the ROCm FlashAttention preference bindings ship with ROCm builds."""
        if not (hasattr(torch._C, "_get_rocm_fa_preferred_backend")
                and hasattr(torch._C, "_set_rocm_fa_preferred_backend")
                and hasattr(torch._C, "_ROCmFABackend")):
            self.skipTest("torch.backends.cuda.preferred_rocm_fa_library requires the ROCm "
                          "FlashAttention backend bindings; not available on this backend")

    def test_no_arg_returns_current(self):
        """Calling without arguments returns the current preferred FA backend."""
        self._require_rocm_fa_bindings()
        ret = torch.backends.cuda.preferred_rocm_fa_library()
        self.assertIsInstance(ret, torch._C._ROCmFABackend)

    def test_set_string_and_restore(self):
        """Setting by string returns the new value and persists, then restore."""
        self._require_rocm_fa_bindings()
        old = torch.backends.cuda.preferred_rocm_fa_library()
        try:
            ret = torch.backends.cuda.preferred_rocm_fa_library("aotriton")
            self.assertEqual(ret, torch._C._ROCmFABackend.AOTriton)
            self.assertEqual(torch.backends.cuda.preferred_rocm_fa_library(),
                             torch._C._ROCmFABackend.AOTriton)
            ret = torch.backends.cuda.preferred_rocm_fa_library("ck")
            self.assertEqual(ret, torch._C._ROCmFABackend.Ck)
        finally:
            torch.backends.cuda.preferred_rocm_fa_library(old)
        self.assertEqual(torch.backends.cuda.preferred_rocm_fa_library(), old)

    def test_enum_argument_accepted(self):
        """The enum form of the argument sets the same preference."""
        self._require_rocm_fa_bindings()
        old = torch.backends.cuda.preferred_rocm_fa_library()
        try:
            ret = torch.backends.cuda.preferred_rocm_fa_library(torch._C._ROCmFABackend.AOTriton)
            self.assertEqual(ret, torch._C._ROCmFABackend.AOTriton)
        finally:
            torch.backends.cuda.preferred_rocm_fa_library(old)
        self.assertEqual(torch.backends.cuda.preferred_rocm_fa_library(), old)

    def test_default_string_option(self):
        """The 'default' string sets the Default FA backend."""
        self._require_rocm_fa_bindings()
        old = torch.backends.cuda.preferred_rocm_fa_library()
        try:
            ret = torch.backends.cuda.preferred_rocm_fa_library("default")
            self.assertEqual(ret, torch._C._ROCmFABackend.Default)
            self.assertEqual(torch.backends.cuda.preferred_rocm_fa_library(),
                             torch._C._ROCmFABackend.Default)
        finally:
            torch.backends.cuda.preferred_rocm_fa_library(old)
        self.assertEqual(torch.backends.cuda.preferred_rocm_fa_library(), old)

    def test_invalid_string_raises(self):
        """An unknown backend string is rejected with RuntimeError."""
        self._require_rocm_fa_bindings()
        with self.assertRaisesRegex(RuntimeError, "Unknown input value"):
            torch.backends.cuda.preferred_rocm_fa_library("not_a_backend")

    def test_invalid_type_raises_value_error(self):
        """A non-str/non-enum argument is rejected with ValueError."""
        self._require_rocm_fa_bindings()
        with self.assertRaisesRegex(ValueError, "Unknown input value"):
            torch.backends.cuda.preferred_rocm_fa_library(123)


if __name__ == "__main__":
    run_tests()
