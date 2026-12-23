# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.is_flash_attention_available 接口功能正确性
API 名称：torch.backends.cuda.is_flash_attention_available
API 签名：is_flash_attention_available() -> bool
          （torch/backends/cuda/__init__.py:585，委托 torch._C._is_flash_attention_available；
            源码 docstring：非 CUDA 构建下必返回 False）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                    |
|--------------|---------------------------------------------|---------------------------------------------|
| 空/非空      | 无入参，无空值语义                          | 不适用                                      |
| 枚举选项     | 返回值仅 True/False 两态                    | 已覆盖（false_when_build_lacks_cuda）       |
| 参数类型     | 无参形态，返回 bool                         | 已覆盖（returns_bool）                      |
| 传参与不传参 | 无参形态，仅默认调用                        | 已覆盖（各用例）                            |
| 等价类/边界  | 无 CUDA 构建（False）vs 有 CUDA 构建        | 已覆盖（false_when_build_lacks_cuda）       |
| 正常传参     | 无参查询返回稳定结果                        | 已覆盖（repeat_calls_consistent）           |
| 异常传参 | 无入参不触发校验；多余位置参数触发 TypeError | 已覆盖 |
| 混合设备类型 | 依赖构建能力，构建缺失时按可判定契约断言    | 已覆盖（false_when_build_lacks_cuda）       |

未覆盖项及原因：
- 未覆盖：CUDA 构建且具备 FlashAttention 时返回 True 的取值断言。是否
  编入 FlashAttention 依赖构建选项，无法在测试体内静态判定，因此仅在
  「构建无 CUDA 支持」这一可判定分支断言 False，其余分支仅断言类型。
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
class TestIsFlashAttentionAvailable(TestCase):
    """Test cases for torch.backends.cuda.is_flash_attention_available."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_flash_attention_binding(self):
        """Guard: the FlashAttention availability probe ships per backend build."""
        if not hasattr(torch._C, "_is_flash_attention_available"):
            self.skipTest("torch.backends.cuda.is_flash_attention_available requires the "
                          "FlashAttention availability C binding; not available on this backend")

    def test_returns_bool(self):
        """is_flash_attention_available() returns a bool without any argument."""
        self._require_flash_attention_binding()
        self.assertIsInstance(torch.backends.cuda.is_flash_attention_available(), bool)

    def test_false_when_build_lacks_cuda(self):
        """Upstream contract: a build without CUDA support must report False."""
        self._require_flash_attention_binding()
        if not torch.backends.cuda.is_built():
            self.assertIs(torch.backends.cuda.is_flash_attention_available(), False)
        else:
            # Build has CUDA support: the verdict depends on build options,
            # only the return type is decidable here.
            self.assertIsInstance(torch.backends.cuda.is_flash_attention_available(), bool)

    def test_repeat_calls_consistent(self):
        """The build-time probe returns the same verdict on repeated calls."""
        self._require_flash_attention_binding()
        first = torch.backends.cuda.is_flash_attention_available()
        second = torch.backends.cuda.is_flash_attention_available()
        self.assertIs(first, second)

    def test_returns_exact_bool_type(self):
        """The verdict is a genuine bool, not an int."""
        self._require_flash_attention_binding()
        self.assertIs(type(torch.backends.cuda.is_flash_attention_available()), bool)

    def test_extra_arguments_rejected(self):
        """The probe is zero-argument: extra args raise TypeError."""
        self._require_flash_attention_binding()
        with self.assertRaises(TypeError):
            torch.backends.cuda.is_flash_attention_available(0)


if __name__ == "__main__":
    run_tests()
