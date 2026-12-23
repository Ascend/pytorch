# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.mkl.is_available 接口功能正确性
API 名称：torch.backends.mkl.is_available
API 签名：is_available() -> bool
          （torch/backends/mkl/__init__.py:5，直接返回 torch._C.has_mkl）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔查询）                        | 不适用                                          |
| 枚举选项     | 返回值仅 True/False 两态                      | 不适用（取值取决于构建，见未覆盖项）            |
| 参数类型 | 无参形态，返回精确 bool | 已覆盖 |
| 传参与不传参 | 无参形态，仅默认调用                          | 已覆盖（各用例）                                |
| 等价类/边界  | 与编译期标志 torch._C.has_mkl 一致            | 已覆盖（matches_compile_time_flag）             |
| 正常传参     | 无参查询返回稳定结果                          | 已覆盖（repeat_calls_consistent）               |
| 异常传参 | 无入参不触发校验；多余位置参数触发 TypeError | 已覆盖 |
| 混合设备类型 | 构建级查询，与设备无关                        | 不适用                                          |

未覆盖项及原因：
- 未覆盖：返回值 True/False 的取值判定。has_mkl 是编译期标志，当前构建
  是否编入 MKL 无法在测试体内改变或静态判定，因此仅断言类型、与编译期
  标志的一致性以及结果稳定性，不做伪对照。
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
class TestMklIsAvailable(TestCase):
    """Test cases for torch.backends.mkl.is_available."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_mkl_flag(self):
        """Guard: the compile-time MKL flag must exist to compare against."""
        if not hasattr(torch._C, "has_mkl"):
            self.skipTest("torch._C.has_mkl is not available on this backend")

    def test_returns_bool(self):
        """is_available() returns a bool without any argument."""
        self._require_mkl_flag()
        self.assertIsInstance(torch.backends.mkl.is_available(), bool)

    def test_matches_compile_time_flag(self):
        """The result must equal the compile-time flag torch._C.has_mkl."""
        self._require_mkl_flag()
        self.assertEqual(torch.backends.mkl.is_available(), torch._C.has_mkl)

    def test_repeat_calls_consistent(self):
        """Repeated calls return the same verdict."""
        self._require_mkl_flag()
        self.assertIs(torch.backends.mkl.is_available(), torch.backends.mkl.is_available())

    def test_returns_exact_bool_type(self):
        """The verdict is a genuine bool, not an int or truthy object."""
        self._require_mkl_flag()
        self.assertIs(type(torch.backends.mkl.is_available()), bool)

    def test_extra_arguments_rejected(self):
        """is_available() is zero-argument: extra args raise TypeError."""
        self._require_mkl_flag()
        with self.assertRaises(TypeError):
            torch.backends.mkl.is_available(0)


if __name__ == "__main__":
    run_tests()
