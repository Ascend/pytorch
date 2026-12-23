# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.nnpack.set_flags 接口功能正确性
API 名称：torch.backends.nnpack.set_flags
API 签名：set_flags(_enabled: bool) -> tuple
          （torch/backends/nnpack/__init__.py:16；写 torch._C._set_nnpack_enabled(_enabled)，
            返回设置前的旧值单元素元组 (orig_enabled,)）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔开关）                        | 不适用                                          |
| 枚举选项     | _enabled 取值仅 True/False 两态               | 已覆盖（set_true/false_read_back_restore）      |
| 参数类型     | _enabled 为必填位置参数，缺参抛 TypeError     | 已覆盖（missing_argument_raises_type_error）    |
| 传参与不传参 | 传参设置形态；缺参为异常形态                  | 已覆盖（set_*、missing_argument_*）             |
| 等价类 | 两态设置读回；同值重复设置幂等（第二次返回前值） | 已覆盖 |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_true/false_read_back_restore）      |
| 异常传参     | 缺参抛 TypeError；返回值为旧值单元素元组      | 已覆盖（missing_argument_*、returns_original_flags_tuple）|
| 混合设备类型 | 纯全局开关，与设备无关                        | 不适用                                          |

未覆盖项及原因：
- 未覆盖：NNPACK 加速是否因该开关实际生效。该行为依赖 NNPACK 内核执行，
  属下游算子行为而非本开关接口契约，不做伪对照。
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
class TestNnpackSetFlags(TestCase):
    """Test cases for torch.backends.nnpack.set_flags."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_nnpack_bindings(self):
        """Guard: the NNPACK enable-state C bindings ship per backend build."""
        if not (hasattr(torch._C, "_get_nnpack_enabled")
                and hasattr(torch._C, "_set_nnpack_enabled")):
            self.skipTest("torch.backends.nnpack.set_flags requires the NNPACK enable-state C "
                          "bindings; not available on this backend")

    def test_set_true_read_back_restore(self):
        """Setting True must read back True, then restore the original value."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        try:
            ret = torch.backends.nnpack.set_flags(True)
            self.assertIs(torch._C._get_nnpack_enabled(), True)
            self.assertEqual(ret, (orig,))
        finally:
            torch.backends.nnpack.set_flags(orig)
        self.assertIs(torch._C._get_nnpack_enabled(), orig)

    def test_set_false_read_back_restore(self):
        """Setting False must read back False, then restore the original value."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        try:
            ret = torch.backends.nnpack.set_flags(False)
            self.assertIs(torch._C._get_nnpack_enabled(), False)
            self.assertEqual(ret, (orig,))
        finally:
            torch.backends.nnpack.set_flags(orig)
        self.assertIs(torch._C._get_nnpack_enabled(), orig)

    def test_returns_original_flags_tuple(self):
        """The return value is the pre-change state as a one-element tuple."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        try:
            ret = torch.backends.nnpack.set_flags(not orig)
            self.assertIsInstance(ret, tuple)
            self.assertEqual(len(ret), 1)
            self.assertIs(ret[0], orig)
        finally:
            torch.backends.nnpack.set_flags(orig)

    def test_missing_argument_raises_type_error(self):
        """_enabled is a required positional argument."""
        self._require_nnpack_bindings()
        with self.assertRaises(TypeError):
            torch.backends.nnpack.set_flags()

    def test_double_set_same_value_is_idempotent(self):
        """Setting the same value twice keeps the state; the second call
        reports the pre-change value of the first call."""
        self._require_nnpack_bindings()
        orig = torch._C._get_nnpack_enabled()
        try:
            target = not orig
            ret1 = torch.backends.nnpack.set_flags(target)
            self.assertIs(ret1[0], orig)
            ret2 = torch.backends.nnpack.set_flags(target)
            self.assertIs(ret2[0], target)
            self.assertIs(torch._C._get_nnpack_enabled(), target)
        finally:
            torch.backends.nnpack.set_flags(orig)


if __name__ == "__main__":
    run_tests()
