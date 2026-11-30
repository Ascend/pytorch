# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp 接口功能正确性
API 名称：torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp
API 签名：allow_fp16_bf16_reduction_math_sdp(enabled: bool) -> None
          （torch/backends/cuda/__init__.py:567，写 torch._C._set_math_sdp_allow_fp16_bf16_reduction；
            配对读取接口为 torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed）。
            C 绑定以 PyBool_Check 校验入参，非 bool 抛 RuntimeError

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                   |
|--------------|---------------------------------------------|--------------------------------------------|
| 空/非空      | enabled=None 等空值入参被 C 绑定拒绝        | 已覆盖（non_bool_input_raises_runtime_error）|
| 枚举选项     | 开关取值仅 True/False 两态                  | 已覆盖（set_true_*, set_false_*）          |
| 参数类型     | 仅接受 bool，非 bool 抛 RuntimeError        | 已覆盖（non_bool_input_raises_runtime_error）|
| 传参与不传参 | enabled 为必填位置参数，缺参抛 TypeError    | 已覆盖（missing_argument_raises_type_error）|
| 等价类/边界  | bool 等价类两个取值各自设置并读回           | 已覆盖（set_true_*, set_false_*）          |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段        | 已覆盖（set_true_*, set_false_*）          |
| 异常传参     | 非 bool 抛 RuntimeError、缺参抛 TypeError   | 已覆盖（non_bool_*, missing_argument_*）   |
| 混合设备类型 | 全局编译期开关，与输入设备无关              | 不适用                                     |

未覆盖项及原因：
- 未覆盖：math SDPA 内核实际计算路径是否受该开关影响。该行为依赖加速器
  attention 内核执行，属下游算子行为而非本开关接口契约，不做伪对照。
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
class TestAllowFp16Bf16ReductionMathSdp(TestCase):
    """Test cases for torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_math_sdp_bindings(self):
        """Guard: the math-SDPA flag C bindings are compiled per backend build."""
        if not (hasattr(torch._C, "_set_math_sdp_allow_fp16_bf16_reduction")
                and hasattr(torch._C, "_get_math_sdp_allow_fp16_bf16_reduction")):
            self.skipTest("torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp requires the "
                          "math-SDPA C bindings; not available on this backend")

    def test_set_true_read_back_and_restore(self):
        """Setting True must be readable via fp16_bf16_reduction_math_sdp_allowed."""
        self._require_math_sdp_bindings()
        old = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        try:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
            self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), True)
        finally:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(old)
        self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), old)

    def test_set_false_read_back_and_restore(self):
        """Setting False must be readable via fp16_bf16_reduction_math_sdp_allowed."""
        self._require_math_sdp_bindings()
        old = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        try:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
            self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), False)
        finally:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(old)
        self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), old)

    def test_returns_none(self):
        """The setter is a plain function and returns None (no ContextProp)."""
        self._require_math_sdp_bindings()
        old = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        try:
            ret = torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
            self.assertIsNone(ret)
        finally:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(old)
        self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), old)

    def test_non_bool_input_raises_runtime_error(self):
        """Non-bool values (including None) are rejected with RuntimeError."""
        self._require_math_sdp_bindings()
        for bad in (None, "true", 1):
            with self.assertRaisesRegex(RuntimeError, "expects a bool"):
                torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(bad)

    def test_missing_argument_raises_type_error(self):
        """enabled is a required positional argument."""
        self._require_math_sdp_bindings()
        with self.assertRaises(TypeError):
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp()


if __name__ == "__main__":
    run_tests()
