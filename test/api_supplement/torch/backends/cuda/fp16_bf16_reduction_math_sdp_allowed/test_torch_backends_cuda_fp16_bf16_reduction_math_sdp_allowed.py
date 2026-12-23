# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed 接口功能正确性
API 名称：torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed
API 签名：fp16_bf16_reduction_math_sdp_allowed() -> bool
          （torch/backends/cuda/__init__.py:576，读 torch._C._get_math_sdp_allow_fp16_bf16_reduction；
            配对写接口为 torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                    |
|--------------|---------------------------------------------|---------------------------------------------|
| 空/非空      | 无入参，无空值语义                          | 不适用                                      |
| 枚举选项     | 返回值仅 True/False 两态                    | 已覆盖（set_true_then_false_reflects）      |
| 参数类型     | 无参形态，返回 bool                         | 已覆盖（returns_bool）                      |
| 传参与不传参 | 无参形态，仅默认调用                        | 已覆盖（各用例）                            |
| 等价类/边界  | 开关两态经写接口切换后读取一致              | 已覆盖（set_true_then_false_reflects）      |
| 正常传参     | 与 allow_fp16_bf16_reduction_math_sdp 联动并还原 | 已覆盖（set_true_then_false_reflects）   |
| 异常传参 | 无入参不触发校验；setter 拒绝非 bool 实参 | 已覆盖 |
| 混合设备类型 | 全局 SDPA 开关，与输入设备无关              | 不适用                                      |

未覆盖项及原因：
- 未覆盖：math SDPA 归约精度是否因该开关实际改变。该行为依赖加速器
  attention 执行路径与数值输出，属下游算子行为而非本查询接口契约，
  不做伪对照。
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
class TestFp16Bf16ReductionMathSdpAllowed(TestCase):
    """Test cases for torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_math_sdp_bindings(self):
        """Guard: the math-SDPA flag C bindings are compiled per backend build."""
        if not (hasattr(torch._C, "_get_math_sdp_allow_fp16_bf16_reduction")
                and hasattr(torch._C, "_set_math_sdp_allow_fp16_bf16_reduction")):
            self.skipTest("torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed requires the "
                          "math-SDPA C bindings; not available on this backend")

    def test_returns_bool(self):
        """fp16_bf16_reduction_math_sdp_allowed() returns a bool without any argument."""
        self._require_math_sdp_bindings()
        self.assertIsInstance(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), bool)

    def test_set_true_then_false_reflects(self):
        """The flag must reflect toggles made via the setter, then restore."""
        self._require_math_sdp_bindings()
        old = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        try:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
            self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), True)
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
            self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), False)
        finally:
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(old)
        self.assertIs(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(), old)

    def test_returns_exact_bool_type(self):
        """The getter returns a genuine bool, not an int."""
        self._require_math_sdp_bindings()
        self.assertIs(
            type(torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()), bool)

    def test_set_rejects_non_bool(self):
        """The setter must reject a non-bool argument."""
        self._require_math_sdp_bindings()
        with self.assertRaises((TypeError, RuntimeError)):
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp("yes")

    def test_repeated_get_stable(self):
        """Repeated reads without writes agree."""
        self._require_math_sdp_bindings()
        self.assertEqual(
            torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
            torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed())


if __name__ == "__main__":
    run_tests()
