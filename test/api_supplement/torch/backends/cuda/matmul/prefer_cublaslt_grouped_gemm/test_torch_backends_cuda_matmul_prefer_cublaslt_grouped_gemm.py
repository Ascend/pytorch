# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm 接口功能正确性
API 名称：torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
API 签名：cuBLASModule 属性（__getattr__/__setattr__ 分发）：
          读 torch._C._get_cublaslt_prefer_grouped_gemm() -> bool；
          写 torch._C._set_cublaslt_prefer_grouped_gemm(value)（torch/backends/cuda/__init__.py:161,191）。
          C 绑定以 PyBool_Check 校验入参，非 bool 抛 RuntimeError

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔开关）                        | 不适用                                          |
| 枚举选项     | 开关取值仅 True/False 两态                    | 已覆盖（set_true/false_read_back_restore）      |
| 参数类型     | 属性读取返回 bool；赋值接受 bool              | 已覆盖（get_returns_bool、set_*）               |
| 传参与不传参 | 属性读取形态 vs 属性赋值形态                  | 已覆盖（get_returns_bool、set_*）               |
| 等价类/边界  | bool 等价类两个取值各自设置并读回             | 已覆盖（set_true/false_read_back_restore）      |
| 正常传参 | 设置→读取→还原三段；重复读取稳定 | 已覆盖 |
| 异常传参     | 非 bool（str/int/None）抛 RuntimeError        | 已覆盖（non_bool_input_raises_runtime_error）   |
| 混合设备类型 | 全局 cuBLASLt 开关，与输入设备无关            | 不适用                                          |

未覆盖项及原因：
- 未覆盖：grouped GEMM 是否因该开关实际走 cuBLASLt 路径。该行为依赖
  cuBLASLt 内核可用性与内核执行，属下游算子行为而非本开关接口契约，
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

_FLAG = "prefer_cublaslt_grouped_gemm"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMatmulPreferCublasLtGroupedGemm(TestCase):
    """Test cases for torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.matmul = torch.backends.cuda.matmul

    def _require_grouped_gemm_bindings(self):
        """Guard: the cuBLASLt grouped-GEMM C bindings ship per backend build."""
        if not (hasattr(torch._C, "_get_cublaslt_prefer_grouped_gemm")
                and hasattr(torch._C, "_set_cublaslt_prefer_grouped_gemm")):
            self.skipTest("torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm requires the "
                          "cuBLASLt grouped-GEMM C bindings; not available on this backend")

    def test_get_returns_bool(self):
        """Reading the attribute yields a bool."""
        self._require_grouped_gemm_bindings()
        self.assertIsInstance(getattr(self.matmul, _FLAG), bool)

    def test_set_true_read_back_restore(self):
        """Setting True reads back True, then restores the original value."""
        self._require_grouped_gemm_bindings()
        old = getattr(self.matmul, _FLAG)
        try:
            setattr(self.matmul, _FLAG, True)
            self.assertIs(getattr(self.matmul, _FLAG), True)
        finally:
            setattr(self.matmul, _FLAG, old)
        self.assertIs(getattr(self.matmul, _FLAG), old)

    def test_set_false_read_back_restore(self):
        """Setting False reads back False, then restores the original value."""
        self._require_grouped_gemm_bindings()
        old = getattr(self.matmul, _FLAG)
        try:
            setattr(self.matmul, _FLAG, False)
            self.assertIs(getattr(self.matmul, _FLAG), False)
        finally:
            setattr(self.matmul, _FLAG, old)
        self.assertIs(getattr(self.matmul, _FLAG), old)

    def test_non_bool_input_raises_runtime_error(self):
        """Non-bool values are rejected by the C binding with RuntimeError."""
        self._require_grouped_gemm_bindings()
        old = getattr(self.matmul, _FLAG)
        try:
            for bad in ("true", 1, None):
                with self.assertRaisesRegex(RuntimeError, "expects a bool"):
                    setattr(self.matmul, _FLAG, bad)
            # The rejected assignments must not have changed the flag.
            self.assertIs(getattr(self.matmul, _FLAG), old)
        finally:
            setattr(self.matmul, _FLAG, old)
        self.assertIs(getattr(self.matmul, _FLAG), old)

    def test_repeated_get_stable(self):
        """Repeated reads without writes agree."""
        self._require_grouped_gemm_bindings()
        self.assertEqual(
            getattr(self.matmul, _FLAG), getattr(self.matmul, _FLAG))


if __name__ == "__main__":
    run_tests()
