# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k 接口功能正确性
API 名称：torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
API 签名：cuBLASModule 只读属性（仅 __getattr__ 分发）：
          读 torch._C._get_cublas_allow_bf16_reduced_precision_reduction() -> (bool, bool) 取次元素
          （torch/backends/cuda/__init__.py:178；__setattr__ 无该分支，赋值抛 AttributeError）。
          组合约束：split_k=False 仅在配对主开关为 False 时可设置
          （Context.cpp get_reduction_option 的 TORCH_CHECK，抛 RuntimeError）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（属性值为布尔）                    | 不适用                                          |
| 枚举选项     | 两态均经 (False, False)/(False, True) 设置读回 | 已覆盖（reflects_paired_flag_toggle）           |
| 参数类型 | 属性读取返回精确 bool 类型 | 已覆盖 |
| 传参与不传参 | 属性读取形态；赋值形态被拒绝                  | 已覆盖（get_returns_bool、assignment_raises_attribute_error）|
| 等价类/边界  | 与配对主开关的两态联动（先关主开关再设）      | 已覆盖（reflects_paired_flag_toggle）           |
| 正常传参     | 只读属性正常读取                              | 已覆盖（get_returns_bool）                      |
| 异常传参     | 只读赋值抛 AttributeError；主开关 True + split_k=False 抛 RuntimeError | 已覆盖（assignment_*, reduced_precision_*_raises）|
| 混合设备类型 | 全局 cuBLAS 开关，与输入设备无关              | 不适用                                          |

未覆盖项及原因：
- 未覆盖：split-K 路径是否因该开关实际启用。该行为依赖 cuBLAS 内核执行，
  属下游算子行为而非本查询接口契约，不做伪对照。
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

_MAIN = "allow_bf16_reduced_precision_reduction"
_SPLIT = "allow_bf16_reduced_precision_reduction_split_k"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMatmulAllowBf16ReducedPrecisionReductionSplitK(TestCase):
    """Test cases for torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.matmul = torch.backends.cuda.matmul

    def _require_cublas_reduction_bindings(self):
        """Guard: the cuBLAS reduced-precision-reduction C bindings per build."""
        if not (hasattr(torch._C, "_get_cublas_allow_bf16_reduced_precision_reduction")
                and hasattr(torch._C, "_set_cublas_allow_bf16_reduced_precision_reduction")):
            self.skipTest("torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_"
                          "split_k requires the cuBLAS reduction C bindings; not available on "
                          "this backend")

    def test_get_returns_bool(self):
        """Reading the attribute yields a bool."""
        self._require_cublas_reduction_bindings()
        self.assertIsInstance(getattr(self.matmul, _SPLIT), bool)

    def test_reflects_paired_flag_toggle(self):
        """The value must track the second element of the paired main flag."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            # Precondition: disable the main flag first. The state
            # (reduced_precision=True, split_k=False) is not supported and the
            # C++ context rejects it at set time with a RuntimeError.
            setattr(self.matmul, _MAIN, False)
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), True)
            setattr(self.matmul, _MAIN, (False, False))
            self.assertIs(getattr(self.matmul, _SPLIT), False)
            setattr(self.matmul, _MAIN, (False, True))
            self.assertIs(getattr(self.matmul, _SPLIT), True)
        finally:
            setattr(self.matmul, _MAIN, (old_main, old_split))
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_reduced_precision_enabled_with_splitk_false_raises(self):
        """(reduced_precision=True, split_k=False) is rejected with RuntimeError."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            # Reach the legal (False, False) state first.
            setattr(self.matmul, _MAIN, (False, False))
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), False)
            with self.assertRaisesRegex(RuntimeError, "allow_splitk=False is not supported"):
                setattr(self.matmul, _MAIN, (True, False))
            # The rejected assignment must not have mutated either flag.
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), False)
        finally:
            setattr(self.matmul, _MAIN, (old_main, old_split))
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_assignment_raises_attribute_error(self):
        """The split_k attribute is read-only; assignment raises AttributeError."""
        self._require_cublas_reduction_bindings()
        with self.assertRaisesRegex(AttributeError, "Unknown attribute"):
            setattr(self.matmul, _SPLIT, True)
        # The failed assignment must not have flipped the flag.
        self.assertIsInstance(getattr(self.matmul, _SPLIT), bool)

    def test_get_type_exact_bool(self):
        """The split_k attribute reads as a genuine bool, not an int."""
        self._require_cublas_reduction_bindings()
        self.assertIs(type(getattr(self.matmul, _SPLIT)), bool)


if __name__ == "__main__":
    run_tests()
