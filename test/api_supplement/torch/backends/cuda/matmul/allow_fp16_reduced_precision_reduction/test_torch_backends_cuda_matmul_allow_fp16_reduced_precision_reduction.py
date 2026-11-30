# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction 接口功能正确性
API 名称：torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
API 签名：cuBLASModule 属性（__getattr__/__setattr__ 分发）：
          读 torch._C._get_cublas_allow_fp16_reduced_precision_reduction() -> (bool, bool) 取首元素；
          写接受 bool 或长度 1-2 的 bool 列表/元组（torch/backends/cuda/__init__.py:163,194）。
          组合约束：allow_reduced_precision=True 且 allow_splitk=False 不受支持，
          经 torch._C._set_cublas_allow_fp16_reduced_precision_reduction 触发
          Context.cpp get_reduction_option 的 TORCH_CHECK，抛 RuntimeError

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 空列表等空值入参被解析器拒绝                  | 已覆盖（empty_list_raises_type_error）          |
| 枚举选项     | 开关取值仅 True/False 两态                    | 已覆盖（set_bool_true/false_read_back_restore） |
| 参数类型     | 仅 bool 或 bool 序列；str/int 被拒绝          | 已覆盖（invalid_types_raise_type_error）        |
| 传参与不传参 | 属性读取形态 vs 属性赋值形态                  | 已覆盖（get_returns_bool、set_bool_*）          |
| 等价类/边界  | 单元素序列（边界长度 1）与双元素序列（长度 2）| 已覆盖（single_element_list_sets_flags、tuple_sets_both_flags）|
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_bool_*、tuple_sets_both_flags）     |
| 异常传参     | 非 bool/空/超长/元素非 bool 抛 TypeError；(True, False) 组合抛 RuntimeError | 已覆盖（empty_*, too_long_*, non_bool_*, pair_true_*）|
| 混合设备类型 | 全局 cuBLAS 开关，与输入设备无关              | 不适用                                          |

未覆盖项及原因：
- 未覆盖：fp16 矩阵乘归约精度是否因该开关实际改变。该行为依赖 cuBLAS
  内核执行与数值输出，属下游算子行为而非本开关接口契约，不做伪对照。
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

_MAIN = "allow_fp16_reduced_precision_reduction"
_SPLIT = "allow_fp16_reduced_precision_reduction_split_k"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMatmulAllowFp16ReducedPrecisionReduction(TestCase):
    """Test cases for torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.matmul = torch.backends.cuda.matmul

    def _require_cublas_reduction_bindings(self):
        """Guard: the cuBLAS reduced-precision-reduction C bindings per build."""
        if not (hasattr(torch._C, "_get_cublas_allow_fp16_reduced_precision_reduction")
                and hasattr(torch._C, "_set_cublas_allow_fp16_reduced_precision_reduction")):
            self.skipTest("torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction "
                          "requires the cuBLAS reduction C bindings; not available on this backend")

    def _set_both(self, allow_reduced, allow_splitk):
        """Set both paired flags through the two-element sequence form."""
        setattr(self.matmul, _MAIN, (allow_reduced, allow_splitk))

    def test_get_returns_bool(self):
        """Reading the attribute yields a bool."""
        self._require_cublas_reduction_bindings()
        self.assertIsInstance(getattr(self.matmul, _MAIN), bool)

    def test_set_bool_true_read_back_restore(self):
        """Setting True reads back True, then restores the original value."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            setattr(self.matmul, _MAIN, True)
            self.assertIs(getattr(self.matmul, _MAIN), True)
        finally:
            self._set_both(old_main, old_split)
        self.assertIs(getattr(self.matmul, _MAIN), old_main)
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_set_bool_false_read_back_restore(self):
        """Setting False reads back False, then restores the original value."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            setattr(self.matmul, _MAIN, False)
            self.assertIs(getattr(self.matmul, _MAIN), False)
        finally:
            self._set_both(old_main, old_split)
        self.assertIs(getattr(self.matmul, _MAIN), old_main)
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_tuple_sets_both_flags(self):
        """A two-element sequence sets the main flag and the split_k flag together."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            self._set_both(False, True)
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), True)
        finally:
            self._set_both(old_main, old_split)
        self.assertIs(getattr(self.matmul, _MAIN), old_main)
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_single_element_list_sets_flags(self):
        """A one-element list sets the main flag and forces split_k to True."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            setattr(self.matmul, _MAIN, [False])
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), True)
        finally:
            self._set_both(old_main, old_split)
        self.assertIs(getattr(self.matmul, _MAIN), old_main)
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_pair_true_splitk_false_raises_runtime_error(self):
        """Enabling reduced precision with split_k=False is an unsupported state."""
        self._require_cublas_reduction_bindings()
        old_main = getattr(self.matmul, _MAIN)
        old_split = getattr(self.matmul, _SPLIT)
        try:
            # Reach the legal (False, False) state first: the combination
            # (True, False) is only rejected when reduced precision is enabled.
            setattr(self.matmul, _MAIN, (False, False))
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), False)
            with self.assertRaisesRegex(RuntimeError, "allow_splitk=False is not supported"):
                self._set_both(True, False)
            # The rejected assignment must not have mutated either flag.
            self.assertIs(getattr(self.matmul, _MAIN), False)
            self.assertIs(getattr(self.matmul, _SPLIT), False)
        finally:
            self._set_both(old_main, old_split)
        self.assertIs(getattr(self.matmul, _MAIN), old_main)
        self.assertIs(getattr(self.matmul, _SPLIT), old_split)

    def test_invalid_types_raise_type_error(self):
        """A str or int assignment is rejected with TypeError."""
        self._require_cublas_reduction_bindings()
        for bad in ("true", 1, 0):
            with self.assertRaises(TypeError):
                setattr(self.matmul, _MAIN, bad)

    def test_empty_list_raises_type_error(self):
        """An empty sequence is rejected: at least one boolean is required."""
        self._require_cublas_reduction_bindings()
        with self.assertRaisesRegex(TypeError, "at least one boolean"):
            setattr(self.matmul, _MAIN, [])

    def test_too_long_list_raises_type_error(self):
        """A sequence longer than two booleans is rejected."""
        self._require_cublas_reduction_bindings()
        with self.assertRaisesRegex(TypeError, "at most two boolean"):
            setattr(self.matmul, _MAIN, [True, False, True])

    def test_non_bool_element_raises_type_error(self):
        """A non-bool element inside the sequence is rejected."""
        self._require_cublas_reduction_bindings()
        with self.assertRaisesRegex(TypeError, "expects a bool"):
            setattr(self.matmul, _MAIN, [1, True])


if __name__ == "__main__":
    run_tests()
