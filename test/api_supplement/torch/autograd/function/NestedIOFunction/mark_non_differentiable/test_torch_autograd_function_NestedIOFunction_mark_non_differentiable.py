# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.NestedIOFunction.mark_non_differentiable 接口功能正确性
API 名称：torch.autograd.function.NestedIOFunction.mark_non_differentiable
API 签名：mark_non_differentiable(self, *args: Any, **kwargs: Any) -> None（实例方法覆写）

源码契约（torch v2.15.0 torch/autograd/function.py:1005-1009 与 866-895）：
- NestedIOFunction 覆写 FunctionCtx.mark_non_differentiable：先把 (args, kwargs)
  经 _iter_tensors 展平（递归展开嵌套 tuple/list/dict，仅保留 Tensor，None
  跳过，其余类型抛 ValueError），再存入 self.non_differentiable 元组；
- 与 FunctionCtx 版本（直存 args）不同，这是 NestedIOFunction 专属的展平语义。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 不传参 -> 空元组；传参 -> 非空展平元组 | 已覆盖（empty_call 与各传参用例）  |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 非张量入参（int）抛 ValueError         | 已覆盖（non_tensor_raises）        |
| 传参与不传参 | 位置参数、关键字参数两种传参形态       | 已覆盖（positional 与 kwargs 用例）|
| 等价类/边界  | None 条目（跳过）与嵌套结构边界        | 已覆盖（none_entries_skipped、     |
|              |                                        | nested_args_flattened）            |
| 正常传参     | 展平结果与原张量对象恒等               | 已覆盖（assertIs 逐元素对照）      |
| 异常传参     | 非张量非 None 入参 ValueError          | 已覆盖（non_tensor_raises）        |
| 混合设备类型 | 接口只做对象展平存储，与设备无关       | 不适用                             |

未覆盖项及原因：
- 未覆盖：non_differentiable 在引擎侧对输出 requires_grad 的实际效果——
  legacy 全流程引擎入口在 v2.15 已移除（见 backward 文件 docstring 的版本
  差异说明），无法端到端构造；本文件覆盖该接口自身的展平存储契约。
"""
import os
import unittest
import warnings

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
    # TestCase. This file only checks object-flattening structure on plain
    # torch tensors, so the fallback is safe.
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
class TestNestedIOFunctionMarkNonDifferentiable(TestCase):
    """Flattening/storage contract of the NestedIOFunction-specific override."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _new_fn(self):
        """Instantiate a NestedIOFunction subclass, suppressing the documented
        DeprecationWarning from Function.__init__."""
        class BareFn(torch.autograd.function.NestedIOFunction):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return BareFn()

    def test_overrides_function_ctx_version(self):
        """NestedIOFunction defines its own mark_non_differentiable (flattening
        semantics), it is not the FunctionCtx implementation."""
        fn = torch.autograd.function
        self.assertIsNot(fn.NestedIOFunction.mark_non_differentiable,
                         fn.FunctionCtx.mark_non_differentiable)

    def test_positional_args_flattened(self):
        """Nested positional args (tensor, (tensor,)) flatten into a single
        tuple, preserving object identity and order."""
        fn = self._new_fn()
        t1 = torch.randn(3)
        t2 = torch.randn(2)
        fn.mark_non_differentiable(t1, (t2,))
        recorded = fn.non_differentiable
        self.assertIsInstance(recorded, tuple)
        self.assertEqual(len(recorded), 2)
        self.assertIs(recorded[0], t1)
        self.assertIs(recorded[1], t2)

    def test_kwargs_flattened(self):
        """Keyword arguments are flattened as well (dict values are walked
        recursively by _iter_tensors)."""
        fn = self._new_fn()
        t1 = torch.randn(3)
        t2 = torch.randn(2)
        fn.mark_non_differentiable(first=t1, second=(t2,))
        recorded = fn.non_differentiable
        self.assertEqual(len(recorded), 2)
        self.assertIs(recorded[0], t1)
        self.assertIs(recorded[1], t2)

    def test_none_entries_skipped(self):
        """None entries are skipped by the flattening (only tensors are kept),
        while real tensors are preserved."""
        fn = self._new_fn()
        t1 = torch.randn(3)
        fn.mark_non_differentiable(None, t1, None)
        recorded = fn.non_differentiable
        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0], t1)

    def test_empty_call(self):
        """Boundary: calling with no arguments stores an empty tuple."""
        fn = self._new_fn()
        fn.mark_non_differentiable()
        self.assertEqual(fn.non_differentiable, ())

    def test_non_tensor_raises(self):
        """A non-tensor, non-None argument cannot be processed by the auto
        nesting filter and raises ValueError."""
        fn = self._new_fn()
        with self.assertRaises(ValueError):
            fn.mark_non_differentiable(1)


if __name__ == "__main__":
    run_tests()
