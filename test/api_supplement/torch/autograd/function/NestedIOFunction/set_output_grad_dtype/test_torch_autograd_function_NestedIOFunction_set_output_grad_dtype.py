# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.NestedIOFunction.set_output_grad_dtype 接口功能正确性
API 名称：torch.autograd.function.NestedIOFunction.set_output_grad_dtype
API 签名：set_output_grad_dtype(self, *dtypes: torch.dtype | None) -> None（自 FunctionCtx 继承）

源码契约（torch v2.15.0 torch/autograd/function.py:322-360；C++ 侧
torch/csrc/autograd/python_function.cpp:629、2204-2211）：
- NestedIOFunction 未覆写该接口，直接继承 FunctionCtx 版本（同一函数对象）；
- 首次调用读取 self.output_grad_dtypes（C++ 成员初始为空 -> 属性返回 None）
  并把声明元组存入；二次调用抛 RuntimeError("set_output_grad_dtype can only
  be called once")；
- 声明按位置对应各 output，元素为 torch.dtype 或 None，元组按传入顺序保存。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 初始 output_grad_dtypes 为 None（空）， | 已覆盖（initial_state_is_none、    |
|              | 调用后为非空元组                       | stored_tuple_preserved）           |
| 枚举选项     | torch.dtype / None 两种声明形态        | 已覆盖（stored_tuple_preserved）   |
| 参数类型     | 继承身份（与 FunctionCtx 同一函数）    | 已覆盖（inherited_from_function_  |
|              |                                        | ctx assertIs）                     |
| 传参与不传参 | 单 dtype 与多 dtype（含 None）两种传参 | 已覆盖（single 与 mixed 两个用例） |
| 等价类/边界  | 不同 dtype 组合（float32/float64）     | 已覆盖（stored_tuple_preserved）   |
| 正常传参     | 声明元组按序保存（类型+None 逐项断言） | 已覆盖（stored_tuple_preserved）   |
| 异常传参     | 二次调用 RuntimeError（定义异常路径）  | 已覆盖（second_call_raises）       |
| 混合设备类型 | 接口仅存储声明，dtype 语义与设备无关   | 不适用                             |

未覆盖项及原因：
- 未覆盖：声明的 dtype 在引擎侧对 backward 梯度 dtype 的实际投射——legacy
  NestedIOFunction 的引擎入口 _do_forward/_do_backward 在 v2.15.0 已移除
  （见 backward 文件 docstring 的版本差异说明），引擎消费路径无法端到端
  构造；该投射契约已在 BackwardCFunction.set_output_grad_dtype 文件以现代
  apply 流程覆盖。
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
    # TestCase. This file only checks dtype-declaration storage on plain
    # torch dtypes, so the fallback is safe.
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
class TestNestedIOFunctionSetOutputGradDtype(TestCase):
    """Storage/once-only contract of the inherited set_output_grad_dtype on
    NestedIOFunction instances."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not hasattr(torch.autograd.function.NestedIOFunction,
                       "set_output_grad_dtype"):
            self.skipTest("set_output_grad_dtype requires torch >= 2.14 "
                          "(absent on NestedIOFunction in this build)")

    def _new_fn(self):
        """Instantiate a NestedIOFunction subclass, suppressing the documented
        DeprecationWarning from Function.__init__."""
        class BareFn(torch.autograd.function.NestedIOFunction):
            pass

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return BareFn()

    def test_inherited_from_function_ctx(self):
        """NestedIOFunction reuses FunctionCtx.set_output_grad_dtype verbatim."""
        fn = torch.autograd.function
        self.assertIs(fn.NestedIOFunction.set_output_grad_dtype,
                      fn.FunctionCtx.set_output_grad_dtype)

    def test_initial_state_is_none(self):
        """Before any declaration the C++-backed attribute reads back None."""
        fn = self._new_fn()
        self.assertIsNone(fn.output_grad_dtypes)

    def test_single_dtype_stored(self):
        """A single declaration is stored as a one-element tuple."""
        fn = self._new_fn()
        fn.set_output_grad_dtype(torch.float32)
        self.assertEqual(len(fn.output_grad_dtypes), 1)
        self.assertIs(fn.output_grad_dtypes[0], torch.float32)

    def test_stored_tuple_preserved(self):
        """Mixed declarations (dtype and None) are stored positionally and
        order-preserving."""
        fn = self._new_fn()
        fn.set_output_grad_dtype(torch.float32, None, torch.float64)
        stored = fn.output_grad_dtypes
        self.assertIsInstance(stored, tuple)
        self.assertEqual(len(stored), 3)
        self.assertIs(stored[0], torch.float32)
        self.assertIsNone(stored[1])
        self.assertIs(stored[2], torch.float64)

    def test_second_call_raises(self):
        """A second declaration on the same instance raises RuntimeError with
        the documented message."""
        fn = self._new_fn()
        fn.set_output_grad_dtype(torch.float32)
        with self.assertRaisesRegex(RuntimeError,
                                    "set_output_grad_dtype can only be called once"):
            fn.set_output_grad_dtype(torch.float64)
        # The first declaration is preserved (the second call failed before
        # mutating state).
        self.assertIs(fn.output_grad_dtypes[0], torch.float32)


if __name__ == "__main__":
    run_tests()
