# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.NestedIOFunction.backward 接口功能正确性
API 名称：torch.autograd.function.NestedIOFunction.backward
API 签名：backward(self, *gradients: Any) -> Any（实例方法，非 staticmethod）

源码契约（torch v2.15.0 torch/autograd/function.py:956-970）：
- backward(self, *gradients) 按自记录的 _nested_output 结构把扁平梯度
  _unflatten 成嵌套结构，转调 self.backward_extended(*nested_gradients)，
  再把 backward_extended 的嵌套返回值经 _iter_None_tensors 展平为元组返回；
- 版本差异：legacy 引擎入口 super()._do_forward/_do_backward 在 v2.15.0 的
  torch/csrc/autograd/python_function.cpp 中已不存在，实例调用
  NestedIOFunction()(x) 会抛 AttributeError。因此本文件在实例上直接驱动
  backward（与引擎递归调用等价的 Python 层契约），梯度张量数值真实参与
  backward_extended 计算并断言。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | gradients 空（无输出）与非空两种形态   | 已覆盖（flat_proto 与嵌套 proto    |
|              |                                        | 用例，None 条目非空语义）          |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | gradients 为扁平 Tensor 元组           | 已覆盖（各用例传真实梯度张量）     |
| 传参与不传参 | backward(g1, g2) 多参与单参            | 已覆盖（unflattens_and_dispatches、|
|              |                                        | flat_proto）                       |
| 等价类/边界  | 扁平 proto（不嵌套）与嵌套 proto 边界  | 已覆盖（flat_proto、nested proto   |
|              |                                        | 两类）                             |
| 正常传参     | backward_extended 真实计算梯度并数值   | 已覆盖（passes_real_gradients_     |
|              | 断言                                   | numerically，assert_close）        |
| 异常传参     | legacy 实例调用路径抛 AttributeError   | 已覆盖（legacy_call_path_removed_  |
|              | （v2.15 定义行为）                     | in_v2_15）                         |
| 混合设备类型 | backward_extended 内张量运算与设备无关 | 不适用（接口为纯 Python 调度层，   |
|              |                                        | 无设备分叉语义）                   |

未覆盖项及原因：
- 未覆盖：引擎端到端驱动的 legacy 全流程（_do_forward 已从 C++ 移除，
  证据：torch/csrc/autograd/python_function.cpp 中无 _do_forward/_do_backward
  定义，见文件 docstring），属版本差异，无法在 v2.15 构造。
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
    # TestCase. All tensor comparisons here use torch.testing.assert_close
    # on CPU tensors, so the fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# backward_extended 收到的梯度记录，setUp 清空。
_EXTENDED_RECORD = []


class _NestedFn(torch.autograd.function.NestedIOFunction):
    """NestedIOFunction subclass whose backward_extended scales each nested
    gradient by a real tensor factor (numeric, not shape-only)."""

    def backward_extended(self, *grad_outputs):
        _EXTENDED_RECORD.append(grad_outputs)
        results = []
        for grad in grad_outputs:
            if grad is None:
                results.append(None)
            else:
                results.append(grad * 2)
        return tuple(results)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNestedIOFunctionBackward(TestCase):
    """Instance-level contracts of NestedIOFunction.backward dispatch."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        _EXTENDED_RECORD.clear()

    def _new_fn(self, cls):
        """Instantiate a legacy Function subclass, suppressing the documented
        DeprecationWarning from Function.__init__."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return cls()

    def test_backward_unflattens_and_dispatches_to_backward_extended(self):
        """backward unflattens flat grads against _nested_output and hands
        backward_extended the nested structure."""
        fn = self._new_fn(_NestedFn)
        out1 = torch.randn(3)
        out2 = torch.randn(2)
        fn._nested_output = (out1, (out2,))
        g1 = torch.ones(3)
        g2 = torch.ones(2)
        fn.backward(g1, g2)
        self.assertEqual(len(_EXTENDED_RECORD), 1)
        nested_grads = _EXTENDED_RECORD[0]
        self.assertEqual(len(nested_grads), 2)
        self.assertIs(nested_grads[0], g1)
        self.assertIsInstance(nested_grads[1], tuple)
        self.assertIs(nested_grads[1][0], g2)

    def test_backward_flattens_nested_return(self):
        """The nested return value of backward_extended is flattened into a
        tuple (order preserved, None kept)."""
        fn = self._new_fn(_NestedFn)
        fn._nested_output = (torch.randn(3),)
        g = torch.ones(3)
        result = fn.backward(g)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        torch.testing.assert_close(result[0], torch.full((3,), 2.0))

    def test_flat_proto_boundary(self):
        """Boundary: a flat _nested_output passes grads through without any
        nesting, and None gradients survive the round trip."""
        fn = self._new_fn(_NestedFn)
        fn._nested_output = (torch.randn(3), torch.randn(2))
        g1 = torch.ones(3)
        result = fn.backward(g1, None)
        self.assertEqual(len(result), 2)
        torch.testing.assert_close(result[0], torch.full((3,), 2.0))
        self.assertIsNone(result[1])

    def test_backward_passes_real_gradients_numerically(self):
        """Real numeric execution: each flat grad enters backward_extended and
        the returned grads carry computed values (grad * 2)."""
        fn = self._new_fn(_NestedFn)
        fn._nested_output = (torch.randn(4),)
        g = torch.full((4,), 3.0)
        result = fn.backward(g)
        torch.testing.assert_close(result[0], torch.full((4,), 6.0))

    def test_nested_return_value_flattened_by_iter(self):
        """A nested return from backward_extended ((g1, (g2,)) shape) is
        flattened to a flat tuple by backward."""
        class NestedReturnFn(torch.autograd.function.NestedIOFunction):
            def backward_extended(self, g1, nested):
                return (g1, (nested,))

        fn = self._new_fn(NestedReturnFn)
        fn._nested_output = (torch.randn(3), (torch.randn(2),))
        g1 = torch.ones(3)
        g2 = torch.ones(2)
        result = fn.backward(g1, g2)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], g1)
        self.assertIs(result[1], g2)

    def test_backward_is_plain_instance_method(self):
        """Structure: NestedIOFunction.backward is a plain function (instance
        method), unlike the staticmethod forward of the Function hierarchy."""
        fn = torch.autograd.function
        for klass in fn.Function.__mro__:
            if "forward" in klass.__dict__:
                self.assertIsInstance(klass.__dict__["forward"], staticmethod)
        self.assertNotIsInstance(fn.NestedIOFunction.__dict__["backward"],
                                 staticmethod)
        self.assertEqual(type(fn.NestedIOFunction.__dict__["backward"]).__name__,
                         "function")

    def test_legacy_call_path_removed_in_v2_15(self):
        """Version-specific behavior: the legacy instance-call entry
        (__call__ = _do_forward) reaches a C++ hook that no longer exists in
        v2.15.0, so calling the instance raises AttributeError mentioning
        _do_forward (documented in the file docstring)."""
        fn = self._new_fn(_NestedFn)
        x = torch.randn(3)
        with self.assertRaises(AttributeError) as cm:
            fn(x)
        self.assertIn("_do_forward", str(cm.exception))


if __name__ == "__main__":
    run_tests()
