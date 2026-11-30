# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.NestedIOFunction.backward_extended 接口功能正确性
API 名称：torch.autograd.function.NestedIOFunction.backward_extended
API 签名：backward_extended(self, *grad_output: Any) -> Any（用户覆写的实例方法）

源码契约（torch v2.15.0 torch/autograd/function.py:1017-1021）：
- backward_extended 是用户定义的反向实现入口，默认实现抛 NotImplementedError；
- NestedIOFunction.backward 把扁平梯度按 _nested_output 展开成嵌套结构后
  调用 backward_extended（见 backward 文件），其返回值再被展平；
- 版本差异：legacy 引擎入口（super()._do_forward/_do_backward）在 v2.15.0
  的 C++ 层已移除（torch/csrc/autograd/python_function.cpp 无对应定义），
  因此本文件在实例上直接驱动 backward -> backward_extended 链路，梯度张量
  真实参与计算并断言数值。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 嵌套梯度元组非空（真实张量）           | 已覆盖（receives_nested_grads）    |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 梯度张量与嵌套元组两种形态             | 已覆盖（nested 与 flat 两类用例）  |
| 传参与不传参 | 单梯度/多梯度调用形态                  | 已覆盖（single_output 与 multi）   |
| 等价类/边界  | 扁平 proto（无嵌套层）边界             | 已覆盖（flat_proto_boundary）      |
| 正常传参     | backward_extended 内真实张量运算数值   | 已覆盖（numeric、chain 用例        |
|              | 正确                                   | assert_close）                     |
| 异常传参     | 未覆写时抛 NotImplementedError（定义   | 已覆盖（default_raises_not_       |
|              | 异常路径）                             | implemented）                      |
| 混合设备类型 | backward_extended 为纯 Python 调度层， | 不适用（无设备分叉语义）           |
|              | 张量运算与设备无关                     |                                    |

未覆盖项及原因：
- 未覆盖：引擎端到端驱动的 legacy 全流程（C++ _do_forward/_do_backward 已
  移除，见 backward 文件 docstring 的版本差异说明），无法在 v2.15 构造。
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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNestedIOFunctionBackwardExtended(TestCase):
    """Contracts of the user-overridable backward_extended hook."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _new_fn(self, cls):
        """Instantiate a legacy Function subclass, suppressing the documented
        DeprecationWarning from Function.__init__."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return cls()

    def test_default_raises_not_implemented(self):
        """Without an override, driving backward reaches backward_extended and
        hits its default NotImplementedError."""
        class BareFn(torch.autograd.function.NestedIOFunction):
            pass

        fn = self._new_fn(BareFn)
        fn._nested_output = (torch.randn(3),)
        with self.assertRaises(NotImplementedError):
            fn.backward(torch.ones(3))

    def test_override_receives_nested_grads(self):
        """The override receives gradients in the same nesting as the recorded
        _nested_output, and its real tensor math yields correct values."""
        seen = []

        class NestedFn(torch.autograd.function.NestedIOFunction):
            def backward_extended(self, g1, nested):
                seen.append((g1, nested))
                inner = nested[0]
                return g1, inner * 2

        fn = self._new_fn(NestedFn)
        fn._nested_output = (torch.randn(3), (torch.randn(2),))
        g1 = torch.full((3,), 1.0)
        g2 = torch.full((2,), 3.0)
        result = fn.backward(g1, g2)
        self.assertEqual(len(seen), 1)
        got_g1, got_nested = seen[0]
        self.assertIs(got_g1, g1)
        self.assertIsInstance(got_nested, tuple)
        self.assertIs(got_nested[0], g2)
        self.assertEqual(len(result), 2)
        torch.testing.assert_close(result[0], torch.full((3,), 1.0))
        torch.testing.assert_close(result[1], torch.full((2,), 6.0))

    def test_flat_proto_boundary(self):
        """Boundary: with a flat _nested_output, backward_extended receives
        the grads as a flat positional list."""
        seen = []

        class FlatFn(torch.autograd.function.NestedIOFunction):
            def backward_extended(self, *grads):
                seen.append(grads)
                return tuple(g for g in grads)

        fn = self._new_fn(FlatFn)
        fn._nested_output = (torch.randn(3), torch.randn(2))
        g1 = torch.ones(3)
        g2 = torch.ones(2)
        fn.backward(g1, g2)
        self.assertEqual(seen[0], (g1, g2))

    def test_single_output_numeric(self):
        """Real execution with one output: backward_extended computes
        grad * weight and the value flows back through backward."""
        class ScaleFn(torch.autograd.function.NestedIOFunction):
            def backward_extended(self, grad):
                return grad * 3.0

        fn = self._new_fn(ScaleFn)
        fn._nested_output = (torch.randn(4),)
        g = torch.full((4,), 2.0)
        result = fn.backward(g)
        torch.testing.assert_close(result[0], torch.full((4,), 6.0))

    def test_backward_extended_chained_with_saved_like_inputs(self):
        """backward_extended can consume the tensors captured alongside the
        call (chain rule math: gx = grad * w, gw = grad * x)."""
        class ChainFn(torch.autograd.function.NestedIOFunction):
            def __init__(self):
                super().__init__()
                self.x = torch.full((3,), 2.0)
                self.w = torch.full((3,), 5.0)

            def backward_extended(self, grad):
                return grad * self.w, grad * self.x

        fn = self._new_fn(ChainFn)
        fn._nested_output = (torch.randn(3),)
        g = torch.ones(3)
        gx, gw = fn.backward(g)
        torch.testing.assert_close(gx, torch.full((3,), 5.0))
        torch.testing.assert_close(gw, torch.full((3,), 2.0))


if __name__ == "__main__":
    run_tests()
