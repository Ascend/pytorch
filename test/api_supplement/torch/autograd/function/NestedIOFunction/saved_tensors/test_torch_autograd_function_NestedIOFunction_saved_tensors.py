# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.NestedIOFunction.saved_tensors 接口功能正确性
API 名称：torch.autograd.function.NestedIOFunction.saved_tensors
API 签名：saved_tensors -> Any（property 覆写，按 _to_save_nested 还原嵌套结构）

源码契约（torch v2.15.0 torch/autograd/function.py:984-997）：
- NestedIOFunction.save_for_backward(self, *args) 先把入参经 _iter_tensors 展平
  存入 self.to_save（引擎消费的扁平接口），并把原始嵌套结构记录到
  self._to_save_nested；
- saved_tensors property 委托基类（C++ 层，torch/csrc/autograd/
  python_function.cpp:2027-2050 读取引擎保存的 saved_variables）后，按
  _to_save_nested 把扁平结果 _unflatten 回嵌套结构。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空保存（_to_save_nested=()）与含张量   | 已覆盖（empty_save_roundtrip、     |
|              | 保存两种形态                           | flatten_contract）                 |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 非张量入参 ValueError（定义异常路径）  | 已覆盖（non_tensor_raises）        |
| 传参与不传参 | save_for_backward 已调用 vs 未调用     | 已覆盖（requires_save_for_        |
|              |                                        | backward_first vs 各保存用例）     |
| 等价类/边界  | 扁平保存与嵌套保存等价类               | 已覆盖（flat 与 nested 两用例）    |
| 正常传参     | self.to_save 为引擎消费的扁平张量元组  | 已覆盖（flatten_contract assertIs  |
|              | （对象恒等）                           | 逐元素对照）                       |
| 异常传参     | 未调用 save_for_backward 时属性缺失    | 已覆盖（requires_save_for_        |
|              | （AttributeError，定义行为）           | backward_first）                   |
| 混合设备类型 | 接口为对象展平/还原，与设备无关        | 不适用                             |

未覆盖项及原因：
- 未覆盖：saved_tensors 的 C++ 还原路径（engine 端到端保存->访问）——legacy
  NestedIOFunction 的引擎入口 _do_forward/_do_backward 在 v2.15.0 已从
  torch/csrc/autograd/python_function.cpp 移除，裸实例上 C++ saved_variables
  恒为空（unpack_saved_variables 返回空元组），嵌套还原无法在该实例上构造；
  该限制作为版本差异登记，本文件覆盖 Python 层可证伪契约。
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
class TestNestedIOFunctionSavedTensors(TestCase):
    """save_for_backward flattening contract and saved_tensors property
    structure of NestedIOFunction."""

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

    def test_property_structure(self):
        """NestedIOFunction overrides saved_tensors as a property (it shadows
        the C++ base property to add unflattening)."""
        fn = torch.autograd.function
        prop = fn.NestedIOFunction.__dict__["saved_tensors"]
        self.assertIsInstance(prop, property)
        self.assertIsNot(prop, fn.FunctionCtx.__dict__.get("saved_tensors"))

    def test_save_for_backward_flattens_nested(self):
        """save_for_backward flattens nested inputs into self.to_save (the
        flat tuple the engine consumes) and records the original nested
        structure in self._to_save_nested."""
        fn = self._new_fn()
        x = torch.randn(3)
        y = torch.randn(2)
        nested = (x, (y, None))
        fn.save_for_backward(*nested)
        self.assertEqual(len(fn.to_save), 2)
        self.assertIs(fn.to_save[0], x)
        self.assertIs(fn.to_save[1], y)
        self.assertEqual(len(fn._to_save_nested), 2)
        self.assertIs(fn._to_save_nested[0], x)
        self.assertIsInstance(fn._to_save_nested[1], tuple)
        self.assertIs(fn._to_save_nested[1][0], y)
        self.assertIsNone(fn._to_save_nested[1][1])

    def test_flat_save_keeps_flat(self):
        """Boundary: flat tensor arguments keep a flat to_save and flat
        _to_save_nested (object identity preserved element-wise)."""
        fn = self._new_fn()
        x = torch.randn(3)
        y = torch.randn(2)
        fn.save_for_backward(x, y)
        self.assertEqual(len(fn.to_save), 2)
        self.assertIs(fn.to_save[0], x)
        self.assertIs(fn.to_save[1], y)
        self.assertEqual(len(fn._to_save_nested), 2)
        self.assertIs(fn._to_save_nested[0], x)
        self.assertIs(fn._to_save_nested[1], y)

    def test_empty_save_roundtrip(self):
        """Boundary: an empty save leaves to_save empty and the property
        returns an empty tuple (C++ side has no saved variables on a bare
        instance, and an empty proto unflattens to an empty tuple)."""
        fn = self._new_fn()
        fn.save_for_backward()
        self.assertEqual(fn.to_save, ())
        self.assertEqual(fn.saved_tensors, ())

    def test_requires_save_for_backward_first(self):
        """Accessing saved_tensors without a prior save_for_backward raises
        AttributeError: the unflattening depends on _to_save_nested being
        recorded (defined behavior on a bare instance)."""
        fn = self._new_fn()
        with self.assertRaises(AttributeError):
            fn.saved_tensors

    def test_non_tensor_raises(self):
        """save_for_backward only accepts tensors (or None) through the same
        auto-nesting filter: other types raise ValueError."""
        fn = self._new_fn()
        with self.assertRaises(ValueError):
            fn.save_for_backward(1)


if __name__ == "__main__":
    run_tests()
