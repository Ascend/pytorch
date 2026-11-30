# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.register_fake 接口功能正确性
API 名称：torch.library.register_fake
API 签名：register_fake(op, func=None, /, *, lib=None, _stacklevel=1,
         allow_override=True)（v2.15.0 library.py:1159-1280；func 省略
         为装饰器形态，返回值均为 func 本身）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 未注册 fake 时 FakeTensorMode 调用报错 | 已覆盖（without_fake_impl_errors） |
| 枚举选项     | op 接受 str/OpOverload 两种形态        | 已覆盖（accepts_op_overload）      |
| 参数类型     | func 可调用；注册后返回 func 本身      | 已覆盖（function/decorator_form）  |
| 传参与不传参 | func 省略=装饰器形态；直传=函数形态    | 已覆盖（function/decorator_form）  |
| 等价类/边界  | allow_override=True/False 重复注册对照 | 已覆盖（allow_override_false_raises）|
| 正常传参     | fake 输出的 shape/dtype 可被指认       | 已覆盖（function_form）            |
| 异常传参     | 重复注册禁覆盖触发 RuntimeError        | 已覆盖（allow_override_false_raises）|
| 混合设备类型 | fake impl 只描述元信息             | 不适用（CPU fake 即可验证）        |

未覆盖项及原因：
- 未覆盖：_stacklevel 私有参数与 C++ 算子 pystub 校验链路
  （_check_pystubs_once，仅影响 C++ 定义的算子）；Python 侧定义的
  算子不经过该路径，无法在 Python 算子用例中构造，不做伪对照。

注意：fake impl 注册在 Meta key 上，随 _scoped_library/对象析构还原。
本文件统一传 lib= 挂到被测 Library，保证注销闭环；fake 函数体只做
meta 推导（empty_like），不得触碰真实数据。torch 2.15 下
FakeTensorMode 输出可能是 C++ fake（is_meta 可能为 False），断言用
is_fake 谓词兜底。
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
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

NS = "supp_rf_ut"


def _make_lib_with_kernel():
    lib = torch.library.Library(NS, "FRAGMENT")
    lib.define("double_it(Tensor x) -> Tensor")
    lib.impl("double_it", lambda x: x * 2, "CPU")
    return lib


def _assert_fake_or_meta(testcase, tensor):
    """Assert the tensor is fake (Python or C++ fake) or a meta tensor.

    torch 2.15 may back FakeTensorMode outputs with C++ fakes whose
    ``is_meta`` is False, so query the dedicated predicate first.
    """
    from torch._subclasses.fake_tensor import is_fake

    testcase.assertTrue(is_fake(tensor) or tensor.is_meta)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryRegisterFake(TestCase):
    """Test cases for torch.library.register_fake."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_function_form(self):
        """Function form registers the fake and returns func unchanged."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        def fake_double(x):
            return torch.empty_like(x)

        lib = _make_lib_with_kernel()
        try:
            ret = torch.library.register_fake(
                NS + "::double_it", fake_double, lib=lib
            )
            self.assertIs(ret, fake_double)
            with FakeTensorMode():
                out = torch.ops.supp_rf_ut.double_it(torch.randn(3))
            _assert_fake_or_meta(self, out)
            self.assertEqual(out.shape, (3,))
            self.assertEqual(out.dtype, torch.float32)
        finally:
            lib._destroy()

    def test_decorator_form(self):
        """Decorator form registers the fake and returns the function."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        lib = _make_lib_with_kernel()
        try:
            @torch.library.register_fake(NS + "::double_it", lib=lib)
            def fake_double(x):
                return torch.empty_like(x)

            with FakeTensorMode():
                out = torch.ops.supp_rf_ut.double_it(torch.randn(2))
            self.assertEqual(out.shape, (2,))
        finally:
            lib._destroy()

    def test_accepts_op_overload(self):
        """An OpOverload can be passed instead of a qualname string."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        lib = _make_lib_with_kernel()
        try:
            op = torch.ops.supp_rf_ut.double_it.default
            torch.library.register_fake(op, lambda x: torch.empty_like(x), lib=lib)
            with FakeTensorMode():
                out = op(torch.randn(2))
            self.assertEqual(out.shape, (2,))
        finally:
            lib._destroy()

    def test_without_fake_impl_errors(self):
        """Calling an op without a fake impl under FakeTensorMode fails.

        The input must be created inside the mode so it is a FakeTensor:
        passing a real tensor instead trips the mode's non-fake-input
        validation (AssertionError) before the missing fake impl is
        detected.
        """
        from torch._subclasses.fake_tensor import FakeTensorMode

        lib = _make_lib_with_kernel()
        try:
            op = torch.ops.supp_rf_ut.double_it.default
            with self.assertRaises(RuntimeError):
                with FakeTensorMode():
                    op(torch.randn(3))
        finally:
            lib._destroy()

    def test_allow_override_false_raises_on_duplicate(self):
        """allow_override=False forbids replacing an existing fake impl."""
        lib = _make_lib_with_kernel()
        try:
            torch.library.register_fake(
                NS + "::double_it", lambda x: torch.empty_like(x), lib=lib
            )
            with self.assertRaisesRegex(RuntimeError, "already has a fake impl"):
                torch.library.register_fake(
                    NS + "::double_it",
                    lambda x: torch.empty_like(x),
                    lib=lib,
                    allow_override=False,
                )
        finally:
            lib._destroy()


if __name__ == "__main__":
    run_tests()
