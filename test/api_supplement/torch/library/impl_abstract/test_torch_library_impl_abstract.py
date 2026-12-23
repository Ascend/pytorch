# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.impl_abstract 接口功能正确性
API 名称：torch.library.impl_abstract
API 签名：impl_abstract(qualname, func=None, *, lib=None, _stacklevel=1)
         （v2.15.0 library.py:973-984；已弃用别名，委托
         register_fake 并抛 FutureWarning）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | func=None 时返回装饰器（非空可调用）   | 已覆盖（decorator_form_warns）     |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | qualname 为 str、func 为可调用对象     | 已覆盖（function_form_warns）      |
| 传参与不传参 | func 省略=装饰器形态；直传=函数形态    | 已覆盖（decorator_*、function_*）  |
| 等价类 | FakeTensorMode 对照；scoped 退出后 op 不可达 | 已覆盖 |
| 正常传参     | fake impl 注册后 meta 调用形状正确     | 已覆盖（function_form_warns）      |
| 异常传参 | 弃用 FutureWarning 必发；未知 qualname 抛 RuntimeError | 已覆盖 |
| 混合设备类型 | fake impl 只描述元信息             | 不适用（CPU fake 即可验证）        |

未覆盖项及原因：
- 未覆盖：_stacklevel 私有参数对告警定位的影响——属调试辅助细节，
  不影响注册契约，不做伪对照。

注意：impl_abstract 与 register_fake 等价注册，注册随 _scoped_library
退出自动还原；本文件统一传 lib= 挂到被测 Library 保证注销闭环。
torch_npu 的 TestCase 重写了 assertWarns（签名不同），弃用告警一律用
标准 warnings.catch_warnings(record=True) 捕获校验。torch 2.15 下
FakeTensorMode 输出可能是 C++ fake（is_meta 可能为 False），断言用
is_fake 谓词兜底。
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

NS = "supp_ia_ut"


def _assert_fake_or_meta(testcase, tensor):
    """Assert the tensor is fake (Python or C++ fake) or a meta tensor.

    torch 2.15 may back FakeTensorMode outputs with C++ fakes whose
    ``is_meta`` is False, so query the dedicated predicate first.
    """
    from torch._subclasses.fake_tensor import is_fake

    testcase.assertTrue(is_fake(tensor) or tensor.is_meta)


def _assert_future_warning(testcase, call, *args, **kwargs):
    """Run call() and require a FutureWarning whose message mentions the
    rename (torch_npu TestCase rewrites assertWarns, so use stdlib hooks)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ret = call(*args, **kwargs)
    matches = [
        w
        for w in caught
        if issubclass(w.category, FutureWarning) and "renamed" in str(w.message)
    ]
    testcase.assertTrue(
        matches, f"expected a FutureWarning about renaming, got {caught}"
    )
    return ret


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryImplAbstract(TestCase):
    """Test cases for torch.library.impl_abstract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_function_form_warns_and_registers(self):
        """The direct-call form emits FutureWarning and registers the fake."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            lib.impl("double_it", lambda x: x * 2, "CPU")
            _assert_future_warning(
                self,
                torch.library.impl_abstract,
                NS + "::double_it",
                lambda x: torch.empty_like(x),
                lib=lib,
            )
            with FakeTensorMode():
                out = torch.ops.supp_ia_ut.double_it(torch.randn(3))
            _assert_fake_or_meta(self, out)
            self.assertEqual(out.shape, (3,))

    def test_decorator_form_warns(self):
        """The decorator form (func omitted) also warns and registers."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("triple_it(Tensor x) -> Tensor")
            lib.impl("triple_it", lambda x: x * 3, "CPU")

            def register():
                @torch.library.impl_abstract(NS + "::triple_it", lib=lib)
                def fake_triple(x):
                    return torch.empty_like(x)

                return fake_triple

            fake_triple = _assert_future_warning(self, register)

            self.assertEqual(fake_triple(torch.randn(2)).shape, (2,))
            with FakeTensorMode():
                out = torch.ops.supp_ia_ut.triple_it(torch.randn(2))
            self.assertEqual(out.shape, (2,))

    def test_equivalent_to_register_fake_contract(self):
        """impl_abstract registration routes fake calls while eager uses the
        real kernel (the alias must not change the op's behavior)."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("old_name(Tensor x) -> Tensor")
            lib.impl("old_name", lambda x: x * 2, "CPU")
            _assert_future_warning(
                self,
                torch.library.impl_abstract,
                NS + "::old_name",
                lambda x: torch.empty_like(x),
                lib=lib,
            )
            x = torch.randn(3)
            with FakeTensorMode():
                out = torch.ops.supp_ia_ut.old_name(torch.randn(3))
            self.assertEqual(out.shape, (3,))
            # Outside fake mode the real CPU kernel is used, not the fake.
            torch.testing.assert_close(torch.ops.supp_ia_ut.old_name(x), x * 2)

    def test_scoped_unregistration_after_lib_exit(self):
        """After the scoped library exits, the op packet no longer resolves."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("quad_it(Tensor x) -> Tensor")
            lib.impl("quad_it", lambda x: x * 4, "CPU")
            _assert_future_warning(
                self, torch.library.impl_abstract, NS + "::quad_it",
                lambda x: torch.empty_like(x), lib=lib,
            )
            with FakeTensorMode():
                out = torch.ops.supp_ia_ut.quad_it(torch.randn(2))
            self.assertEqual(out.shape, (2,))
        with self.assertRaises((AttributeError, RuntimeError)):
            torch.ops.supp_ia_ut.quad_it(torch.randn(2))

    def test_unknown_qualname_raises(self):
        """Registering a fake for an undefined op must raise RuntimeError."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            with self.assertRaises(RuntimeError):
                _assert_future_warning(
                    self, torch.library.impl_abstract, NS + "::missing_op",
                    lambda x: torch.empty_like(x), lib=lib,
                )


if __name__ == "__main__":
    run_tests()
