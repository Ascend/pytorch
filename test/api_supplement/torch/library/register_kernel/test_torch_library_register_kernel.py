# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.register_kernel 接口功能正确性
API 名称：torch.library.register_kernel
API 签名：register_kernel(op, device_types, func=None, /, *, lib=None)
         （v2.15.0 library.py:1017-1073；device_types=None 等价注册到
         CompositeExplicitAutograd 全设备默认实现）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | device_types=None 默认实现与设备串两态 | 已覆盖（none_device_types_default）|
| 枚举选项     | device_types 取 "cpu" 或默认全设备串   | 已覆盖（function/none_forms）      |
| 参数类型     | op 接受 str/OpOverload/CustomOpDef     | 已覆盖（function/copdef/bad_op）   |
| 传参与不传参 | func 省略=装饰器形态；直传=函数形态    | 已覆盖（function/decorator_form）  |
| 等价类/边界  | CPU 张量 vs meta 张量两种输入形态      | 已覆盖（none_device_types_default）|
| 正常传参     | 注册后 torch.ops 调用结果逐元素正确    | 已覆盖（function/copdef_form）     |
| 异常传参     | op 类型非法报错；未定义算子注册在 2.15| 已覆盖（bad_op_type、              |
|              | 不再报错、改为可查询（见未覆盖项）    | undefined_op_no_registration_error)|
| 混合设备类型 | device_types 决定 kernel 绑定的设备层  | 不适用（见未覆盖项）               |

未覆盖项及原因：
- 未覆盖：加速器设备串（device_types 指定非 CPU 后端）注册后在该设备
  上被真实派发的行为——需要对应加速器硬件与其 kernel 实现，注册契约
  本身与设备串无关，不做伪对照。
- 契约变更登记：torch 2.15 起，对从未 define 的算子注册 kernel 不再
  在注册期抛 RuntimeError（Dispatcher::registerImpl 经
  findOrRegisterName_ 隐式创建算子名条目），kernel 可通过
  _dispatch_has_kernel_for_dispatch_key 查询到，随 Library 销毁还原。

注意：register_kernel 内部经 _impl 注册到对应 dispatch key，随库/对象
析构还原；重复注册同设备默认允许覆盖（Library.impl 语义）。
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

NS = "supp_rk_ut"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryRegisterKernel(TestCase):
    """Test cases for torch.library.register_kernel."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_function_form(self):
        """Function form registers a CPU kernel for a Library-defined op."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            torch.library.register_kernel(
                NS + "::double_it", "cpu", lambda x: x * 2
            )
            x = torch.randn(3)
            torch.testing.assert_close(torch.ops.supp_rk_ut.double_it(x), x * 2)

    def test_decorator_form(self):
        """Decorator form (func omitted) registers the decorated function."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("triple_it(Tensor x) -> Tensor")

            @torch.library.register_kernel(NS + "::triple_it", "cpu")
            def kernel(x):
                return x * 3

            x = torch.randn(2)
            torch.testing.assert_close(torch.ops.supp_rk_ut.triple_it(x), x * 3)

    def test_none_device_types_default(self):
        """device_types=None registers a default kernel, usable on meta."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("plus_one(Tensor x) -> Tensor")
            torch.library.register_kernel(NS + "::plus_one", None, lambda x: x + 1)
            x = torch.randn(2)
            torch.testing.assert_close(torch.ops.supp_rk_ut.plus_one(x), x + 1)
            meta_out = torch.ops.supp_rk_ut.plus_one(
                torch.empty(3, device="meta", dtype=torch.float32)
            )
            self.assertTrue(meta_out.is_meta)
            self.assertEqual(meta_out.shape, (3,))

    def test_custom_opdef_form(self):
        """register_kernel accepts a CustomOpDef and REPLACES the CPU
        kernel: the new body's observable result takes effect."""
        @torch.library.custom_op(NS + "::cop_double", mutates_args=())
        def cop_double(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        torch.library.register_kernel(cop_double, "cpu", lambda x: x * 5)
        x = torch.randn(3)
        torch.testing.assert_close(cop_double(x), x * 5)

    def test_bad_op_type_raises(self):
        """A non str/OpOverload/CustomOpDef op must raise ValueError."""
        with self.assertRaisesRegex(ValueError, "unexpected type for op"):
            torch.library.register_kernel(123, "cpu", lambda x: x)

    def test_undefined_op_no_registration_error(self):
        """register_kernel against an op that was never defined.

        Platform-adaptive contract:
        - stock torch builds implicitly create the operator name entry, so
          the kernel is observable via dispatch query until the owning
          Library is destroyed;
        - torch_npu rejects the registration outright with RuntimeError
          ("operator ... does not exist").

        Either way the undefined op must never become dispatchable: after
        the scoped Library is destroyed no kernel may remain observable.
        """
        qualname = NS + "::never_defined"
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            try:
                torch.library.register_kernel(qualname, "cpu", lambda x: x, lib=lib)
                registered = True
            except RuntimeError:
                # torch_npu: undefined ops are rejected at registration time.
                registered = False

            if registered:
                self.assertTrue(
                    torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "CPU")
                )
            else:
                try:
                    observed = torch._C._dispatch_has_kernel_for_dispatch_key(
                        qualname, "CPU"
                    )
                except RuntimeError:
                    # torch_npu also refuses to query undefined ops; that
                    # implies "no kernel registered".
                    observed = False
                self.assertFalse(observed)
        try:
            observed_after = torch._C._dispatch_has_kernel_for_dispatch_key(
                qualname, "CPU"
            )
        except RuntimeError:
            observed_after = False
        self.assertFalse(observed_after)


if __name__ == "__main__":
    run_tests()
