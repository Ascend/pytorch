# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.Library.register_symm_mem_args 接口功能正确性
API 名称：torch.library.Library.register_symm_mem_args
API 签名：register_symm_mem_args(self, op_name, arg_names)
         （v2.15.0 library.py:518-549；注册到
         torch._library.simple_registry 的 SymmMemArgsHolder，见
         simple_registry.py:97-139）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | arg_names 空列表即非法形态             | 已覆盖（empty_arg_names_raises）   |
| 枚举选项     | op_name 接受 str / OpOverload 两种形态 | 已覆盖（accepts_op_overload）      |
| 参数类型     | op_name 非 str/OpOverload 报错         | 已覆盖（rejects_bad_op_name_type） |
| 传参与不传参 | op_name/arg_names 均必传               | 已覆盖（empty_arg_names_raises）   |
| 等价类/边界  | 注册/注销前后 is_registered 翻转       | 已覆盖（register_and_query 等）    |
| 正常传参     | 注册后 get()/is_symm_mem_arg 可查询    | 已覆盖（register_and_query）       |
| 异常传参     | 空 arg_names 与坏 op_name 两类契约     | 已覆盖（empty_*、rejects_bad_*）   |
| 混合设备类型 | 对称内存分配需多卡通信后端         | 不适用（注册契约设备无关）      |
|              | 与设备无关，见未覆盖项                 |                                    |

未覆盖项及原因：
- 未覆盖：Inductor 编译期用注册的 arg_names 做 P2P 对称内存分配的
  端到端行为。需要多卡 NVLink 通信环境与 torch.compile 全链路，无法
  在单进程契约测试中伪造，不做伪对照（源码 docstring 亦标注示例为
  不可直接运行）。

注意：torch 2.15 的 register_symm_mem_args 返回 None（不返回句柄），
清理由 Library 持有的内部 RegistrationHandle 驱动，随 Library 销毁
（_scoped_library / _destroy）自动注销。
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

NS = "supp_sma_ut"


def _holder(qualname):
    from torch._library.simple_registry import singleton

    return singleton.find(qualname).symm_mem_args


def _double_it(x):
    return x * 2


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryRegisterSymmMemArgs(TestCase):
    """Test cases for torch.library.Library.register_symm_mem_args."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_register_and_query(self):
        """Registration records arg names queryable through the registry."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            lib.impl("double_it", _double_it, "CPU")
            self.assertFalse(_holder(NS + "::double_it").is_registered())
            lib.register_symm_mem_args("double_it", ["x"])
            holder = _holder(NS + "::double_it")
            self.assertTrue(holder.is_registered())
            self.assertEqual(set(holder.get()), {"x"})
            self.assertTrue(holder.is_symm_mem_arg("x"))
            self.assertFalse(holder.is_symm_mem_arg("y"))

    def test_accepts_op_overload(self):
        """An OpOverload is resolved to its qualified name."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            lib.impl("double_it", _double_it, "CPU")
            op = torch.ops.supp_sma_ut.double_it.default
            lib.register_symm_mem_args(op, ["x"])
            self.assertTrue(_holder(NS + "::double_it").is_registered())

    def test_handle_destroy_unregisters(self):
        """register_symm_mem_args returns None in torch 2.15 (no public
        handle); cleanup is driven by the Library's internal registration
        handles and fires on Library destruction."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            self.assertIsNone(lib.register_symm_mem_args("double_it", ["x"]))
            holder = _holder(NS + "::double_it")
            self.assertTrue(holder.is_registered())
            lib._destroy()
            self.assertFalse(holder.is_registered())

    def test_library_destroy_unregisters(self):
        """Destroying the Library cleans up its registrations."""
        lib = torch.library.Library(NS, "FRAGMENT")
        lib.define("double_it(Tensor x) -> Tensor")
        lib.register_symm_mem_args("double_it", ["x"])
        self.assertTrue(_holder(NS + "::double_it").is_registered())
        lib._destroy()
        self.assertFalse(_holder(NS + "::double_it").is_registered())

    def test_empty_arg_names_raises(self):
        """An empty arg_names list must raise ValueError."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            with self.assertRaisesRegex(ValueError, "empty arg_names"):
                lib.register_symm_mem_args("double_it", [])
            self.assertFalse(_holder(NS + "::double_it").is_registered())

    def test_rejects_bad_op_name_type(self):
        """op_name other than str/OpOverload must raise RuntimeError."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            with self.assertRaisesRegex(RuntimeError, "either a name or an OpOverload"):
                lib.register_symm_mem_args(123, ["x"])


if __name__ == "__main__":
    run_tests()
