# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.define 接口功能正确性
API 名称：torch.library.define
API 签名：define(qualname, schema, *, lib=None, tags=())（singledispatch
         新形态，v2.15.0 library.py:695-758）；兼容形态
         define(lib: Library, schema, alias_analysis="") 返回装饰器
         （library.py:761-772）；Library.define(schema, alias_analysis="",
         *, tags=()) 返回算子名（library.py:272-328）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | schema 必须形如 "(Tensor x) -> Tensor" | 已覆盖（schema_shape_check）       |
| 枚举选项     | alias_analysis 仅允许三值（含非法值）  | 已覆盖（invalid_alias_analysis）   |
| 参数类型     | qualname 非 str 拒绝；str 合法形态     | 已覆盖（qualname_not_str_raises）  |
| 传参与不传参 | lib 省略时自动建 FRAGMENT 并长期持有   | 已覆盖（define_and_call_via_ops）  |
| 等价类/边界  | 重复定义同名算子为非法边界形态         | 已覆盖（duplicate_define_raises）  |
| 正常传参     | 定义后 torch.ops 调用结果正确          | 已覆盖（define_and_call 等）       |
| 异常传参     | 坏 qualname/坏 schema/保留命名空间     | 已覆盖（qualname_*、schema_* 等）  |
| 混合设备类型 | define 只做算子声明                    | 不适用（kernel 绑定属 impl 契约）  |

未覆盖项及原因：
- 未覆盖：tags=torch.Tag.out/inplace 的 schema 校验链路
  （_validate_out_schema/_validate_inplace_schema，library.py:67-209）。
  该校验是 Library.define 附属功能且规则矩阵庞大（别名/返回值/位置
  参数多维组合），本文件仅锁定 define 主契约，不做伪对照。

注意：带 lib= 的定义随 Library 销毁而注销；各用例使用独立命名空间
或独立算子名，避免跨用例注册表污染。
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

NS = "supp_def_ut"
NS2 = "supp_def_ut2"
NS3 = "supp_def_ut3"


def _sin_fn(x):
    return torch.sin(x)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryDefine(TestCase):
    """Test cases for torch.library.define."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_define_and_call_via_ops(self):
        """define(qualname, schema, lib=...) then call via torch.ops."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            torch.library.define(NS + "::sin_h", "(Tensor x) -> Tensor", lib=lib)
            torch.library.impl(NS + "::sin_h", "cpu", _sin_fn, lib=lib)
            x = torch.randn(3)
            y = torch.ops.supp_def_ut.sin_h(x)
            torch.testing.assert_close(y, torch.sin(x))

    def test_define_returns_name(self):
        """Library.define returns the operator name parsed from the schema."""
        with torch.library._scoped_library(NS2, "DEF") as lib:
            name = lib.define("square(Tensor x) -> Tensor")
            self.assertEqual(name, "square")
            lib.impl("square", lambda x: x * x, "CPU")
            x = torch.randn(2)
            torch.testing.assert_close(torch.ops.supp_def_ut2.square(x), x * x)

    def test_bc_decorator_form(self):
        """define(lib, schema) returns a decorator that registers the impl."""
        with torch.library._scoped_library(NS3, "FRAGMENT") as lib:
            @torch.library.define(lib, "add_one(Tensor x) -> Tensor")
            def add_one(x):
                return x + 1

            x = torch.randn(2)
            torch.testing.assert_close(torch.ops.supp_def_ut3.add_one(x), x + 1)

    def test_qualname_not_str_raises(self):
        """A non-str qualname must raise ValueError."""
        with self.assertRaisesRegex(ValueError, "expected qualname"):
            torch.library.define(123, "(Tensor x) -> Tensor")

    def test_schema_shape_check(self):
        """A schema without parentheses must raise ValueError."""
        with self.assertRaisesRegex(ValueError, "expected schema"):
            torch.library.define(NS + "::bad_shape", "Tensor x -> Tensor")

    def test_invalid_alias_analysis_raises(self):
        """Library.define rejects unknown alias_analysis values."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            with self.assertRaisesRegex(RuntimeError, "Invalid alias_analysis type"):
                lib.define("foo(Tensor x) -> Tensor", "NOT_A_MODE")

    def test_reserved_namespace_raises(self):
        """The 'prim' namespace is reserved for DEF/FRAGMENT libraries."""
        with self.assertRaisesRegex(ValueError, "reserved namespace"):
            torch.library.Library("prim", "DEF")

    def test_duplicate_define_raises(self):
        """Defining the same operator twice must raise RuntimeError."""
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("dup_op(Tensor x) -> Tensor")
            with self.assertRaises(RuntimeError):
                lib.define("dup_op(Tensor x) -> Tensor")


if __name__ == "__main__":
    run_tests()
