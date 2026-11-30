# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.serialization.check_module_version_greater_or_equal
         接口功能正确性
API 名称：torch.serialization.check_module_version_greater_or_equal
API 签名：check_module_version_greater_or_equal(module, req_version_tuple,
         error_if_malformed=True) -> bool
         （源码 torch/serialization.py:490-534：按 req_version_tuple 的长度
         与字段类型逐段解析 module.__version__，比较
         module_version >= req_version_tuple；解析失败时按
         error_if_malformed 决定 raise RuntimeError 或告警并返回 True）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | module.__version__ 为空串属畸形版本路径     | 已覆盖（malformed_version_raises_runtime_error）|
| 枚举选项     | error_if_malformed True/False 两种分支      | 已覆盖（malformed_version_raises_runtime_error、|
|              |                                             | malformed_version_warns_and_assumes_met）       |
| 参数类型     | module 带 __version__；req_version_tuple 为 | 已覆盖（equal_version_satisfies 及各用例）      |
|              | 元组；返回 bool                             |                                                 |
| 传参与不传参 | 前两参必传；error_if_malformed 有默认 True  | 已覆盖（missing_arguments_raise_type_error、    |
|              |                                             | malformed_version_raises_runtime_error）        |
| 等价类/边界  | 相等 / 更大 / 更小 / 部分元组 / 字段数不足  | 已覆盖（equal/greater/less、partial_tuple_...、 |
|              | 边界                                        | shorter_version_than_tuple_is_malformed）       |
| 正常传参     | 正常版本串的三种比较结论各自成例            | 已覆盖（equal/greater/less_version_...）        |
| 异常传参     | 畸形版本 -> RuntimeError / 告警+True；缺参  | 已覆盖（malformed_...、missing_arguments_...）  |
|              | -> TypeError                                |                                                 |
| 混合设备类型 | 版本比较与设备类型无关                      | 不适用                                          |

未覆盖项及原因：
- 未覆盖：req_version_tuple 为字符串字段时的类型转换路径
  （type(req_field)(version_strs[idx]) 对 str 请求字段按 str 解析）。
  上游调用均使用 int 元组，字符串元组属未文档化用法，不做伪断言。

注意：本接口为纯 Python 契约，使用 types.ModuleType 构造带受控
     __version__ 的假模块，不依赖任何第三方包，无需加速器设备。
"""
import os
import types
import unittest
import warnings

import torch
from torch.serialization import check_module_version_greater_or_equal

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
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


def _fake_module(version):
    """Build a module object with a controlled __version__ string."""
    module = types.ModuleType("fake_module_under_test")
    module.__version__ = version
    return module


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCheckModuleVersionGreaterOrEqual(TestCase):
    """Test cases for torch.serialization.check_module_version_greater_or_equal."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_equal_version_satisfies(self):
        """module_version == req_version_tuple -> requirement is met."""
        module = _fake_module("1.4.0")
        self.assertIs(
            check_module_version_greater_or_equal(module, (1, 4, 0)), True
        )

    def test_greater_version_satisfies(self):
        """module_version > req_version_tuple -> requirement is met."""
        module = _fake_module("1.5.2")
        self.assertIs(
            check_module_version_greater_or_equal(module, (1, 4, 0)), True
        )

    def test_less_version_does_not_satisfy(self):
        """module_version < req_version_tuple -> requirement is not met."""
        module = _fake_module("1.3.9")
        self.assertIs(
            check_module_version_greater_or_equal(module, (1, 4, 0)), False
        )

    def test_partial_tuple_compares_prefix_only(self):
        """A shorter requirement tuple compares only its leading fields."""
        module = _fake_module("1.4.2")
        self.assertIs(
            check_module_version_greater_or_equal(module, (1, 4)), True
        )
        module_older = _fake_module("1.4.2")
        self.assertIs(
            check_module_version_greater_or_equal(module_older, (1, 5)), False
        )

    def test_shorter_version_than_tuple_is_malformed(self):
        """Version '1.4' against (1, 4, 0): missing field is malformed."""
        module = _fake_module("1.4")
        with self.assertRaises(RuntimeError) as cm:
            check_module_version_greater_or_equal(module, (1, 4, 0))
        self.assertIn("malformed", str(cm.exception))
        self.assertIn("fake_module_under_test", str(cm.exception))

    def test_malformed_version_raises_runtime_error(self):
        """error_if_malformed=True (default): malformed -> RuntimeError."""
        module = _fake_module("not-a-number")
        with self.assertRaises(RuntimeError):
            check_module_version_greater_or_equal(module, (1, 4, 0))

    def test_malformed_version_warns_and_assumes_met(self):
        """error_if_malformed=False: warn, then assume requirement met."""
        # torch_npu's TestCase overrides assertWarns with a different,
        # non-context-manager signature, so the stdlib warnings API is used.
        module = _fake_module("1.x.y")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = check_module_version_greater_or_equal(
                module, (1, 4, 0), error_if_malformed=False
            )
        self.assertIs(result, True)
        self.assertTrue(caught)
        self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
        self.assertIn("malformed", str(caught[0].message))
        self.assertIn("assuming that requirement is met", str(caught[0].message))

    def test_empty_version_string_is_malformed(self):
        """An empty __version__ string cannot satisfy any tuple."""
        module = _fake_module("")
        with self.assertRaises(RuntimeError):
            check_module_version_greater_or_equal(module, (1, 4, 0))

    def test_missing_arguments_raise_type_error(self):
        """Both module and req_version_tuple are required."""
        module = _fake_module("1.4.0")
        with self.assertRaises(TypeError):
            check_module_version_greater_or_equal(module)
        with self.assertRaises(TypeError):
            check_module_version_greater_or_equal()


if __name__ == "__main__":
    run_tests()
