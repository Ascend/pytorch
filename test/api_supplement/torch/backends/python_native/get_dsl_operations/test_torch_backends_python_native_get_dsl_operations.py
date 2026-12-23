# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.python_native.get_dsl_operations 接口功能正确性
API 名称：torch.backends.python_native.get_dsl_operations
API 签名：get_dsl_operations(dsl_name: str, lib_symbol: str = "aten") -> list[str]
          （torch/backends/python_native/__init__.py:232，委托
            torch._native.registry.get_dsl_operations；未知 DSL 返回空 list，不抛异常）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 未注册 DSL 返回空 list（空态可判定）          | 已覆盖（unknown_dsl_returns_empty_list）        |
| 枚举选项     | lib_symbol 命名空间取值（默认 aten）          | 已覆盖（lib_symbol_default_matches_aten）       |
| 参数类型     | dsl_name/lib_symbol 均 str；返回 list[str]    | 已覆盖（known_dsl_returns_sorted_list）         |
| 传参与不传参 | 缺省 lib_symbol vs 显式传 "aten"              | 已覆盖（lib_symbol_default_matches_aten）       |
| 等价类/边界  | 已知 DSL vs 未注册 DSL 两类                   | 已覆盖（known_dsl_*、unknown_dsl_*）            |
| 正常传参 | 已知 DSL 返回排序去重列表；每个注册 DSL 均满足 | 已覆盖 |
| 异常传参     | 无异常路径（未知 DSL 返回空列表而非抛错）     | 已覆盖（unknown_dsl_returns_empty_list）        |
| 混合设备类型 | 注册表查询，与设备无关                        | 不适用                                          |

未覆盖项及原因：
- 未覆盖：具体 op 符号集合内容。集合取决于构建时各 DSL 注册的算子，
  无法在异构后端静态判定，因此仅断言类型、排序与已知/未知分类契约，
  不做伪对照。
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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPythonNativeGetDslOperations(TestCase):
    """Test cases for torch.backends.python_native.get_dsl_operations."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_dsl_registry(self):
        """Guard: the DSL registry ships with builds that register DSLs."""
        try:
            from torch._native.registry import get_dsl_operations  # noqa: F401
        except ImportError:
            self.skipTest("torch._native.registry is not available on this backend")
        if not hasattr(torch.backends.python_native, "get_dsl_operations"):
            self.skipTest("torch.backends.python_native.get_dsl_operations is not available on "
                          "this backend")

    def test_known_dsl_returns_sorted_list(self):
        """For a registered DSL the result is a sorted list[str]."""
        self._require_dsl_registry()
        dsls = torch.backends.python_native.all_dsls
        if not dsls:
            self.skipTest("no DSL is registered on this backend")
        ops = torch.backends.python_native.get_dsl_operations(dsls[0])
        self.assertIsInstance(ops, list)
        for op in ops:
            self.assertIsInstance(op, str)
        self.assertEqual(ops, sorted(ops))

    def test_unknown_dsl_returns_empty_list(self):
        """An unregistered DSL name yields an empty list, not an error."""
        self._require_dsl_registry()
        ops = torch.backends.python_native.get_dsl_operations("ut_no_such_dsl_xyz")
        self.assertIsInstance(ops, list)
        self.assertEqual(ops, [])

    def test_lib_symbol_default_matches_aten(self):
        """Omitting lib_symbol must equal passing the default namespace 'aten'."""
        self._require_dsl_registry()
        dsls = torch.backends.python_native.all_dsls
        if not dsls:
            self.skipTest("no DSL is registered on this backend")
        import inspect
        fn = torch.backends.python_native.get_dsl_operations
        if len(inspect.signature(fn).parameters) < 2:
            self.skipTest("get_dsl_operations lib_symbol parameter requires "
                          "torch >= 2.14 (absent on this build)")
        default_ops = torch.backends.python_native.get_dsl_operations(dsls[0])
        explicit_ops = torch.backends.python_native.get_dsl_operations(dsls[0], "aten")
        self.assertEqual(default_ops, explicit_ops)

    def test_repeat_calls_consistent(self):
        """Repeated calls with the same DSL return the same operation list."""
        self._require_dsl_registry()
        dsls = torch.backends.python_native.all_dsls
        if not dsls:
            self.skipTest("no DSL is registered on this backend")
        self.assertEqual(torch.backends.python_native.get_dsl_operations(dsls[0]),
                         torch.backends.python_native.get_dsl_operations(dsls[0]))

    def test_operations_for_every_registered_dsl(self):
        """Every registered DSL returns a sorted, duplicate-free list[str]."""
        self._require_dsl_registry()
        dsls = torch.backends.python_native.all_dsls
        if not dsls:
            self.skipTest("no DSL is registered on this backend")
        for dsl in dsls:
            ops = torch.backends.python_native.get_dsl_operations(dsl)
            self.assertIsInstance(ops, list)
            self.assertEqual(ops, sorted(set(ops)))


if __name__ == "__main__":
    run_tests()
