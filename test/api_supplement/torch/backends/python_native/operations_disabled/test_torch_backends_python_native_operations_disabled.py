# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.python_native.operations_disabled 接口功能正确性
API 名称：torch.backends.python_native.operations_disabled
API 签名：operations_disabled(*op_symbols: str) -> 上下文管理器
          （torch/backends/python_native/__init__.py:318；进入时 disable_operations，
            退出时仅重新启用「进入前未禁用」的符号并还原禁用集合）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 未注册符号进入后处于禁用态（非空禁用集合）    | 已覆盖（disables_inside_and_restores）          |
| 枚举选项     | 本接口无枚举入参                              | 不适用                                          |
| 参数类型     | op_symbols 为 str 可变参数                    | 已覆盖（disables_inside_and_restores）          |
| 传参与不传参 | 传入符号禁用 vs 退出还原两种状态              | 已覆盖（disables_inside_and_restores）          |
| 等价类 | 嵌套进入还原；disable→enable→disable 循环对称 | 已覆盖 |
| 正常传参     | with 内禁用、退出后禁用集合还原               | 已覆盖（disables_inside_and_restores）          |
| 异常传参     | with 块内抛异常仍还原禁用集合                 | 已覆盖（exception_inside_still_restores）       |
| 混合设备类型 | 注册表全局状态，与设备无关                    | 不适用                                          |

未覆盖项及原因：
- 未覆盖：禁用后对应算子是否实际回退到 stock aten 实现。该行为依赖
  DSL 覆盖注册与算子执行，属下游算子行为而非本上下文管理器契约，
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

_OP = "ut_dummy_op_xyz"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPythonNativeOperationsDisabled(TestCase):
    """Test cases for torch.backends.python_native.operations_disabled."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.pn = torch.backends.python_native

    def _require_dsl_registry(self):
        """Guard: the DSL registry ships with builds that register DSLs."""
        try:
            from torch._native.registry import _filter_state  # noqa: F401
        except ImportError:
            self.skipTest("torch._native.registry is not available on this backend")
        if not hasattr(self.pn, "operations_disabled"):
            self.skipTest("torch.backends.python_native.operations_disabled is not available on "
                          "this backend")

    def test_disables_inside_and_restores(self):
        """Inside the block the symbol is disabled; after exit it is restored."""
        self._require_dsl_registry()
        self.assertIs(self.pn.is_operation_disabled(_OP), False)
        with self.pn.operations_disabled(_OP):
            self.assertIs(self.pn.is_operation_disabled(_OP), True)
        self.assertIs(self.pn.is_operation_disabled(_OP), False)

    def test_nested_context_restores(self):
        """Nested disables of the same symbol still fully restore on exit."""
        self._require_dsl_registry()
        with self.pn.operations_disabled(_OP):
            with self.pn.operations_disabled(_OP):
                self.assertIs(self.pn.is_operation_disabled(_OP), True)
            self.assertIs(self.pn.is_operation_disabled(_OP), True)
        self.assertIs(self.pn.is_operation_disabled(_OP), False)

    def test_exception_inside_still_restores(self):
        """An exception inside the block must not leak the disabled state."""
        self._require_dsl_registry()
        with self.assertRaises(RuntimeError):
            with self.pn.operations_disabled(_OP):
                raise RuntimeError("boom")
        self.assertIs(self.pn.is_operation_disabled(_OP), False)

    def test_multiple_symbols_restored(self):
        """All symbols passed in are disabled inside and restored after exit."""
        self._require_dsl_registry()
        op_a = "ut_dummy_op_a_xyz"
        op_b = "ut_dummy_op_b_xyz"
        try:
            with self.pn.operations_disabled(op_a, op_b):
                self.assertIs(self.pn.is_operation_disabled(op_a), True)
                self.assertIs(self.pn.is_operation_disabled(op_b), True)
            self.assertIs(self.pn.is_operation_disabled(op_a), False)
            self.assertIs(self.pn.is_operation_disabled(op_b), False)
        finally:
            self.pn.enable_operations(op_a, op_b)

    def test_disable_enable_cycle_is_symmetric(self):
        """A second disable block after enable_operations re-applies and
        restores the state symmetrically."""
        self._require_dsl_registry()
        op = "ut_dummy_op_c_xyz"
        try:
            with self.pn.operations_disabled(op):
                self.assertIs(self.pn.is_operation_disabled(op), True)
            self.pn.enable_operations(op)
            self.assertIs(self.pn.is_operation_disabled(op), False)
            with self.pn.operations_disabled(op):
                self.assertIs(self.pn.is_operation_disabled(op), True)
            self.assertIs(self.pn.is_operation_disabled(op), False)
        finally:
            self.pn.enable_operations(op)


if __name__ == "__main__":
    run_tests()
