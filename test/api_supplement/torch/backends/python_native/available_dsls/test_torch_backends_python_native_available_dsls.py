# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.python_native.available_dsls 接口功能正确性
API 名称：torch.backends.python_native.available_dsls
API 签名：PythonNativeModule.available_dsls: property -> list[str]
          （torch/backends/python_native/__init__.py:219，委托
            torch._native.dsl_registry.dsl_registry.list_available_dsls()）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无运行时可用时结果为空 list（可判定空态）     | 已覆盖（returns_list_of_str）                   |
| 枚举选项     | 本属性无枚举入参                              | 不适用                                          |
| 参数类型     | 属性读取返回 list[str]                        | 已覆盖（returns_list_of_str）                   |
| 传参与不传参 | 属性形态，无入参                              | 已覆盖（各用例）                                |
| 等价类/边界  | available_dsls 是 all_dsls 的子集（边界关系） | 已覆盖（subset_of_all_dsls）                    |
| 正常传参     | 无参属性读取返回稳定结果                      | 已覆盖（repeat_reads_consistent）               |
| 异常传参     | 无异常路径（属性无入参不触发参数校验）        | 不适用                                          |
| 混合设备类型 | 注册表查询，与设备无关                        | 不适用                                          |

未覆盖项及原因：
- 未覆盖：具体可用 DSL 名称集合。集合内容取决于构建与运行时环境，无法
  在异构后端静态判定，因此仅断言类型、子集关系与控制器可用性一致性，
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
class TestPythonNativeAvailableDsls(TestCase):
    """Test cases for torch.backends.python_native.available_dsls."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_dsl_registry(self):
        """Guard: the DSL registry ships with builds that register DSLs."""
        try:
            from torch._native.dsl_registry import dsl_registry  # noqa: F401
        except ImportError:
            self.skipTest("torch._native.dsl_registry is not available on this backend")
        if not hasattr(torch.backends.python_native, "available_dsls"):
            self.skipTest("torch.backends.python_native.available_dsls is not available on this "
                          "backend")

    def test_returns_list_of_str(self):
        """available_dsls returns a list whose entries are all strings."""
        self._require_dsl_registry()
        dsls = torch.backends.python_native.available_dsls
        self.assertIsInstance(dsls, list)
        for name in dsls:
            self.assertIsInstance(name, str)

    def test_subset_of_all_dsls(self):
        """Every available DSL must also appear in all_dsls."""
        self._require_dsl_registry()
        available = torch.backends.python_native.available_dsls
        registered = torch.backends.python_native.all_dsls
        self.assertTrue(set(available).issubset(set(registered)))

    def test_controllers_report_available(self):
        """Each listed DSL's controller must report available == True."""
        self._require_dsl_registry()
        for name in torch.backends.python_native.available_dsls:
            controller = getattr(torch.backends.python_native, name)
            self.assertIs(controller.available, True)

    def test_matches_registry(self):
        """The property must mirror dsl_registry.list_available_dsls()."""
        self._require_dsl_registry()
        from torch._native.dsl_registry import dsl_registry
        self.assertEqual(list(torch.backends.python_native.available_dsls),
                         list(dsl_registry.list_available_dsls()))

    def test_repeat_reads_consistent(self):
        """Repeated reads return the same available set."""
        self._require_dsl_registry()
        first = list(torch.backends.python_native.available_dsls)
        second = list(torch.backends.python_native.available_dsls)
        self.assertEqual(first, second)


if __name__ == "__main__":
    run_tests()
