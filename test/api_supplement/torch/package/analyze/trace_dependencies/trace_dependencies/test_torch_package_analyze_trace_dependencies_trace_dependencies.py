# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.package.analyze.trace_dependencies.trace_dependencies
         接口功能正确性
API 名称：torch.package.analyze.trace_dependencies.trace_dependencies
API 签名：trace_dependencies(callable: Callable[[Any], Any],
         inputs: Iterable[tuple[Any, ...]]) -> list[str]
         （源码 torch/package/analyze/trace_dependencies.py:10-59：
         通过 sys.setprofile 捕获执行期间每个 Python 调用帧所属模块的
         __module__，对所有输入的模块名取并集后以 list 返回）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | inputs 为空 -> 返回空 list；非空 -> 非空    | 已覆盖（empty_inputs_return_empty_list、        |
|              | 结果                                        | reports_imported_dependency_modules）           |
| 枚举选项     | 无枚举入参                                  | 不适用                                          |
| 参数类型     | callable 可调用对象；inputs 为二元组可迭代  | 已覆盖（union_over_input_dependent_branches、   |
|              | ；返回 list[str]                            | non_iterable_inputs_raise_type_error）          |
| 传参与不传参 | 两参数均为必传，缺一触发 TypeError          | 已覆盖（missing_arguments_raise_type_error）    |
| 等价类/边界  | 单输入 / 多输入取并集 / 分支依赖不同模块    | 已覆盖（reports_imported_dependency_modules、   |
|              |                                             | union_over_input_dependent_branches）           |
| 正常传参     | 追踪结果包含被调用方实际导入的依赖模块名    | 已覆盖（reports_imported_dependency_modules、   |
|              |                                             | reports_self_module_too）                       |
| 异常传参     | inputs 不可迭代 / callable 不可调用 ->      | 已覆盖（non_iterable_inputs_raise_type_error、  |
|              | TypeError                                   | non_callable_raises_type_error）                |
| 混合设备类型 | 追踪基于 sys.setprofile，与设备类型无关     | 不适用                                          |

未覆盖项及原因：
- 未覆盖：被追踪函数抛出异常时的行为。源码 try/finally 保证
  sys.setprofile(None) 一定恢复后异常向上传播；异常传播语义属于
  sys.setprofile 的通用契约，此处仅断言探针恢复（profiler_restored_...）。
- 未覆盖：lambda 等无 __module__ 依赖记录的特殊帧，源码对解析失败的帧
  直接跳过（不记录），无可稳定断言的名称输出。

注意：测试模块在 setUp 用 tempfile.TemporaryDirectory 构造最小 package
     （helper 依赖 + 主模块），经 importlib 动态导入后追踪，退出时自动
     清理；不依赖任何第三方包。
"""
import importlib.util
import os
import sys
import tempfile
import unittest

import torch
from torch.package.analyze.trace_dependencies import trace_dependencies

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
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


HELPER_A_SOURCE = (
    "def double(value):\n"
    "    return value * 2\n"
)

HELPER_B_SOURCE = (
    "def negate(value):\n"
    "    return -value\n"
)

MAIN_SOURCE = (
    "import trace_dep_helper_a\n"
    "import trace_dep_helper_b\n"
    "\n"
    "\n"
    "def pick(value):\n"
    "    if value > 0:\n"
    "        return trace_dep_helper_a.double(value)\n"
    "    return trace_dep_helper_b.negate(value)\n"
)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestTraceDependencies(TestCase):
    """Test cases for trace_dependencies with a minimal temp package."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tempdir.cleanup)
        # ORDER CONSTRAINT: the tempdir must be on sys.path BEFORE the modules
        # are written: _write_module executes the module body immediately, and
        # trace_dep_main does "import trace_dep_helper_a" at import time, which
        # needs the helpers to be importable from the tempdir already.
        sys.path.insert(0, self._tempdir.name)
        self.addCleanup(sys.path.remove, self._tempdir.name)
        self._write_module("trace_dep_helper_a", HELPER_A_SOURCE)
        self._write_module("trace_dep_helper_b", HELPER_B_SOURCE)
        self.main_module = self._write_module("trace_dep_main", MAIN_SOURCE)

    def _write_module(self, module_name, source):
        path = os.path.join(self._tempdir.name, module_name + ".py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_reports_imported_dependency_modules(self):
        """Trace result contains the modules actually used by the callable."""
        used = trace_dependencies(self.main_module.pick, [(1,), (2,)])
        self.assertIsInstance(used, list)
        self.assertTrue(all(isinstance(name, str) for name in used))
        self.assertIn("trace_dep_helper_a", used)
        self.assertIn("trace_dep_main", used)

    def test_union_over_input_dependent_branches(self):
        """Modules used for each input are union-ed into one result."""
        used = trace_dependencies(self.main_module.pick, [(1,), (-1,)])
        # Positive input uses helper_a, negative input uses helper_b.
        self.assertIn("trace_dep_helper_a", used)
        self.assertIn("trace_dep_helper_b", used)

    def test_single_input_reports_only_reachable_modules(self):
        """With one input, only the branch actually taken is reported."""
        used = trace_dependencies(self.main_module.pick, [(1,)])
        self.assertIn("trace_dep_helper_a", used)
        self.assertNotIn("trace_dep_helper_b", used)

    def test_empty_inputs_return_empty_list(self):
        """No inputs means the callable never runs: no module is recorded."""
        used = trace_dependencies(self.main_module.pick, [])
        self.assertEqual(used, [])

    def test_reports_self_module_too(self):
        """The module holding the traced callable itself is recorded."""
        used = trace_dependencies(self.main_module.pick, [(1,)])
        self.assertIn("trace_dep_main", used)

    def test_profiler_restored_after_call(self):
        """sys.setprofile probe is detached when tracing finishes."""
        self.assertIsNone(sys.getprofile())
        trace_dependencies(self.main_module.pick, [(1,)])
        self.assertIsNone(sys.getprofile())

    def test_non_iterable_inputs_raise_type_error(self):
        """inputs must be an iterable of tuples; an int is not."""
        with self.assertRaises(TypeError):
            trace_dependencies(self.main_module.pick, 123)

    def test_non_callable_raises_type_error(self):
        """callable must be callable; calling a non-callable raises."""
        with self.assertRaises(TypeError):
            trace_dependencies("not-callable", [(1,)])

    def test_missing_arguments_raise_type_error(self):
        """Both parameters are required; neither has a default."""
        with self.assertRaises(TypeError):
            trace_dependencies(self.main_module.pick)


if __name__ == "__main__":
    run_tests()
