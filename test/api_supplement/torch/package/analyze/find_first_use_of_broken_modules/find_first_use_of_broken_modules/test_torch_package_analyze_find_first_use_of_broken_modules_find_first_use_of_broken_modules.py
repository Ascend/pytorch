# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.package.analyze.find_first_use_of_broken_modules.
         find_first_use_of_broken_modules 接口功能正确性
API 名称：torch.package.analyze.find_first_use_of_broken_modules.
         find_first_use_of_broken_modules
API 签名：find_first_use_of_broken_modules(exc: PackagingError)
         -> dict[str, list[str]]
         （源码 torch/package/analyze/find_first_use_of_broken_modules.py:9-36：
         对每个带 error 属性的 dependency_graph 节点返回其首次入图的
         依赖路径 dependency_graph.first_path(module_name)；非 PackagingError
         入参 raise AssertionError）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 无损坏模块 -> 空 dict；有损坏模块 -> 非空   | 已覆盖（no_broken_modules_returns_empty_dict、  |
|              | dict                                        | returns_first_dependency_path）                 |
| 枚举选项     | 错误原因取 PackagingErrorReason 枚举值      | 已覆盖（returns_first_dependency_path、         |
|              |                                             | multiple_broken_modules_each_get_path）         |
| 参数类型     | 入参必须为 PackagingError 实例；返回        | 已覆盖（non_packaging_error_raises_assertion）  |
|              | dict[str, list[str]]                        |                                                 |
| 传参与不传参 | 参数必传，缺参触发 TypeError                | 已覆盖（missing_argument_raises_type_error）    |
| 等价类/边界  | 单个损坏模块 / 多个损坏模块 / 首次路径与    | 已覆盖（returns_first_dependency_path、         |
|              | 后续路径区分                                | multiple_broken_modules_each_get_path）         |
| 正常传参     | 返回值恰为「模块名 -> 首次遇到它的依赖路径」| 已覆盖（returns_first_dependency_path、         |
|              |                                             | end_to_end_unmatched_module_packaging_error）   |
| 异常传参     | 非 PackagingError -> AssertionError         | 已覆盖（non_packaging_error_raises_assertion）  |
| 混合设备类型 | 依赖图分析与设备类型无关                    | 不适用                                          |

未覆盖项及原因：
- 未覆盖：dependency_graph 中 error_context 展示与 debug=True 输出路径，
  属于 PackagingError 的消息构造契约，不属于本函数。

注意：合成依赖图用例直接用 torch/package/_digraph.DiGraph 构造，结果
     完全可由源码逻辑推算；端到端用例在 tempfile.TemporaryDirectory 中
     intern 一个不存在的模块以真实触发 PackagingError，退出时自动清理。
     2.15 契约说明：intern 一个从未被任何打包对象依赖的模块名不会进
     依赖图，close() 不抛 PackagingError；仅被源码引用的缺失模块也会被
     _get_dependencies 的 _module_exists 检查丢弃（不进图）。因此
     「intern 缺失模块 + close」不能作为端到端触发路径，改用 NO_ACTION
     场景（与 package_exporter.py 的 add_dependency/
     _validate_dependency_graph 实现一致）。
"""
import importlib
import os
import sys
import tempfile
import unittest

import torch
from torch.package import PackageExporter, PackagingError
from torch.package._digraph import DiGraph
from torch.package.package_exporter import PackagingErrorReason
from torch.package.analyze.find_first_use_of_broken_modules import (
    find_first_use_of_broken_modules,
)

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


def _graph_with_broken_module():
    """a -> b -> m.n.o (broken), plus a second later encounter d -> m.n.o."""
    graph = DiGraph()
    graph.add_edge("a", "b")
    graph.add_edge("b", "m.n.o")
    graph.add_edge("d", "m.n.o")
    graph.add_node(
        "m.n.o", error=PackagingErrorReason.DEPENDENCY_RESOLUTION_FAILED
    )
    return graph


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFindFirstUseOfBrokenModules(TestCase):
    """Test cases for find_first_use_of_broken_modules."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_first_dependency_path(self):
        """The reported path is the first one that encountered the module."""
        exc = PackagingError(_graph_with_broken_module())
        uses = find_first_use_of_broken_modules(exc)
        self.assertIsInstance(uses, dict)
        self.assertEqual(list(uses.keys()), ["m.n.o"])
        # first_path follows insertion order: a -> b -> m.n.o (not via d).
        self.assertEqual(uses["m.n.o"], ["a", "b", "m.n.o"])

    def test_multiple_broken_modules_each_get_path(self):
        """Every broken module maps to its own first-encounter path."""
        graph = DiGraph()
        graph.add_edge("root", "x.y")
        graph.add_edge("root", "p.q")
        graph.add_node("x.y", error=PackagingErrorReason.NO_ACTION)
        graph.add_node("p.q", error=PackagingErrorReason.DENIED)
        exc = PackagingError(graph)
        uses = find_first_use_of_broken_modules(exc)
        self.assertEqual(set(uses.keys()), {"x.y", "p.q"})
        self.assertEqual(uses["x.y"], ["root", "x.y"])
        self.assertEqual(uses["p.q"], ["root", "p.q"])

    def test_no_broken_modules_returns_empty_dict(self):
        """A graph without error attributes yields an empty mapping."""
        graph = DiGraph()
        graph.add_edge("a", "b")
        exc = PackagingError(graph)
        uses = find_first_use_of_broken_modules(exc)
        self.assertEqual(uses, {})

    def test_non_packaging_error_raises_assertion(self):
        """Only PackagingError instances are accepted as input."""
        with self.assertRaises(AssertionError) as cm:
            find_first_use_of_broken_modules(ValueError("not a packaging error"))
        self.assertIn("must be a PackagingError", str(cm.exception))

    def test_missing_argument_raises_type_error(self):
        """The exc parameter is required."""
        with self.assertRaises(TypeError):
            find_first_use_of_broken_modules()

    def test_end_to_end_unmatched_module_packaging_error(self):
        """Packaging an object from a module with no action rule fails at close.

        In torch 2.15, intern() only registers a pattern: an interned module
        name that never appears as a packaged dependency never enters the
        dependency graph, and close() therefore raises nothing. The genuine
        end-to-end path to PackagingError is pickling an object whose class
        module matches no intern/extern pattern (and is not torch/stdlib), so
        add_dependency records a NO_ACTION error node and close() raises.
        """
        helper_module = "dep_helper_pkg_e2e"
        with tempfile.TemporaryDirectory() as tmpdir:
            helper_path = os.path.join(tmpdir, helper_module + ".py")
            with open(helper_path, "w", encoding="utf-8") as f:
                f.write("class Holder:\n    pass\n")
            sys.path.insert(0, tmpdir)
            sys.modules.pop(helper_module, None)
            try:
                helper = importlib.import_module(helper_module)
                exporter = PackageExporter(os.path.join(tmpdir, "out.pt"))
                with self.assertRaises(PackagingError) as cm:
                    exporter.save_pickle("test_pkg", "holder", helper.Holder())
                    exporter.close()
                uses = find_first_use_of_broken_modules(cm.exception)
            finally:
                sys.path.remove(tmpdir)
                sys.modules.pop(helper_module, None)
        self.assertIn(helper_module, uses)
        # The first-encounter path goes from the pickled resource to the module.
        self.assertEqual(
            uses[helper_module], ["<test_pkg.holder>", helper_module]
        )


if __name__ == "__main__":
    run_tests()
