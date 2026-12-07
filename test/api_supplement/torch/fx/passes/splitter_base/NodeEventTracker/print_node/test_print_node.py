# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.splitter_base.NodeEventTracker.print_node 接口功能正确性
API 名称：torch.fx.passes.splitter_base.NodeEventTracker.print_node
API 签名：NodeEventTracker.print_node(self, node_name, recursive=False, tab='', writer=None) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的无依赖事件、空 tracker 或未知节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Node、事件描述和可选依赖节点 |
| 传参与不传参 | recursive、tab、writer 使用默认值或显式覆盖，检查递归事件输出 |
| 等价类/边界值 | 已覆盖：默认 writer 和未知节点无输出；实例默认 writer；writer 异常；显式 writer 覆盖 |
| 正常传参场景 | 已覆盖：递归依赖、非递归输出及缩进 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.passes.splitter_base import NodeEventTracker
import contextlib
import io


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _nodes(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        negative = graph.call_function(torch.neg, (source,))
        return source, negative

    def test_default_print_does_not_recurse(self):
        source, negative = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")
        tracker.add(negative, "consume", source)
        lines = []
        tracker.print_node(negative.name, tab="--", writer=lines.append)
        self.assertEqual(lines, [f"--{negative.name}: consume {source.name}"])

    def test_recursive_print_includes_dependency(self):
        source, negative = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")
        tracker.add(negative, "consume", source)
        lines = []
        tracker.print_node(negative.name, recursive=True, tab="--", writer=lines.append)
        self.assertEqual(lines, [f"--{negative.name}: consume {source.name}",
                                 f"| --{source.name}: origin #"])

    def test_default_writer_prints_event_to_stdout(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            tracker.print_node(source.name)
        self.assertEqual(output.getvalue(), f"{source.name}: origin #\n")

    def test_unknown_node_produces_no_event_lines(self):
        tracker = NodeEventTracker(0, "unused")
        lines = []
        tracker.print_node("missing", writer=lines.append)
        self.assertEqual(lines, [])

    def test_configured_default_writer_is_used_without_an_explicit_writer(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")
        lines = []
        tracker.writer = lines.append
        tracker.print_node(source.name)
        self.assertTrue(any(f"{source.name}: origin #" in line for line in lines))

    def test_writer_failure_is_visible_without_removing_events(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")

        def fail(line):
            raise ValueError("event writer")
        tracker.writer = fail
        with self.assertRaisesRegex(ValueError, "event writer"):
            tracker.print_node(source.name)
        self.assertEqual(len(tracker.events), 1)

    def test_explicit_writer_overrides_the_configured_default(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")

        def fail(line):
            raise ValueError("default writer must not run")
        tracker.writer = fail
        lines = []
        tracker.print_node(source.name, writer=lines.append)

        self.assertEqual(lines, [f"{source.name}: origin #"])


if __name__ == "__main__":
    run_tests()
