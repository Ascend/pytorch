# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.splitter_base.NodeEventTracker.dump 接口功能正确性
API 名称：torch.fx.passes.splitter_base.NodeEventTracker.dump
API 签名：NodeEventTracker.dump(self) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：mode 0/1/2/3 和单/多事件节点；无重复事件；多个显式节点；文件系统异常 |
| 正常传参场景 | 已覆盖：不落文件、全量文件及选定节点递归文件 |
| 异常传参场景 | 已覆盖：FileNotFoundError；各异常的触发条件见测试方法 |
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

from pathlib import Path
import tempfile
from unittest import mock
from torch.fx.passes.splitter_base import (
    ALL_SUFFIX, NODES_SUFFIX, ENV_FX_NET_ACC_SPLITTER_TRACKER_TRACKED_NODES,
)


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


    def test_disabled_tracking_writes_no_file(self):
        source, negative = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-dump-") as folder:
            prefix = str(Path(folder) / "events")
            tracker = NodeEventTracker(0, prefix)
            tracker.add(source, "origin")
            tracker.add(negative, "consume", source)
            tracker.dump()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_all_events_mode_writes_the_ordered_sequence(self):
        source, negative = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-dump-") as folder:
            prefix = str(Path(folder) / "events")
            tracker = NodeEventTracker(1, prefix)
            tracker.add(source, "origin")
            tracker.add(negative, "consume", source)
            tracker.dump()
            expected = (f"Node: {source.name}:\n  {source.name}: origin #\n"
                        f"Node: {negative.name}:\n  {negative.name}: consume {source.name}\n")
            self.assertEqual(Path(prefix + ALL_SUFFIX).read_text(), expected)
            self.assertFalse(Path(prefix + NODES_SUFFIX).exists())

    def test_explicit_selection_logs_only_the_requested_node(self):
        source, negative = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-dump-") as folder:
            prefix = str(Path(folder) / "events")
            tracker = NodeEventTracker(2, prefix)
            tracker.add(source, "origin")
            tracker.add(negative, "consume", source)
            tracker.add(negative, "revisit")
            with mock.patch.dict(os.environ, {ENV_FX_NET_ACC_SPLITTER_TRACKER_TRACKED_NODES: source.name}):
                tracker.dump()
            selected = Path(prefix + NODES_SUFFIX).read_text()
            self.assertIn(f"===== Tracking node {source.name} =====", selected)
            self.assertIn(f"|-{source.name}: origin #", selected)
            self.assertNotIn(f"===== Tracking node {negative.name} =====", selected)

    def test_repeated_events_select_their_node_and_dependencies(self):
        source, negative = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-dump-") as folder:
            prefix = str(Path(folder) / "events")
            tracker = NodeEventTracker(3, prefix)
            tracker.add(source, "origin")
            tracker.add(negative, "consume", source)
            tracker.add(negative, "revisit")
            tracker.dump()
            selected = Path(prefix + NODES_SUFFIX).read_text()
            self.assertIn(f"===== Tracking node {negative.name} =====", selected)
            self.assertIn(f"| |-{source.name}: origin #", selected)
            self.assertIn(f"|-{negative.name}: revisit #", selected)
            self.assertNotIn(f"===== Tracking node {source.name} =====", selected)

    def test_mode_three_with_no_repeated_events_creates_an_empty_selection_file(self):
        source, _ = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-") as directory:
            prefix = str(Path(directory) / "events")
            tracker = NodeEventTracker(3, prefix)
            tracker.add(source, "once")
            tracker.dump()
            self.assertEqual(Path(prefix + NODES_SUFFIX).read_text(), "")

    def test_multiple_explicitly_selected_nodes_are_dumped(self):
        source, negative = self._nodes()
        with tempfile.TemporaryDirectory(prefix="node-event-") as directory:
            prefix = str(Path(directory) / "events")
            tracker = NodeEventTracker(2, prefix)
            tracker.add(source, "origin")
            tracker.add(negative, "consume", source)
            with mock.patch.dict(os.environ, {ENV_FX_NET_ACC_SPLITTER_TRACKER_TRACKED_NODES: source.name + "," + negative.name}):
                tracker.dump()
            text = Path(prefix + NODES_SUFFIX).read_text()
            self.assertIn(f"===== Tracking node {source.name} =====", text)
            self.assertIn(f"===== Tracking node {negative.name} =====", text)

    def test_missing_destination_parent_reports_a_filesystem_error(self):
        with tempfile.TemporaryDirectory(prefix="node-event-") as directory:
            tracker = NodeEventTracker(1, str(Path(directory) / "missing" / "events"))
            with self.assertRaises(FileNotFoundError):
                tracker.dump()


if __name__ == "__main__":
    run_tests()
