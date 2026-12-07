# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.splitter_base.NodeEventTracker.to_dict 接口功能正确性
API 名称：torch.fx.passes.splitter_base.NodeEventTracker.to_dict
API 签名：NodeEventTracker.to_dict(self) -> dict[str, list[str]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：空 dump 和返回容器的独立性；交错事件索引；Unicode 描述；依赖节点不隐式产生事件 |
| 正常传参场景 | 已覆盖：节点分组、首次出现顺序与完整事件字符串 |
| 异常传参场景 | 不适用：使用有效、无环的事件依赖 |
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

    def test_grouped_dump_contains_all_event_strings(self):
        source, negative = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(negative, "consume", source)
        tracker.add(source, "origin")
        tracker.add(negative, "revisit")
        dump = tracker.to_dict()
        self.assertEqual(list(dump), [negative.name, source.name])
        self.assertEqual(dump, {
            negative.name: [f"{negative.name}: consume {source.name}", f"{negative.name}: revisit #"],
            source.name: [f"{source.name}: origin #"],
        })

    def test_empty_tracker_has_empty_dump(self):
        tracker = NodeEventTracker(0, "unused")
        self.assertEqual(tracker.to_dict(), {})

    def test_returned_containers_do_not_mutate_tracker(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "origin")
        dump = tracker.to_dict()
        dump[source.name].append("external mutation")
        dump["external"] = ["ignored"]
        self.assertEqual(tracker.to_dict(), {source.name: [f"{source.name}: origin #"]})

    def test_interleaved_events_keep_global_indices_and_per_node_order(self):
        source, negative = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "one")
        tracker.add(negative, "two", source)
        tracker.add(source, "three")
        self.assertEqual(tracker.node_events, {source.name: [0, 2], negative.name: [1]})
        self.assertEqual(len(tracker.events), 3)

    def test_unicode_description_is_preserved_in_the_public_dump(self):
        source, _ = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(source, "分区候选", dep=None)
        self.assertEqual(tracker.to_dict(), {source.name: [f"{source.name}: 分区候选 #"]})

    def test_dependency_node_is_not_implicitly_added_as_an_event(self):
        source, negative = self._nodes()
        tracker = NodeEventTracker(0, "unused")
        tracker.add(negative, "consume", source)
        self.assertEqual(set(tracker.to_dict()), {negative.name})
        self.assertIs(tracker.events[0].dep, source)


if __name__ == "__main__":
    run_tests()
