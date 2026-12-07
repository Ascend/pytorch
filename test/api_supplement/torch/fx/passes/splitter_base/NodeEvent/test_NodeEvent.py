# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.splitter_base.NodeEvent 接口功能正确性
API 名称：torch.fx.passes.splitter_base.NodeEvent
API 签名：NodeEvent(source, desc, dep=None)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的无依赖事件、空 tracker 或未知节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Node、事件描述和可选依赖节点 |
| 传参与不传参 | dep 缺省、显式 None、指定依赖节点 |
| 等价类/边界值 | 已覆盖：空描述和依赖节点重命名；显式 None；Unicode 描述；事件实例独立 |
| 正常传参场景 | 已覆盖：有/无依赖的事件内容和字符串序列化 |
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

from torch.fx.passes.splitter_base import NodeEvent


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

    def test_omitted_dependency_uses_origin_marker(self):
        source, negative = self._nodes()
        root = NodeEvent(source, "create|input")
        self.assertEqual(root.to_str(), f"{source.name}: create|input #")

    def test_explicit_dependency_is_named_in_event(self):
        source, negative = self._nodes()
        dependent = NodeEvent(negative, "move|consumer", source)
        self.assertEqual(dependent.to_str(), f"{negative.name}: move|consumer {source.name}")
        self.assertIs(dependent.source, negative)
        self.assertIs(dependent.dep, source)

    def test_empty_description_and_current_dependency_name(self):
        source, negative = self._nodes()
        event = NodeEvent(negative, "", source)
        source.name = "renamed_input"
        self.assertEqual(event.to_str(), f"{negative.name}:  renamed_input")
        self.assertEqual(event.desc, "")

    def test_explicit_none_dependency_uses_the_origin_marker(self):
        source, _ = self._nodes()
        event = NodeEvent(source=source, desc="created", dep=None)
        self.assertEqual(event.to_str(), f"{source.name}: created #")

    def test_unicode_event_description_is_preserved(self):
        source, negative = self._nodes()
        event = NodeEvent(negative, "移动|候选分区", source)
        self.assertEqual(event.to_str(), f"{negative.name}: 移动|候选分区 {source.name}")

    def test_separate_event_instances_keep_independent_descriptions(self):
        source, _ = self._nodes()
        first, second = NodeEvent(source, "first"), NodeEvent(source, "second")
        first.desc = "updated"
        self.assertEqual(second.desc, "second")
        self.assertIn("updated", first.to_str())


if __name__ == "__main__":
    run_tests()
