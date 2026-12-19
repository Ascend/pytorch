# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.events.api.RdzvEvent.serialize 序列化输出
API 名称：torch.distributed.elastic.events.api.RdzvEvent.serialize
API 签名：RdzvEvent.serialize(self) -> str

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 完整字段序列化 | 核对 JSON 键值、NodeState 字符串值及可选字段 | 已覆盖（serialize_full_event） |
| 默认/空字段 | 未传可选参数时序列化为 None 或空串并可还原 | 已覆盖（serialize_default_fields） |
| 混合设备类型 | 纯主机侧会合事件对象，无张量与设备计算 | 未覆盖（不适用） |

未覆盖项及原因：
- 混合设备类型：RdzvEvent 为纯 Python dataclass，不涉及设备计算。
"""
import json
import os
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestRdzvEventSerialize(TestCase):
    """Single-process tests for torch.distributed.elastic.events.api.RdzvEvent.serialize."""

    def test_serialize_full_event(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        event = RdzvEvent(
            name="rendezvous",
            run_id="job-7",
            message="failed on rank 1",
            hostname="node-1",
            pid=4321,
            node_state=NodeState.FAILED,
            master_endpoint="127.0.0.1:29501",
            rank=1,
            local_id=1,
            error_trace="ValueError: bad rank",
        )
        raw = event.serialize()
        self.assertIsInstance(raw, str)
        data = json.loads(raw)
        self.assertEqual(data["name"], "rendezvous")
        self.assertEqual(data["run_id"], "job-7")
        self.assertEqual(data["pid"], 4321)
        self.assertEqual(data["node_state"], "FAILED")
        self.assertEqual(data["rank"], 1)
        self.assertEqual(data["error_trace"], "ValueError: bad rank")
        self.assertEqual(RdzvEvent.deserialize(raw), event)

    def test_serialize_default_fields(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        event = RdzvEvent(
            name="start",
            run_id="job-0",
            message="ok",
            hostname="node-0",
            pid=10,
            node_state=NodeState.RUNNING,
        )
        data = json.loads(event.serialize())
        self.assertEqual(data["node_state"], "RUNNING")
        self.assertEqual(data["master_endpoint"], "")
        self.assertIsNone(data["rank"])
        self.assertIsNone(data["local_id"])
        self.assertEqual(data["error_trace"], "")


if __name__ == "__main__":
    run_tests()
