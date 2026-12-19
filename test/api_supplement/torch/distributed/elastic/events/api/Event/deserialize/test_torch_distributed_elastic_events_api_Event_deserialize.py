# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.events.api.Event.deserialize 反序列化能力
API 名称：torch.distributed.elastic.events.api.Event.deserialize
API 签名：Event.deserialize(data) -> Event

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| JSON 字符串还原 | 覆盖含多类型 metadata 与空 metadata 的 JSON 还原 | 已覆盖（deserialize_from_json） |
| Event 原样返回 | 直接传入 Event 实例时原样返回对象本身 | 已覆盖（deserialize_passthrough） |
| 异常传参 | 非法 JSON 字符串抛出 JSONDecodeError | 已覆盖（deserialize_invalid_json） |
| 混合设备类型 | 纯主机侧事件对象，无张量与设备计算 | 未覆盖（不适用） |

未覆盖项及原因：
- 混合设备类型：Event 为纯 Python 数据对象，不涉及设备计算。
"""
import json
import os
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEventDeserialize(TestCase):
    """Single-process tests for torch.distributed.elastic.events.api.Event.deserialize."""

    def test_deserialize_from_json(self):
        from torch.distributed.elastic.events.api import Event, EventSource

        event = Event(
            name="worker_start",
            source=EventSource.WORKER,
            timestamp=123456,
            metadata={"rank": 1, "ok": True, "score": 1.5, "tag": "train"},
        )
        restored = Event.deserialize(event.serialize())
        self.assertEqual(restored, event)
        self.assertIs(restored.source, EventSource.WORKER)
        self.assertEqual(restored.metadata["rank"], 1)

        empty_event = Event(name="agent_ping", source=EventSource.AGENT, timestamp=7)
        restored_empty = Event.deserialize(empty_event.serialize())
        self.assertEqual(restored_empty, empty_event)
        self.assertEqual(restored_empty.metadata, {})

    def test_deserialize_passthrough(self):
        from torch.distributed.elastic.events.api import Event, EventSource

        event = Event(name="direct", source=EventSource.AGENT, timestamp=9)
        self.assertIs(Event.deserialize(event), event)

    def test_deserialize_invalid_json(self):
        from torch.distributed.elastic.events.api import Event

        with self.assertRaises(json.JSONDecodeError):
            Event.deserialize("{not-valid-json")


if __name__ == "__main__":
    run_tests()
