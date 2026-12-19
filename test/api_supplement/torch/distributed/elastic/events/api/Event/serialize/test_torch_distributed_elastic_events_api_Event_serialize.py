# -*- coding: utf-8 -*-
"""
测试目的：验证 Event.serialize 输出的 JSON 字段和元数据类型。
API 名称：torch.distributed.elastic.events.api.Event.serialize
API 签名：Event.serialize(self) -> str

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 完整事件 | 校验事件名、来源、时间戳及多种元数据的值和类型 | 已覆盖（serialize_metadata） |
| 空元数据 | 未传 metadata 时输出空字典 | 已覆盖（serialize_empty_metadata） |
| 异常传参 | 无法用 JSON 表示的元数据触发 TypeError | 已覆盖（serialize_invalid_metadata） |

未覆盖项及原因：
- 混合设备类型：事件序列化在主机侧执行，不涉及设备张量。
"""
import json
import os
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEventSerialize(TestCase):
    """Single-process tests for torch.distributed.elastic.events.api.Event.serialize."""

    def test_serialize_metadata(self):
        from torch.distributed.elastic.events.api import Event, EventSource

        metadata = {"lr": 0.01, "step": 100, "tag": "train", "enabled": False, "optional": None}
        event = Event(name="checkpoint", source=EventSource.AGENT, timestamp=123456, metadata=metadata)
        serialized = event.serialize()
        self.assertIsInstance(serialized, str)
        data = json.loads(serialized)
        self.assertEqual(data["name"], "checkpoint")
        self.assertEqual(data["source"], "AGENT")
        self.assertEqual(data["timestamp"], 123456)
        self.assertEqual(data["metadata"], metadata)
        for key, value in metadata.items():
            self.assertIs(type(data["metadata"][key]), type(value))

    def test_serialize_empty_metadata(self):
        from torch.distributed.elastic.events.api import Event, EventSource

        event = Event(name="ready", source=EventSource.WORKER)
        data = json.loads(event.serialize())
        self.assertEqual(data["source"], "WORKER")
        self.assertEqual(data["metadata"], {})

    def test_serialize_invalid_metadata(self):
        from torch.distributed.elastic.events.api import Event, EventSource

        for value in ({1, 2}, b"test", object()):
            with self.subTest(value_type=type(value).__name__):
                event = Event(name="invalid", source=EventSource.WORKER, metadata={"data": value})
                with self.assertRaises(TypeError):
                    event.serialize()


if __name__ == "__main__":
    run_tests()
