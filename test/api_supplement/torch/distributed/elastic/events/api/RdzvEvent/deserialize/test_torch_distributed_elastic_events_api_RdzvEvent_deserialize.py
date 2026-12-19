# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.events.api.RdzvEvent.deserialize 反序列化能力
API 名称：torch.distributed.elastic.events.api.RdzvEvent.deserialize
API 签名：RdzvEvent.deserialize(data) -> RdzvEvent

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| JSON 字符串还原 | 覆盖默认字段与完整失败字段的 JSON 反序列化 | 已覆盖（deserialize_from_json） |
| RdzvEvent 原样返回 | 直接传入 RdzvEvent 实例时原样返回对象本身 | 已覆盖（deserialize_passthrough） |
| 异常传参 | 非法 JSON 抛 JSONDecodeError，非法状态抛 KeyError 或 ValueError，异常包含状态名 | 已覆盖（deserialize_invalid_inputs） |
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
class TestRdzvEventDeserialize(TestCase):
    """Single-process tests for torch.distributed.elastic.events.api.RdzvEvent.deserialize."""

    def test_deserialize_from_json(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        event = RdzvEvent(
            name="wait",
            run_id="run-42",
            message="timeout",
            hostname="worker-0",
            pid=999,
            node_state=NodeState.FAILED,
            master_endpoint="10.0.0.1:29500",
            rank=0,
            local_id=2,
            error_trace="TimeoutError",
        )
        restored = RdzvEvent.deserialize(event.serialize())
        self.assertEqual(restored, event)
        self.assertIs(restored.node_state, NodeState.FAILED)
        self.assertEqual(restored.error_trace, "TimeoutError")
        self.assertEqual(restored.local_id, 2)

        minimal = RdzvEvent(
            name="init",
            run_id="run-0",
            message="ok",
            hostname="localhost",
            pid=1,
            node_state=NodeState.INIT,
        )
        self.assertEqual(RdzvEvent.deserialize(minimal.serialize()), minimal)

    def test_deserialize_passthrough(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        event = RdzvEvent(
            name="run",
            run_id="r",
            message="ok",
            hostname="h",
            pid=2,
            node_state=NodeState.RUNNING,
        )
        self.assertIs(RdzvEvent.deserialize(event), event)

    def test_deserialize_invalid_inputs(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        with self.assertRaises(json.JSONDecodeError):
            RdzvEvent.deserialize("not-json")

        ev = RdzvEvent(
            name="bad",
            run_id="r",
            message="m",
            hostname="h",
            pid=3,
            node_state=NodeState.SUCCEEDED,
        )
        payload = json.loads(ev.serialize())
        payload["node_state"] = "INVALID_STATE"
        with self.assertRaisesRegex((KeyError, ValueError), "INVALID_STATE"):
            RdzvEvent.deserialize(json.dumps(payload))


if __name__ == "__main__":
    run_tests()
