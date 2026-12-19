# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.events.api.RdzvEvent 构造、默认值与字段约束
API 名称：torch.distributed.elastic.events.api.RdzvEvent
API 签名：RdzvEvent(name, run_id, message, hostname, pid, node_state, ...)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 必填与默认参数 | 省略可选参数时的默认值与显式传参校验 | 已覆盖（defaults_and_explicit） |
| NodeState 枚举 | 遍历 INIT/RUNNING/SUCCEEDED/FAILED 四态构造 | 已覆盖（all_node_states） |
| 序列化往返 | 含 error_trace 与 rank 的事件往返保持相等 | 已覆盖（roundtrip_equality） |
| 异常传参 | 缺少必填字段触发 TypeError | 已覆盖（missing_required_arg） |
| 混合设备类型 | 纯主机侧会合事件对象，无张量与设备计算 | 未覆盖（不适用） |

未覆盖项及原因：
- 混合设备类型：RdzvEvent 为纯 Python dataclass，不涉及设备计算。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestRdzvEvent(TestCase):
    """Single-process tests for torch.distributed.elastic.events.api.RdzvEvent."""

    def test_defaults_and_explicit(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        minimal = RdzvEvent(
            name="join",
            run_id="run-0",
            message="joined",
            hostname="host0",
            pid=100,
            node_state=NodeState.INIT,
        )
        self.assertEqual(minimal.master_endpoint, "")
        self.assertIsNone(minimal.rank)
        self.assertIsNone(minimal.local_id)
        self.assertEqual(minimal.error_trace, "")

        full = RdzvEvent(
            name="wait",
            run_id="run-1",
            message="worker failed",
            hostname="host1",
            pid=202,
            node_state=NodeState.FAILED,
            master_endpoint="127.0.0.1:29500",
            rank=1,
            local_id=0,
            error_trace="RuntimeError: boom",
        )
        self.assertEqual(full.master_endpoint, "127.0.0.1:29500")
        self.assertEqual(full.rank, 1)
        self.assertEqual(full.local_id, 0)
        self.assertEqual(full.error_trace, "RuntimeError: boom")

    def test_all_node_states(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        for state in (
            NodeState.INIT,
            NodeState.RUNNING,
            NodeState.SUCCEEDED,
            NodeState.FAILED,
        ):
            ev = RdzvEvent(
                name="state_check",
                run_id="r",
                message=state.value,
                hostname="localhost",
                pid=1,
                node_state=state,
            )
            self.assertIs(ev.node_state, state)

    def test_roundtrip_equality(self):
        from torch.distributed.elastic.events.api import NodeState, RdzvEvent

        ev = RdzvEvent(
            name="retry",
            run_id="r2",
            message="retrying",
            hostname="node0",
            pid=55,
            node_state=NodeState.FAILED,
            rank=0,
            local_id=0,
            error_trace="trace",
        )
        self.assertEqual(RdzvEvent.deserialize(ev.serialize()), ev)

    def test_missing_required_arg(self):
        from torch.distributed.elastic.events.api import RdzvEvent

        with self.assertRaises(TypeError):
            RdzvEvent(name="incomplete")


if __name__ == "__main__":
    run_tests()
