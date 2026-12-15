# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.freeze 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.freeze
API 签名：freeze(self) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 首次冻结、已存在的 guard |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 新建或已有 guard 的 ShapeEnv |
| 传参与不传参 | 无显式参数 |
| 等价类/边界值 | 重复冻结、独立实例、事件记录与回放 |
| 正常传参场景 | 改变冻结状态、保留既有 guard、与运行时断言冻结分离 |
| 异常传参场景 | 不适用：验证目标版本支持的内部调用。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 正常传参场景：冻结后继续生成 guard 的行为与文档存在差异，本批仅覆盖已确认行为。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import sympy
from torch._dynamo.source import LocalSource
from torch.fx.experimental.recording import replay_shape_env_events
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, guard_scalar

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _env(self, **kwargs):
        env = ShapeEnv(**kwargs)
        self.addCleanup(env.cleanup)
        return env

    def test_marks_environment_frozen(self):
        env = self._env()
        self.assertFalse(env.frozen)
        env.freeze()
        self.assertTrue(env.frozen)

    def test_preserves_existing_guard_at_freeze(self):
        env = self._env()
        value = env.create_unspecified_symint_and_symbol(7, LocalSource("x"), DimDynamic.DYNAMIC)
        expr = value.node.expr
        guard_scalar(value)
        env.freeze()
        self.assertEqual([guard.expr for guard in env.guards], [sympy.Eq(expr, 7)])

    def test_leaves_runtime_assertion_freeze_independent(self):
        env = self._env()
        env.freeze()
        self.assertFalse(env.runtime_asserts_frozen)

    def test_freeze_is_local_to_the_selected_environment(self):
        target = self._env()
        other = self._env()
        target.freeze()
        self.assertFalse(other.frozen)

    def test_freeze_can_be_called_again(self):
        env = self._env()
        env.freeze()
        env.freeze()
        self.assertTrue(env.frozen)

    def test_replays_the_freeze_event(self):
        env = self._env(should_record_events=True)
        env.freeze()
        replay = replay_shape_env_events(env.events)
        self.addCleanup(replay.cleanup)
        self.assertTrue(replay.frozen)


if __name__ == "__main__":
    run_tests()
