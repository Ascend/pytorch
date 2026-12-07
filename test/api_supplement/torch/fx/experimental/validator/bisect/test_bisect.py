# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.validator.bisect 接口功能正确性
API 名称：torch.fx.experimental.validator.bisect
API 签名：bisect(shape_env) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空状态、约束或记录 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、SymPy 表达式及对应默认/显式参数 |
| 传参与不传参 | shape_env 为必传参数 |
| 等价类/边界值 | 守卫边界 >=5 与 >5；多条事件回放时定位到首个误译的节点 |
| 正常传参场景 | 已覆盖：真实翻译验证成功路径 |
| 异常传参场景 | 关闭二分时传播原验证异常；启用二分时报告最早误译的表达式与 FX 节点 |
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

import sympy
import z3
from torch.fx.experimental import _config as config
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.validator import ValidationException, bisect


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_successful_translation_returns_without_modifying_events(self):
        with config.patch(translation_validation=True):
            env = ShapeEnv(should_record_events=True, tracked_fakes=[])
            self.addCleanup(env.cleanup)
            events = tuple(env.events)
            self.assertIsNone(bisect(env))
            self.assertEqual(tuple(env.events), events)

    def test_validation_failure_is_preserved_when_bisection_is_disabled(self):
        original = config.translation_validation_no_bisect
        with config.patch(translation_validation=True, translation_validation_no_bisect=True):
            env = ShapeEnv(should_record_events=False, tracked_fakes=[])
            self.addCleanup(env.cleanup)
            env.validator.add_source_expr(z3.BoolVal(False))
            env.validator.add_target_expr(sympy.true)
            with self.assertRaises(ValidationException):
                bisect(env)
        self.assertEqual(config.translation_validation_no_bisect, original)

    def test_valid_nonempty_source_and_target_expressions_preserve_events(self):
        with config.patch(translation_validation=True):
            env = ShapeEnv(should_record_events=True, tracked_fakes=[])
            self.addCleanup(env.cleanup)
            env.validator.add_source_expr(z3.BoolVal(True))
            env.validator.add_target_expr(sympy.true)
            before = tuple(env.events)
            self.assertIsNone(bisect(env))
            self.assertEqual(tuple(env.events), before)

    def test_successful_validation_does_not_require_event_recording(self):
        with config.patch(translation_validation=True, translation_validation_no_bisect=True):
            env = ShapeEnv(should_record_events=False, tracked_fakes=[])
            self.addCleanup(env.cleanup)
            self.assertIsNone(bisect(env))
        self.assertEqual(env.events, [])

    def _tracked_integer(self, env, name, hint):
        from torch._dynamo.source import LocalSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic, TrackedFake

        source = LocalSource(name)
        value = env.create_unspecified_symint_and_symbol(hint, source, DimDynamic.DYNAMIC)
        env.tracked_fakes.append(TrackedFake(value, source, None))
        return value

    def _record_guard(self, env, origin, target, source):
        from torch._dynamo.utils import set_current_node

        with set_current_node(origin):
            env.evaluate_expr(target.node.expr, True, source.node.fx_node)

    def test_bisection_reports_the_first_incorrectly_translated_guard(self):
        from torch.fx.experimental.validator import BisectValidationException

        with config.patch(translation_validation=True, translation_validation_no_bisect=False):
            env = ShapeEnv(should_record_events=True, tracked_fakes=[])
            self.addCleanup(env.cleanup)
            left = self._tracked_integer(env, "left", 8)
            right = self._tracked_integer(env, "right", 9)
            graph = torch.fx.Graph()
            self._record_guard(env, graph.placeholder("valid_guard"), left > 3, left > 3)
            faulty = graph.placeholder("first_fault")
            target = right >= 5
            self._record_guard(env, faulty, target, right > 5)
            self._record_guard(env, graph.placeholder("later_guard"), left < 41, left < 41)
            with self.assertRaises(BisectValidationException) as caught:
                bisect(env)
        self.assertIn(faulty.format_node(), caught.exception.details)
        self.assertIn(str(target.node.expr), caught.exception.msg)


if __name__ == "__main__":
    run_tests()
