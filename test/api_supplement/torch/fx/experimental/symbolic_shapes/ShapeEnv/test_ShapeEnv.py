# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv
API 签名：ShapeEnv(*, should_record_events=None, tracked_fakes=None, **kwargs)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | tracked_fakes 取 None、空列表、非空列表；co_fields 默认及具名映射 |
| 枚举选项 | 构造策略 False/True；should_record_events、duck_shape=None/False/True |
| 参数类型 | 策略布尔值、tracked_fakes 列表和 co_fields 字典 |
| 传参与不传参 | 默认实例与显式 settings、事件记录和来源配置；duck_shape=None 读取当前配置 |
| 等价类/边界值 | 同大小符号是否复用、不同实例间的 guard 隔离、无提示值的新符号 |
| 正常传参场景 | 运行时符号分配、事件记录、FakeTensor 配置与实例作用域 |
| 异常传参场景 | 未知策略关键字触发 TypeError |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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

from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import ShapeEnv, DimDynamic
from torch.fx.experimental.symbolic_shapes import guard_scalar


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _env(self, **kwargs):
        env = ShapeEnv(**kwargs)
        self.addCleanup(env.cleanup)
        return env

    def _backed(self, env, value=7, name="value"):
        return env.create_unspecified_symint_and_symbol(value, LocalSource(name), DimDynamic.DYNAMIC)

    def test_guard_freeze_is_scoped_to_its_own_environment(self):
        left, right = self._env(), self._env()
        with left.error_on_new_guards():
            self.assertTrue(left.frozen)
            self.assertFalse(right.frozen)
        self.assertFalse(left.frozen)

    def test_fresh_environment_does_not_inherit_sibling_guards(self):
        first, second = self._env(), self._env()
        self.assertEqual(guard_scalar(self._backed(first)), 7)
        self.assertTrue(first.guards)
        self.assertEqual(second.guards, [])
        self.assertEqual(second.backed_var_to_val, {})

    def test_tracking_list_is_owned_by_the_caller(self):
        for tracked in (None, [], [object()]):
            with self.subTest(tracked=tracked):
                env = self._env(tracked_fakes=tracked)
                self.assertIs(env.tracked_fakes, tracked)

    def test_should_record_events_controls_symbol_allocation_history(self):
        from torch.fx.experimental import _config

        with _config.patch(translation_validation=False):
            for recording in (None, False, True):
                with self.subTest(recording=recording):
                    env = self._env(should_record_events=recording)
                    before = len(env.events)
                    env.create_unbacked_symint()
                    self.assertEqual(len(env.events) > before, recording is True)

    def test_unbacked_symbol_starts_without_a_hint(self):
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertIsNone(value.node.hint)
        self.assertIn(value.node.expr, env.pending_fresh_unbacked_symbols)
        self.assertEqual(env.guards, [])

    def test_duck_shape_none_reads_the_active_policy(self):
        from torch.fx.experimental import _config

        for use_duck_shape in (False, True):
            with _config.patch(use_duck_shape=use_duck_shape):
                env = self._env(duck_shape=None)
                first = env.create_symbol(7, LocalSource("a"), DimDynamic.DUCK)
                second = env.create_symbol(7, LocalSource("b"), DimDynamic.DUCK)
                self.assertEqual(first == second, use_duck_shape)

    def test_explicit_constructor_settings_are_reflected_in_settings(self):
        from dataclasses import fields
        from torch.fx.experimental.symbolic_shapes import ShapeEnvSettings

        baseline = self._env().settings
        for setting in fields(ShapeEnvSettings):
            with self.subTest(setting=setting.name):
                original = getattr(baseline, setting.name)
                changed = self._env(**{setting.name: not original})
                self.assertIs(getattr(changed.settings, setting.name), not original)
                self.assertNotEqual(changed.settings, baseline)

    def test_code_fields_default_to_an_empty_mapping(self):
        self.assertEqual(self._env(co_fields=None).co_fields, {})

    def test_code_fields_retain_the_callers_debug_information(self):
        fields = {"co_name": "my_graph"}
        env = self._env(co_fields=fields)
        self.assertIs(env.co_fields, fields)
        self.assertEqual(env.co_fields["co_name"], "my_graph")

    def test_unknown_constructor_setting_is_rejected(self):
        with self.assertRaises(TypeError):
            ShapeEnv(unknown_policy=True)


if __name__ == "__main__":
    run_tests()
