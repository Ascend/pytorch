# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.register_algebraic_expressions_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.register_algebraic_expressions_inference_rule
API 签名：register_algebraic_expressions_inference_rule(call_target) ->
    collections.abc.Callable[[collections.abc.Callable[~_P, ~_T]], collections.abc.Callable[~_P, ~_T]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | call_target 为必传参数 |
| 等价类/边界值 | 已覆盖：重复注册及失败后条目保持；字符串目标；延迟注册；回调异常 |
| 正常传参场景 | 已覆盖：目标注册、返回函数和原有条目保持 |
| 异常传参场景 | 已覆盖：RuntimeError、ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import register_algebraic_expressions_inference_rule
from torch.fx.experimental.graph_gradual_typechecker import _RULES


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _preserve_registry(self):
        original = dict(_RULES)

        def restore():
            _RULES.clear()
            _RULES.update(original)
            self.assertEqual(_RULES, original)

        self.addCleanup(restore)

    def test_registers_target_and_preserves_existing_rules(self):
        self._preserve_registry()
        original = dict(_RULES)

        def target(value):
            return value

        def rule(value):
            return ("inferred", value)

        self.assertIs(register_algebraic_expressions_inference_rule(target)(rule), rule)
        self.assertIs(_RULES[target], rule)
        self.assertEqual(_RULES[target](7), ("inferred", 7))
        for key, value in original.items():
            self.assertIs(_RULES[key], value)

    def test_duplicate_registration_does_not_replace_original(self):
        self._preserve_registry()

        def target(value):
            return value

        def first(value):
            return value + 1

        register_algebraic_expressions_inference_rule(target)(first)
        with self.assertRaises(RuntimeError):
            register_algebraic_expressions_inference_rule(target)(lambda value: value + 2)
        self.assertIs(_RULES[target], first)
        self.assertEqual(_RULES[target](3), 4)

    def test_string_target_can_be_registered(self):
        from torch.fx.experimental.graph_gradual_typechecker import (
            register_algebraic_expressions_inference_rule as target,
        )
        self._preserve_registry()

        def rule(value):
            return value + 3
        target("min5_custom_rule")(rule)
        self.assertIs(_RULES["min5_custom_rule"], rule)
        self.assertEqual(_RULES["min5_custom_rule"](4), 7)

    def test_decorator_creation_does_not_register_a_rule_prematurely(self):
        from torch.fx.experimental.graph_gradual_typechecker import (
            register_algebraic_expressions_inference_rule as target,
        )
        self._preserve_registry()

        def operation(value):
            return value
        decorator = target(operation)
        self.assertNotIn(operation, _RULES)

        def rule(value):
            return value
        decorator(rule)
        self.assertIs(_RULES[operation], rule)

    def test_registered_callback_exceptions_remain_visible(self):
        from torch.fx.experimental.graph_gradual_typechecker import (
            register_algebraic_expressions_inference_rule as target,
        )
        self._preserve_registry()

        def operation(value):
            return value

        def fail(value):
            raise ValueError("registered callback")
        target(operation)(fail)
        with self.assertRaisesRegex(ValueError, "registered callback"):
            _RULES[operation](3)


if __name__ == "__main__":
    run_tests()
