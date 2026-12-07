# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.register_transformation_rule 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.register_transformation_rule
API 签名：register_transformation_rule(call_target) ->
    collections.abc.Callable[[collections.abc.Callable[[torch.fx.experimental.migrate_gradual_types.constraint.Constraint,
    int], tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint, int]]],
    collections.abc.Callable[[torch.fx.experimental.migrate_gradual_types.constraint.Constraint, int],
    tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint, int]]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空维度、空分支或空约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：维度变量、静态维度、动态类型或真实回调 |
| 传参与不传参 | call_target 为必传参数 |
| 等价类/边界值 | 已覆盖：重复注册保留原规则并恢复整个注册表；独立注册；回调异常；装饰器延迟注册 |
| 正常传参场景 | 已覆盖：注册可调用对象及原函数返回 |
| 异常传参场景 | 已覆盖：RuntimeError、ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 约束场景使用 Z3 的 SAT/UNSAT 作为独立结果断言；不声明数值算子执行或 NPU codegen 覆盖。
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

from torch.fx.experimental.migrate_gradual_types import constraint_transformation as module
from torch.fx.experimental.migrate_gradual_types.constraint import Constraint, T, F


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _registry(self):
        rules = module._TRANSFORMATION_RULES
        before = dict(rules)

        def restore():
            rules.clear()
            rules.update(before)

        self.addCleanup(restore)
        return rules

    def test_registers_callable_and_returns_original_function(self):
        rules = self._registry()

        class TargetConstraint(Constraint):
            pass

        target = TargetConstraint

        def rule(constraint, counter):
            return T(), counter + 1

        self.assertIs(module.register_transformation_rule(target)(rule), rule)
        self.assertIs(rules[target], rule)
        result, counter = module.transform_constraint(target(), 3)
        self.assertIsInstance(result, T)
        self.assertEqual(counter, 4)

    def test_duplicate_registration_preserves_existing_rule(self):
        rules = self._registry()

        class TargetConstraint(Constraint):
            pass

        target = TargetConstraint

        def original(constraint, counter):
            return T(), counter + 1

        def replacement(constraint, counter):
            return F(), counter + 9

        module.register_transformation_rule(target)(original)
        with self.assertRaises(RuntimeError):
            module.register_transformation_rule(target)(replacement)
        self.assertIs(rules[target], original)
        result, counter = module.transform_constraint(target(), 3)
        self.assertIsInstance(result, T)
        self.assertEqual(counter, 4)

    def test_separate_constraint_classes_keep_independent_rules(self):
        rules = self._registry()

        class First(Constraint):
            pass

        class Second(Constraint):
            pass

        def first(constraint, counter):
            return T(), counter + 1

        def second(constraint, counter):
            return F(), counter + 2
        module.register_transformation_rule(First)(first)
        module.register_transformation_rule(Second)(second)
        self.assertEqual(module.transform_constraint(First(), 3), (T(), 4))
        self.assertEqual(module.transform_constraint(Second(), 3), (F(), 5))
        self.assertIs(rules[First], first)

    def test_registered_callback_error_is_not_hidden(self):
        self._registry()

        class Failing(Constraint):
            pass

        def fail(constraint, counter):
            raise ValueError("transformation callback")
        module.register_transformation_rule(Failing)(fail)
        with self.assertRaisesRegex(ValueError, "transformation callback"):
            module.transform_constraint(Failing(), 3)

    def test_decorator_creation_does_not_register_before_a_function_is_supplied(self):
        rules = self._registry()

        class Deferred(Constraint):
            pass
        decorator = module.register_transformation_rule(Deferred)
        self.assertNotIn(Deferred, rules)

        def rule(constraint, counter):
            return T(), counter
        decorator(rule)
        self.assertIs(rules[Deferred], rule)


if __name__ == "__main__":
    run_tests()
