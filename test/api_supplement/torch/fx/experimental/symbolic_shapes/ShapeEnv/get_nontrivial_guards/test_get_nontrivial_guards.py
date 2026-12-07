# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.get_nontrivial_guards 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.get_nontrivial_guards
API 签名：ShapeEnv.get_nontrivial_guards(self) -> list[SympyBoolean]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：空环境及静态真表达式；多个关系；返回容器独立；已证明关系 |
| 正常传参场景 | 已覆盖：保留两符号之间的真实非平凡关系 |
| 异常传参场景 | 不适用：有效符号状态操作 |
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
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import ShapeEnv, DimDynamic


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


    def test_relational_guard_is_retained_with_correct_truth_values(self):
        env = self._env()
        left = self._backed(env, 9, "left")
        right = self._backed(env, 5, "right")
        self.assertTrue(bool(left > right))
        guards = env.get_nontrivial_guards()
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].subs({left.node.expr: 9, right.node.expr: 5}), sympy.true)
        self.assertEqual(guards[0].subs({left.node.expr: 5, right.node.expr: 9}), sympy.false)

    def test_empty_environment_has_no_nontrivial_guards(self):
        env = self._env()
        self.assertEqual(env.get_nontrivial_guards(), [])

    def test_evaluating_a_constant_adds_no_guard(self):
        env = self._env()
        self.assertEqual(env.evaluate_sym_node(env.create_symboolnode(sympy.true).node), sympy.true)
        self.assertEqual(env.get_nontrivial_guards(), [])

    def test_independent_relations_are_both_retained(self):
        env = self._env()
        left, right = self._backed(env, 9, "left"), self._backed(env, 5, "right")
        third, fourth = self._backed(env, 7, "third"), self._backed(env, 11, "fourth")
        self.assertTrue(bool(left > right))
        self.assertTrue(bool(third < fourth))
        guards = env.get_nontrivial_guards()
        self.assertEqual(len(guards), 2)
        for guard in guards:
            values = {left.node.expr: 9, right.node.expr: 5, third.node.expr: 7, fourth.node.expr: 11}
            self.assertEqual(guard.subs(values), sympy.true)

    def test_returned_expression_list_does_not_mutate_guard_storage(self):
        env = self._env()
        left, right = self._backed(env, 9, "left"), self._backed(env, 5, "right")
        self.assertTrue(bool(left > right))
        result = env.get_nontrivial_guards()
        result.clear()
        self.assertEqual(len(env.get_nontrivial_guards()), 1)

    def test_statically_proven_relation_does_not_become_a_nontrivial_guard(self):
        env = self._env()
        value = self._backed(env, 7)
        self.assertTrue(bool(value + 1 > value))
        self.assertEqual(env.get_nontrivial_guards(), [])


if __name__ == "__main__":
    run_tests()
