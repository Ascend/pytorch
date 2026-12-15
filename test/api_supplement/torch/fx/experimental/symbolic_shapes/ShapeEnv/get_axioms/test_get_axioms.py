# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.get_axioms 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.get_axioms
API 签名：get_axioms(self, symbols: tuple[sympy.Symbol] | None = None, compute_hint: bool = False) -> tuple[SympyBoolean, ...]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空 ShapeEnv、空筛选、非空符号集合 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 符号元组、None、布尔选项 |
| 传参与不传参 | 省略默认值、显式 symbols 与 compute_hint |
| 等价类/边界值 | 多符号、无关 guard 与重复断言 |
| 正常传参场景 | 筛选运行时断言、保留 guard、按 hint 求值 |
| 异常传参场景 | 不适用：验证目标版本支持的内部调用。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 等价类/边界值：已缓存查询之后修改 guard 的失效语义另行跟踪。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import sympy
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, expect_true, guard_scalar

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def _env(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        return env

    @staticmethod
    def _backed(env):
        return env.create_unspecified_symint_and_symbol(7, LocalSource("x"), DimDynamic.DYNAMIC)

    def test_empty_environment_has_no_axioms(self):
        self.assertEqual(self._env().get_axioms(), ())

    def test_default_includes_runtime_assertions_from_all_symbols(self):
        env = self._env()
        first, second = env.create_unbacked_symint(), env.create_unbacked_symint()
        expect_true(first > 3)
        expect_true(second < 9)
        expected = (sympy.Lt(3, first.node.expr), sympy.Lt(second.node.expr, 9))
        self.assertEqual(env.get_axioms(), expected)

    def test_explicit_symbols_filter_runtime_assertions(self):
        env = self._env()
        first, second = env.create_unbacked_symint(), env.create_unbacked_symint()
        expect_true(first > 3)
        expect_true(second < 9)
        symbol = first.node.expr
        axiom, = env.get_axioms((symbol,))
        self.assertEqual(axiom.subs(symbol, 2), sympy.false)
        self.assertEqual(axiom.subs(symbol, 5), sympy.true)

    def test_deduplicates_axioms_from_repeated_symbols(self):
        env = self._env()
        value = env.create_unbacked_symint()
        expect_true(value > 3)
        symbol = value.node.expr
        self.assertEqual(env.get_axioms((symbol, symbol)), (sympy.Lt(3, symbol),))

    def test_empty_filter_retains_backed_guards(self):
        env = self._env()
        value = self._backed(env)
        expr = value.node.expr
        guard_scalar(value)
        expect_true(env.create_unbacked_symint() < 9)
        self.assertEqual(env.get_axioms(symbols=()), (sympy.Eq(expr, 7),))

    def test_compute_hint_substitutes_backed_values(self):
        env = self._env()
        value = self._backed(env)
        guard_scalar(value)
        self.assertEqual(env.get_axioms(compute_hint=True), (sympy.true,))


if __name__ == "__main__":
    run_tests()
