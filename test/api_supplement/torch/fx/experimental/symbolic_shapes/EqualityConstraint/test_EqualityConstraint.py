# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.EqualityConstraint 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.EqualityConstraint
API 签名：EqualityConstraint(warn_only, source_pairs, derived_equalities, phantom_symbols, relaxed_sources)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空状态、约束或记录 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、SymPy 表达式及对应默认/显式参数 |
| 传参与不传参 | warn_only、source_pairs、derived_equalities、phantom_symbols、relaxed_sources 均为必传参数 |
| 等价类/边界值 | 已覆盖：phantom 根、宽松源与空约束；自环与重复等价对；独立分量；整数派生根 |
| 正常传参场景 | 已覆盖：并查集传递相等与派生表达式 |
| 异常传参场景 | 未覆盖：无稳定异常契约 |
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
from torch.fx.experimental.symbolic_shapes import EqualityConstraint


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_transitive_sources_and_derived_equalities(self):
        a, b, c, d, e, independent = [LocalSource(name) for name in ("a", "b", "c", "d", "e", "other")]
        constraint = EqualityConstraint(
            warn_only=False, source_pairs=[(a, b), (b, c)],
            derived_equalities=[(d, c, lambda x: x + 1), (e, d, lambda x: x - 1)],
            phantom_symbols=[], relaxed_sources=set(),
        )
        self.assertTrue(constraint.is_equal(a, c))
        self.assertTrue(constraint.is_equal(e, a))
        self.assertTrue(constraint.is_derived(d, a, lambda x: x + 1))
        self.assertFalse(constraint.is_equal(d, a))
        self.assertFalse(constraint.is_equal(a, independent))

    def test_phantom_root_with_relaxed_source(self):
        a, b = LocalSource("a"), LocalSource("b")
        phantom = sympy.Symbol("phantom", integer=True)
        constraint = EqualityConstraint(
            warn_only=True, source_pairs=[], derived_equalities=[(a, phantom, lambda x: 2 * x + 1)],
            phantom_symbols=[phantom], relaxed_sources={b},
        )
        self.assertTrue(constraint.is_equal(a, b))
        self.assertEqual(constraint._rewrite(a), 2 * phantom + 1)

    def test_empty_constraint_only_equates_identical_sources(self):
        a, b = LocalSource("a"), LocalSource("b")
        empty = EqualityConstraint(
            warn_only=False, source_pairs=[], derived_equalities=[], phantom_symbols=[], relaxed_sources=set(),
        )
        self.assertTrue(empty.is_equal(a, a))
        self.assertFalse(empty.is_equal(a, b))

    def test_duplicate_and_self_source_pairs_do_not_break_equivalence_classes(self):
        a, b = LocalSource("a"), LocalSource("b")
        constraint = EqualityConstraint(False, [(a, a), (a, b), (a, b)], [], [], set())
        self.assertTrue(constraint.is_equal(a, b))
        self.assertTrue(constraint.is_equal(b, a))

    def test_two_independent_source_components_stay_distinct(self):
        a, b, c, d = [LocalSource(name) for name in ("a", "b", "c", "d")]
        constraint = EqualityConstraint(False, [(a, b), (c, d)], [], [], set())
        self.assertTrue(constraint.is_equal(a, b))
        self.assertTrue(constraint.is_equal(c, d))
        self.assertFalse(constraint.is_equal(a, d))

    def test_derived_equalities_can_be_rooted_at_an_integer_constant(self):
        source, other = LocalSource("source"), LocalSource("other")
        constraint = EqualityConstraint(False, [], [(source, sympy.Integer(3), lambda x: 2 * x)], [], set())
        self.assertEqual(constraint._rewrite(source), 6)
        self.assertTrue(constraint.is_derived(source, other, lambda x: sympy.Integer(6)))


if __name__ == "__main__":
    run_tests()
