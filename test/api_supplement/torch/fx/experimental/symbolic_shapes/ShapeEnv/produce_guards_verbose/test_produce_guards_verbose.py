# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.produce_guards_verbose 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.produce_guards_verbose
API 签名：ShapeEnv.produce_guards_verbose(self, placeholders, sources, source_ref=lambda n: n.name, *, guards=None,
    input_contexts=None, equalities_inputs=None, _simplified=False, ignore_static=True, langs=('python',
    'verbose_python')) -> list[_ShapeGuardsHelper]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空输入、guards=None/空/非空、contexts/equalities=None/对象 |
| 枚举选项 | Python、带说明的 Python、C++ 以及未知语言 |
| 参数类型 | SymInt、静态 FakeTensor，字符串及 LocalSource，显式来源命名函数 |
| 传参与不传参 | 默认输出语言；显式来源、守卫列表、输入上下文、等式及简化选项 |
| 等价类/边界值 | 相邻边界 3/4、奇偶守卫、静态维度变化、来源或上下文数量不匹配 |
| 正常传参场景 | 真实 guard 序列化后对有效/无效运行时值求值 |
| 异常传参场景 | 来源数量不符、未知语言、输入维度等式不成立 |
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

    def _guard_input(self):
        env = self._env()
        source = LocalSource("t0")
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        return env, value, source

    def _accepts(self, env, group, value):
        return all(env.evaluate_guards_expression(expr, [value]) for expr in group.exprs)

    def _static_guards(self, *, ignore_static, simplified=False):
        from torch._subclasses.fake_tensor import FakeTensorMode

        env = self._env()
        sample = torch.ones(2, 3, device=self.device)
        fake = FakeTensorMode(shape_env=env).from_tensor(sample, static_shapes=True)
        result = env.produce_guards_verbose([fake], [LocalSource("t0")], langs=("python",),
                                            ignore_static=ignore_static, _simplified=simplified)
        return env, result[0]

    def test_default_languages_describe_the_same_runtime_bound(self):
        env, value, source = self._guard_input()
        ordinary, verbose = env.produce_guards_verbose([value], [source])
        for group in (ordinary, verbose):
            self.assertTrue(self._accepts(env, group, 4))
            self.assertFalse(self._accepts(env, group, 3))

    def test_empty_placeholders_emit_no_expressions(self):
        group, = self._env().produce_guards_verbose([], [], langs=("python",))
        self.assertEqual(group.exprs, [])

    def test_source_count_must_match_placeholder_count(self):
        env, value, _ = self._guard_input()
        with self.assertRaises(AssertionError):
            env.produce_guards_verbose([value], [])

    def test_source_ref_names_the_value_in_python_guards(self):
        env, value, source = self._guard_input()
        calls = []

        def name(item):
            calls.append(item)
            return "guard_input"

        group, = env.produce_guards_verbose([value], [source], name, langs=("python",))
        self.assertIn(source, calls)
        for current, expected in ((3, False), (4, True)):
            actual = all(eval(expr, {"__builtins__": {}}, {"guard_input": current}) for expr in group.exprs)
            self.assertEqual(actual, expected)

    def test_cpp_guard_uses_the_symbol_bound_to_its_source(self):
        import re

        env, value, source = self._guard_input()
        group, = env.produce_guards_verbose([value], [source], langs=("cpp",))
        name = str(group.source_to_symbol[source])
        expressions = [re.sub(r"(?<=\d)L\b", "", expr) for expr in group.exprs]
        for current, expected in ((3, False), (4, True)):
            actual = all(eval(expr, {"__builtins__": {}}, {name: current}) for expr in expressions)
            self.assertEqual(actual, expected)

    def test_unknown_guard_language_is_rejected(self):
        env, value, source = self._guard_input()
        with self.assertRaisesRegex(NotImplementedError, "Unknown lang"):
            env.produce_guards_verbose([value], [source], langs=("invalid",))

    def test_explicit_guard_list_controls_the_parity_check(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value % 2 == 1))
        options = dict(langs=("python",))
        for guards, accepts_even in ((None, False), (list(env.guards), False), ([], True)):
            with self.subTest(guards=guards):
                group, = env.produce_guards_verbose([value], [LocalSource("t0")], guards=guards, **options)
                self.assertEqual(self._accepts(env, group, 6), accepts_even)
                self.assertTrue(self._accepts(env, group, 7))

    def test_explicit_context_resolves_a_symbolic_scalar_source(self):
        from torch.fx.experimental.symbolic_shapes import SymIntSymbolicContext

        env, value, _ = self._guard_input()
        for contexts in (None, [None], [SymIntSymbolicContext(None)]):
            with self.subTest(contexts=contexts):
                group, = env.produce_guards_verbose([value], ["t0"], input_contexts=contexts, langs=("python",))
                self.assertFalse(self._accepts(env, group, 3))
                self.assertTrue(self._accepts(env, group, 4))

    def test_context_count_must_match_placeholder_count(self):
        env, value, source = self._guard_input()
        with self.assertRaisesRegex(AssertionError, "len"):
            env.produce_guards_verbose([value], [source], input_contexts=[])

    def test_static_tensor_shapes_are_checked_only_when_requested(self):
        changed = torch.ones(4, 3, device=self.device)
        for ignore_static in (False, True):
            env, group = self._static_guards(ignore_static=ignore_static)
            self.assertEqual(self._accepts(env, group, changed), ignore_static)

    def test_simplification_removes_static_input_guards(self):
        changed = torch.ones(4, 3, device=self.device)
        for simplified in (False, True):
            env, group = self._static_guards(ignore_static=False, simplified=simplified)
            self.assertEqual(self._accepts(env, group, changed), simplified)

    def _equality_inputs(self, second_size):
        from torch._dynamo.source import TensorProperty, TensorPropertySource
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import EqualityConstraint

        env = self._env()
        mode = FakeTensorMode(shape_env=env)
        tensors = [mode.from_tensor(torch.ones(n, device=self.device), static_shapes=True) for n in (3, second_size)]
        sources = [LocalSource("t0"), LocalSource("t1")]
        dims = [TensorPropertySource(src, TensorProperty.SIZE, 0) for src in sources]
        equalities = EqualityConstraint(warn_only=False, source_pairs=[tuple(dims)], derived_equalities=[],
                                        phantom_symbols=[], relaxed_sources=set())
        return env, tensors, sources, equalities

    def test_input_equality_accepts_matching_dimensions(self):
        env, tensors, sources, equalities = self._equality_inputs(3)
        group, = env.produce_guards_verbose(tensors, sources, equalities_inputs=equalities,
                                            ignore_static=False, langs=("python",))
        for second_size in (3, 5):
            values = [torch.ones(n, device=self.device) for n in (3, second_size)]
            self.assertEqual(all(env.evaluate_guards_expression(expr, values) for expr in group.exprs), second_size == 3)

    def test_conflicting_input_equality_is_rejected(self):
        from torch.fx.experimental.symbolic_shapes import ConstraintViolationError

        env, tensors, sources, equalities = self._equality_inputs(5)
        with self.assertRaises(ConstraintViolationError):
            env.produce_guards_verbose(tensors, sources, equalities_inputs=equalities, langs=("python",))


if __name__ == "__main__":
    run_tests()
