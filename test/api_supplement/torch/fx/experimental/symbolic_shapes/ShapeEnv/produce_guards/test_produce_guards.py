# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.produce_guards 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.produce_guards
API 签名：ShapeEnv.produce_guards(self, *args, **kwargs) -> list[str]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | 使用位置实参，并验证 source_ref、guards、ignore_static 等关键字的转发 |
| 等价类/边界值 | 已覆盖：过滤 guard、来源命名、多输入关系、静态形状、上下文及简化选项转发 |
| 正常传参场景 | 已覆盖：真实 guard 序列化后对有效/无效运行时值求值 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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

    def test_produce_guards_generated_guards_accept_and_reject_runtime_values(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        guards = env.produce_guards([value], [LocalSource("t0")])
        self.assertTrue(guards)
        expression = " and ".join(guards)
        self.assertTrue(env.evaluate_guards_expression(expression, [7]))
        self.assertFalse(env.evaluate_guards_expression(expression, [2]))

    def test_empty_inputs_emit_no_guards(self):
        env = self._env()
        self.assertEqual(env.produce_guards([], []), [])

    def test_one_source_is_required_for_each_placeholder(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        with self.assertRaises(AssertionError):
            env.produce_guards([value], [])

    def test_guards_relate_two_runtime_inputs(self):
        env = self._env()
        left, right = self._backed(env, 9, "t0"), self._backed(env, 5, "t1")
        self.assertTrue(bool(left > right))
        expression = " and ".join(env.produce_guards([left, right], [LocalSource("t0"), LocalSource("t1")]))
        self.assertTrue(env.evaluate_guards_expression(expression, [8, 3]))
        self.assertFalse(env.evaluate_guards_expression(expression, [3, 8]))

    def test_static_tensor_dimensions_can_be_included_explicitly(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        env = self._env()
        mode = FakeTensorMode(shape_env=env)
        fake = mode.from_tensor(torch.empty((2, 3)), static_shapes=True)
        expression = " and ".join(env.produce_guards([fake], [LocalSource("t0")], ignore_static=False))
        self.assertTrue(expression)
        self.assertTrue(env.evaluate_guards_expression(expression, [torch.empty((2, 3))]))
        self.assertFalse(env.evaluate_guards_expression(expression, [torch.empty((4, 3))]))

    def test_repeated_production_does_not_add_new_guards(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        before = list(env.guards)
        first = env.produce_guards([value], [LocalSource("t0")])
        second = env.produce_guards([value], [LocalSource("t0")])
        self.assertEqual(first, second)
        self.assertEqual(env.guards, before)

    def test_empty_guard_selection_removes_the_recorded_parity_condition(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value % 2 == 1))
        exprs = env.produce_guards([value], [LocalSource("t0")], guards=[])
        self.assertTrue(all(env.evaluate_guards_expression(expr, [2]) for expr in exprs))

    def test_custom_source_reference_is_used_in_generated_guard(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        exprs = env.produce_guards([value], [LocalSource("t0")], source_ref=lambda src: "guard_input")
        self.assertTrue(any("guard_input" in expr for expr in exprs))
        self.assertTrue(all(eval(expr, {"__builtins__": {}}, {"guard_input": 7}) for expr in exprs))
        self.assertFalse(all(eval(expr, {"__builtins__": {}}, {"guard_input": 2}) for expr in exprs))

    def test_verbose_options_are_forwarded_with_python_output_language(self):
        from unittest.mock import patch
        from torch.fx.experimental.symbolic_shapes import EqualityConstraint, SymIntSymbolicContext

        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        equalities = EqualityConstraint(warn_only=False, source_pairs=[], derived_equalities=[],
                                        phantom_symbols=[], relaxed_sources=set())
        options = {"input_contexts": [SymIntSymbolicContext(None)], "equalities_inputs": equalities, "_simplified": True}
        inputs, sources = [value], [LocalSource("t0")]
        with patch.object(env, "produce_guards_verbose", wraps=env.produce_guards_verbose) as verbose:
            exprs = env.produce_guards(inputs, sources, **options)
        verbose.assert_called_once_with(inputs, sources, **options, langs=("python",))
        self.assertFalse(all(env.evaluate_guards_expression(expr, [2]) for expr in exprs))


if __name__ == "__main__":
    run_tests()
