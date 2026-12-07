# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.sym_eq 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.sym_eq
API 签名：sym_eq(x, y) -> BoolLikeType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | x、y 均为必传参数 |
| 等价类/边界值 | 已覆盖：长度不等、空序列与无 guard 构造；多个符号叶子；嵌套长度不符；标量与序列类型边界 |
| 正常传参场景 | 已覆盖：嵌套 list/tuple 和符号相等表达式 |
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

from torch.fx.experimental.symbolic_shapes import sym_eq, ShapeEnv
import sympy


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _env(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        return env

    def test_list_and_tuple_with_equal_contents_match(self):
        self.assertTrue(sym_eq([2, (3, 4)], (2, [3, 4])))

    def test_unequal_leaf_breaks_equality(self):
        self.assertFalse(sym_eq([2, 3], [2, 4]))

    def test_different_sequence_lengths_do_not_match(self):
        self.assertFalse(sym_eq([2], [2, 3]))

    def test_empty_sequences_are_equal(self):
        self.assertTrue(sym_eq([], ()))

    def test_symbolic_sequence_comparison_is_unguarded(self):
        env = self._env()
        value = env.create_unbacked_symint()
        before = list(env.guards)
        result = sym_eq([value, 3], (5, 3))
        self.assertIsInstance(result, torch.SymBool)
        self.assertEqual(result.node.expr.subs(value.node.expr, 5), sympy.true)
        self.assertEqual(result.node.expr.subs(value.node.expr, 6), sympy.false)
        self.assertEqual(env.guards, before)

    def test_floating_point_comparison_is_rejected(self):
        with self.assertRaises(AssertionError):
            sym_eq(2.0, 2.0)

    def test_multiple_symbolic_leaves_form_an_unguarded_conjunction(self):
        from torch.fx.experimental.symbolic_shapes import sym_eq as target
        env = self._env()
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        result = target([left, (right,)], [2, (3,)])
        self.assertEqual(result.node.expr.subs({left.node.expr: 2, right.node.expr: 3}), sympy.true)
        self.assertEqual(result.node.expr.subs({left.node.expr: 2, right.node.expr: 4}), sympy.false)
        self.assertEqual(env.guards, [])

    def test_nested_length_mismatch_is_false_without_guarding_a_symbol(self):
        from torch.fx.experimental.symbolic_shapes import sym_eq as target
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertFalse(target([value, (1,)], [value, (1, 2)]))
        self.assertEqual(env.guards, [])

    def test_scalar_and_sequence_inputs_are_not_interchangeable(self):
        from torch.fx.experimental.symbolic_shapes import sym_eq as target
        with self.assertRaises(AssertionError):
            target(3, [3])


if __name__ == "__main__":
    run_tests()
