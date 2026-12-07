# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.cast_symbool_to_symint_guardless 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.cast_symbool_to_symint_guardless
API 签名：cast_symbool_to_symint_guardless(symbool) -> int | torch.SymInt

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | symbool 为必传参数 |
| 等价类/边界值 | 已覆盖：符号布尔转换无新增 guard；析取真值表；合取布尔依赖；布尔取反 |
| 正常传参场景 | 已覆盖：True/False 到 1/0 的精确类型和值 |
| 异常传参场景 | 不适用：有效符号输入的确定结果 |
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

from torch.fx.experimental.symbolic_shapes import cast_symbool_to_symint_guardless, ShapeEnv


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


    def test_python_boolean_maps_to_exact_integer(self):
        self.assertEqual(cast_symbool_to_symint_guardless(True), 1)
        self.assertEqual(cast_symbool_to_symint_guardless(False), 0)
        self.assertIs(type(cast_symbool_to_symint_guardless(True)), int)

    def test_symbolic_conversion_keeps_expression_and_no_guards(self):
        env = self._env()
        value = env.create_unbacked_symint()
        before = list(env.guards)
        converted = cast_symbool_to_symint_guardless(value > 3)
        self.assertIsInstance(converted, torch.SymInt)
        self.assertEqual(converted.node.expr.subs(value.node.expr, 5), 1)
        self.assertEqual(converted.node.expr.subs(value.node.expr, 2), 0)
        self.assertEqual(env.guards, before)

    def test_disjunction_conversion_preserves_all_boolean_combinations(self):
        from torch.fx.experimental.symbolic_shapes import cast_symbool_to_symint_guardless as target
        env = self._env()
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        converted = target((left > 2) | (right < 5))
        self.assertIsInstance(converted, torch.SymInt)
        for left_value, right_value, expected in ((3, 6, 1), (1, 4, 1), (1, 6, 0), (3, 4, 1)):
            with self.subTest(left=left_value, right=right_value):
                self.assertEqual(converted.node.expr.subs({left.node.expr: left_value, right.node.expr: right_value}), expected)
        self.assertEqual(env.guards, [])

    def test_compound_boolean_conversion_keeps_both_symbol_dependencies(self):
        from torch.fx.experimental.symbolic_shapes import cast_symbool_to_symint_guardless as target
        env = self._env()
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        converted = target((left > 2) & (right < 5))
        expression = converted.node.expr
        self.assertEqual(expression.subs({left.node.expr: 3, right.node.expr: 4}), 1)
        self.assertEqual(expression.subs({left.node.expr: 1, right.node.expr: 4}), 0)
        self.assertEqual(expression.subs({left.node.expr: 3, right.node.expr: 7}), 0)
        self.assertEqual(env.guards, [])

    def test_negated_predicate_reverses_zero_and_one_without_guarding(self):
        from torch.fx.experimental.symbolic_shapes import cast_symbool_to_symint_guardless as target
        env = self._env()
        value = env.create_unbacked_symint()
        converted = target(torch.sym_not(value > 2))
        self.assertEqual(converted.node.expr.subs(value.node.expr, 3), 0)
        self.assertEqual(converted.node.expr.subs(value.node.expr, 1), 1)
        self.assertEqual(env.guards, [])


if __name__ == "__main__":
    run_tests()
