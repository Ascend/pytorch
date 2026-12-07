# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ConvertIntKey 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ConvertIntKey
API 签名：ConvertIntKey()

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：符号 bool 无 guard 转换；析取真值表；合取条件；取反条件；无额外 guard |
| 正常传参场景 | 已覆盖：具体 bool 转整数及 KeyPath 字符串 |
| 异常传参场景 | 不适用：有效的策略或记录值 |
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

from torch.fx.experimental.symbolic_shapes import ConvertIntKey
from torch.fx.experimental.symbolic_shapes import ShapeEnv


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_python_booleans_convert_to_exact_integers(self):
        key = ConvertIntKey()
        self.assertEqual(key.get(True), 1)
        self.assertEqual(key.get(False), 0)
        self.assertIs(type(key.get(False)), int)

    def test_key_string_identifies_the_conversion(self):
        key = ConvertIntKey()
        self.assertEqual(str(key), ".cast_symbool_to_symint_guardless()")

    def test_symbolic_key_preserves_guardless_boolean_expression(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        result = ConvertIntKey().get(value > 3)
        self.assertIsInstance(result, torch.SymInt)
        self.assertEqual(result.node.expr.subs(value.node.expr, 5), 1)
        self.assertEqual(result.node.expr.subs(value.node.expr, 2), 0)
        self.assertEqual(env.guards, [])

    def test_disjunction_preserves_the_boolean_truth_table_without_guards(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        result = ConvertIntKey().get((left > 2) | (right < 5))
        self.assertIsInstance(result, torch.SymInt)
        for left_value, right_value, expected in ((3, 6, 1), (1, 4, 1), (1, 6, 0), (3, 4, 1)):
            with self.subTest(left=left_value, right=right_value):
                self.assertEqual(result.node.expr.subs({left.node.expr: left_value, right.node.expr: right_value}), expected)
        self.assertEqual(env.guards, [])

    def test_compound_boolean_keeps_all_source_dependencies(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        result = ConvertIntKey().get((left > 2) & (right < 5))
        self.assertEqual(result.node.expr.subs({left.node.expr: 3, right.node.expr: 4}), 1)
        self.assertEqual(result.node.expr.subs({left.node.expr: 3, right.node.expr: 6}), 0)
        self.assertEqual(env.guards, [])

    def test_negated_boolean_conversion_reverses_the_integer_results(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        result = ConvertIntKey().get(torch.sym_not(value > 2))
        self.assertEqual(result.node.expr.subs(value.node.expr, 3), 0)
        self.assertEqual(result.node.expr.subs(value.node.expr, 1), 1)
        self.assertEqual(env.guards, [])


if __name__ == "__main__":
    run_tests()
