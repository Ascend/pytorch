# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.sym_node.to_node 接口功能正确性
API 名称：torch.fx.experimental.sym_node.to_node
API 签名：to_node(self, num) -> SymNode

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的零尺寸或 rank 不匹配；专用布局不构造无意义的零 rank |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：整数与符号尺寸、步长列表及显式参数 |
| 传参与不传参 | num 为必传参数 |
| 等价类/边界值 | 已覆盖：已有符号节点和不支持对象；符号布尔类型；符号浮点的环境身份；整数子类的运算分派 |
| 正常传参场景 | 已覆盖：整数、浮点和布尔节点转换及上下文 |
| 异常传参场景 | 不适用：不支持的对象显式返回 NotImplemented |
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

from torch.fx.experimental.sym_node import to_node
import sympy
from torch.fx.experimental.symbolic_shapes import ShapeEnv


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_concrete_values_keep_type_and_shape_environment(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        node = env.create_unbacked_symint().node
        for value, expression in ((3, sympy.Integer(3)), (2.5, sympy.Float(2.5)), (False, sympy.false)):
            with self.subTest(value=value):
                actual = to_node(node, value)
                self.assertEqual(actual.expr, expression)
                self.assertIs(actual.shape_env, env)

    def test_existing_symbolic_integer_node_is_reused(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        self.assertIs(to_node(value.node, value), value.node)

    def test_unsupported_object_defers_conversion(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        self.assertIs(to_node(value.node, object()), NotImplemented)

    def test_symbolic_boolean_is_not_rewrapped_as_an_integer(self):
        from torch.fx.experimental.sym_node import to_node as target
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        integer = env.create_unbacked_symint()
        predicate = integer > 1
        result = target(integer.node, predicate)
        self.assertIs(result, predicate.node)
        self.assertIs(result.pytype, bool)

    def test_symbolic_float_keeps_its_existing_environment(self):
        from torch.fx.experimental.sym_node import to_node as target
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        left, right = ShapeEnv(), ShapeEnv()
        self.addCleanup(left.cleanup)
        self.addCleanup(right.cleanup)
        floating = right.create_unbacked_symfloat()
        result = target(left.create_unbacked_symint().node, floating)
        self.assertIs(result, floating.node)
        self.assertIs(result.shape_env, right)

    def test_integer_subclass_defers_to_python_reflected_operation(self):
        from torch.fx.experimental.sym_node import to_node as target
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)

        class IntegerSubclass(int):
            pass
        self.assertIs(target(env.create_unbacked_symint().node, IntegerSubclass(3)), NotImplemented)


if __name__ == "__main__":
    run_tests()
