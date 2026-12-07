# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.is_concrete_float 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.is_concrete_float
API 签名：is_concrete_float(a) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | a 为必传参数 |
| 等价类/边界值 | 已覆盖：符号浮点表达式和非法整数；无提示浮点；非有限具体值；符号整数类型错误 |
| 正常传参场景 | 已覆盖：Python float 与 SymFloat 常量 |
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

from torch.fx.experimental.symbolic_shapes import is_concrete_float, ShapeEnv
import sympy
from torch.fx.experimental.sym_node import SymNode
from torch._dynamo.source import LocalSource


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


    def test_finite_python_floats_are_concrete(self):
        self.assertTrue(is_concrete_float(0.0))
        self.assertTrue(is_concrete_float(-2.5))

    def test_constant_symbolic_float_is_concrete(self):
        env = self._env()
        constant = torch.SymFloat(SymNode(sympy.Float(2.5), env, float, 2.5))
        self.assertTrue(is_concrete_float(constant))

    def test_backed_float_expression_is_not_concrete(self):
        env = self._env()
        expression = env.create_unspecified_symbol(2.5, LocalSource("scalar"))
        value = env.create_symfloatnode(expression, hint=2.5)
        self.assertFalse(is_concrete_float(value))

    def test_integer_input_is_rejected(self):
        with self.assertRaises(AssertionError):
            is_concrete_float(2)

    def test_unbacked_symbolic_float_is_not_concrete(self):
        from torch.fx.experimental.symbolic_shapes import is_concrete_float as target
        env = self._env()
        self.assertFalse(target(env.create_unbacked_symfloat()))
        self.assertEqual(env.guards, [])

    def test_nonfinite_python_floats_are_still_concrete(self):
        from torch.fx.experimental.symbolic_shapes import is_concrete_float as target
        self.assertTrue(target(float("nan")))
        self.assertTrue(target(float("inf")))

    def test_symbolic_integer_is_not_a_floating_point_input(self):
        from torch.fx.experimental.symbolic_shapes import is_concrete_float as target
        env = self._env()
        with self.assertRaises(AssertionError):
            target(env.create_unbacked_symint())


if __name__ == "__main__":
    run_tests()
