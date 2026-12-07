# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.guard_float 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.guard_float
API 签名：guard_float(a) -> float

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | a 为必传参数 |
| 等价类/边界值 | 已覆盖：整数不隐式当作 float 接受；非有限浮点；负零符号；无提示浮点不能建立具体 guard |
| 正常传参场景 | 已覆盖：正、负、零浮点值和符号浮点 hint |
| 异常传参场景 | 已覆盖：AssertionError、GuardOnDataDependentSymNode；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import guard_float, ShapeEnv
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

    def test_guard_float_positive_negative_and_zero_python_floats(self):
        for value in (0.0, 2.5, -3.25):
            with self.subTest(value=value):
                self.assertEqual(guard_float(value), value)
                self.assertIs(type(guard_float(value)), float)

    def test_backed_symbolic_float_is_guarded(self):
        env = self._env()
        expression = env.create_unspecified_symbol(2.5, LocalSource("scalar"))
        value = env.create_symfloatnode(expression, hint=2.5)
        self.assertEqual(guard_float(value), 2.5)

    def test_integer_is_not_a_float(self):
        with self.assertRaises(AssertionError):
            guard_float(2)

    def test_nonfinite_python_floats_preserve_their_classification(self):
        from torch.fx.experimental.symbolic_shapes import guard_float as target
        import math
        self.assertTrue(math.isnan(target(float("nan"))))
        self.assertTrue(target(float("inf")) == float("inf"))
        self.assertTrue(target(float("-inf")) == float("-inf"))

    def test_negative_zero_retains_its_sign(self):
        from torch.fx.experimental.symbolic_shapes import guard_float as target
        import math
        result = target(-0.0)
        self.assertEqual(result, 0.0)
        self.assertEqual(math.copysign(1.0, result), -1.0)

    def test_unbacked_float_cannot_be_used_as_a_concrete_guard(self):
        from torch.fx.experimental.symbolic_shapes import guard_float as target
        from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
        env = self._env()
        with self.assertRaises(GuardOnDataDependentSymNode):
            target(env.create_unbacked_symfloat())


if __name__ == "__main__":
    run_tests()
