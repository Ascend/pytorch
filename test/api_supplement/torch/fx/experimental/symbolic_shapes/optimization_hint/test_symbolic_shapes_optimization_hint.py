# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.optimization_hint 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.optimization_hint
API 签名：optimization_hint(a, fallback=None) -> int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | fallback 省略、显式 None、零及非零值 |
| 等价类/边界值 | 已覆盖：无 hint fallback 不安装 guard；提示优先；零回退值；显式 None 使用配置估计值 |
| 正常传参场景 | 已覆盖：具体和带 hint 的表达式优化提示 |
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

from torch.fx.experimental.symbolic_shapes import optimization_hint, ShapeEnv
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import DimDynamic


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

    def test_concrete_integer_is_its_own_hint(self):
        self.assertEqual(optimization_hint(-3), -3)

    def test_backed_expression_uses_its_hint_without_guards(self):
        env = self._env()
        value = env.create_unspecified_symint_and_symbol(5, LocalSource("value"), DimDynamic.DYNAMIC)
        self.assertEqual(optimization_hint(value + 2), 7)
        self.assertEqual(env.guards, [])

    def test_unbacked_expression_uses_explicit_fallback(self):
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertEqual(optimization_hint(value, fallback=11), 11)
        self.assertEqual(env.guards, [])

    def test_boolean_is_not_an_optimization_size(self):
        with self.assertRaises(AssertionError):
            optimization_hint(True)

    def test_backed_hint_takes_precedence_over_explicit_fallback(self):
        from torch.fx.experimental.symbolic_shapes import optimization_hint as target
        env = self._env()
        value = env.create_unspecified_symint_and_symbol(5, LocalSource("size"), DimDynamic.DYNAMIC)
        self.assertEqual(target(value + 2, fallback=99), 7)
        self.assertEqual(env.guards, [])

    def test_zero_fallback_is_a_valid_optimization_estimate(self):
        from torch.fx.experimental.symbolic_shapes import optimization_hint as target
        env = self._env()
        self.assertEqual(target(env.create_unbacked_symint(), fallback=0), 0)
        self.assertEqual(env.guards, [])

    def test_explicit_none_uses_the_configured_optimization_fallback(self):
        from torch.fx.experimental.symbolic_shapes import optimization_hint as target
        from torch._inductor import config
        env = self._env()
        with config.patch(unbacked_symint_fallback=23):
            self.assertEqual(target(env.create_unbacked_symint(), fallback=None), 23)
        self.assertEqual(env.guards, [])


if __name__ == "__main__":
    run_tests()
