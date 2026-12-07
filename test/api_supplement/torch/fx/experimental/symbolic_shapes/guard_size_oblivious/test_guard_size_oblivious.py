# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.guard_size_oblivious 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.guard_size_oblivious
API 签名：guard_size_oblivious(expr) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | expr 为必传参数 |
| 等价类/边界值 | 已覆盖：非布尔输入；有提示符号条件；静态矛盾；弃用警告控制 |
| 正常传参场景 | 已覆盖：具体和符号布尔常量结果及弃用提醒 |
| 异常传参场景 | 已覆盖：AssertionError、FutureWarning；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import guard_size_oblivious, ShapeEnv
import sympy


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


    def test_deprecated_concrete_boolean_results(self):
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertTrue(guard_size_oblivious(True))
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertFalse(guard_size_oblivious(False))

    def test_symbolic_constant_is_evaluated(self):
        env = self._env()
        with unittest.TestCase.assertWarns(self, FutureWarning):
            self.assertTrue(guard_size_oblivious(env.create_symboolnode(sympy.true)))

    def test_invalid_input_is_rejected(self):
        with unittest.TestCase.assertWarns(self, FutureWarning):
            with self.assertRaises(AssertionError):
                guard_size_oblivious(1)

    def test_backed_predicate_uses_its_concrete_truth_value(self):
        from torch.fx.experimental.symbolic_shapes import guard_size_oblivious as target
        import warnings
        env = self._env()
        value = env.create_unspecified_symint_and_symbol(5, LocalSource("size"), DimDynamic.DYNAMIC)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertTrue(target(value > 3))

    def test_static_contradiction_remains_false(self):
        from torch.fx.experimental.symbolic_shapes import guard_size_oblivious as target
        import warnings
        env = self._env()
        value = env.create_unbacked_symint()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertFalse(target(value < value))
        self.assertEqual(env.guards, [])

    def test_deprecation_warning_can_be_promoted_to_an_error(self):
        from torch.fx.experimental.symbolic_shapes import guard_size_oblivious as target
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                target(True)


if __name__ == "__main__":
    run_tests()
