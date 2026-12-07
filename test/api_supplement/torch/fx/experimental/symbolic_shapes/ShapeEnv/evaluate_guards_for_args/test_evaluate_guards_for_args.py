# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_for_args 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.ShapeEnv.evaluate_guards_for_args
API 签名：ShapeEnv.evaluate_guards_for_args(self, placeholders, args, *, ignore_static=True) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空 guard、空参数或无替换状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、Source、符号表达式和具体 hint；详见本文件场景 |
| 传参与不传参 | ignore_static 省略及显式开关，验证尺寸变化能否通过守卫 |
| 等价类/边界值 | 已覆盖：空输入及相关显式选项；多参数关系；静态 Tensor 形状策略；求值不增加 guard |
| 正常传参场景 | 已覆盖：真实 guard 序列化后对有效/无效运行时值求值 |
| 异常传参场景 | 不适用：有效 placeholder 和参数序列 |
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


    def test_generated_guards_accept_and_reject_runtime_values(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        self.assertTrue(env.evaluate_guards_for_args([value], [7]))
        self.assertTrue(env.evaluate_guards_for_args([value], [5]))
        self.assertFalse(env.evaluate_guards_for_args([value], [2]))

    def test_empty_runtime_input_satisfies_empty_guards(self):
        env = self._env()
        self.assertTrue(env.evaluate_guards_for_args([], []))

    def test_guards_can_relate_two_runtime_arguments(self):
        env = self._env()
        left, right = self._backed(env, 9, "t0"), self._backed(env, 5, "t1")
        self.assertTrue(bool(left > right))
        self.assertTrue(env.evaluate_guards_for_args([left, right], [8, 3]))
        self.assertFalse(env.evaluate_guards_for_args([left, right], [3, 8]))

    def test_static_tensor_shape_checking_respects_ignore_static_option(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        env = self._env()
        mode = FakeTensorMode(shape_env=env)
        fake = mode.from_tensor(torch.empty((2, 3)), static_shapes=True)
        self.assertTrue(env.evaluate_guards_for_args([fake], [torch.empty((4, 3))], ignore_static=True))
        self.assertFalse(env.evaluate_guards_for_args([fake], [torch.empty((4, 3))], ignore_static=False))

    def test_evaluating_runtime_arguments_does_not_install_additional_guards(self):
        env = self._env()
        value = self._backed(env, 7, "t0")
        self.assertTrue(bool(value > 3))
        before = list(env.guards)
        env.evaluate_guards_for_args([value], [7])
        env.evaluate_guards_for_args([value], [2])
        self.assertEqual(env.guards, before)


if __name__ == "__main__":
    run_tests()
