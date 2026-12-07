# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.DimDynamic 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.DimDynamic
API 签名：DimDynamic(value) -> DimDynamic

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | 按枚举值构造或按成员名查找；成员查找没有可选入参 |
| 等价类/边界值 | 已覆盖：策略区分与非法枚举值；静态、动态、无提示策略的真实符号分配结果 |
| 正常传参场景 | 已覆盖：全部 5 个策略名称、值和反查 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import DimDynamic


from torch.fx.experimental.symbolic_shapes import ShapeEnv

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_dimdynamic_policy_names_values_and_roundtrip(self):
        policies = {"DYNAMIC": 0, "DUCK": 1, "STATIC": 2, "UNBACKED": 3, "INFER_STRIDE": 4}
        self.assertEqual({item.name: item.value for item in DimDynamic}, policies)
        for name, value in policies.items():
            with self.subTest(name=name):
                self.assertIs(DimDynamic(value), DimDynamic[name])

    def test_unknown_policy_value_is_rejected(self):
        with self.assertRaises(ValueError):
            DimDynamic(99)

    def test_static_policy_creates_a_constant_instead_of_a_new_symbol(self):
        from torch._dynamo.source import LocalSource
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unspecified_symbol(7, LocalSource("static"), DimDynamic.STATIC)
        self.assertEqual(value, 7)
        self.assertEqual(value.free_symbols, set())

    def test_dynamic_policy_keeps_equal_hints_as_independent_symbols(self):
        from torch._dynamo.source import LocalSource
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        left = env.create_unspecified_symbol(7, LocalSource("left"), DimDynamic.DYNAMIC)
        right = env.create_unspecified_symbol(7, LocalSource("right"), DimDynamic.DYNAMIC)
        self.assertNotEqual(left, right)
        self.assertEqual(env.guarding_hint_or_throw(left), 7)
        self.assertEqual(env.guarding_hint_or_throw(right), 7)

    def test_unbacked_policy_does_not_register_a_guarding_hint(self):
        from torch._dynamo.source import LocalSource
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unspecified_symbol(7, LocalSource("unbacked"), DimDynamic.UNBACKED)
        self.assertIn(value, env.unbacked_inputs)
        self.assertNotIn(value, env.backed_var_to_val)


if __name__ == "__main__":
    run_tests()
