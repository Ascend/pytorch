# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.StrictMinMaxConstraint 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.StrictMinMaxConstraint
API 签名：StrictMinMaxConstraint(warn_only, vr)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | warn_only、vr 均为必传参数 |
| 等价类/边界值 | 已覆盖：静态值不满足约束及冻结字段；闭区间上下边界；越界提示 |
| 正常传参场景 | 已覆盖：闭区间字段和退化区间的实际 ShapeEnv 专化 |
| 异常传参场景 | 已覆盖：ConstraintViolationError、FrozenInstanceError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint
from dataclasses import FrozenInstanceError
from torch._dynamo.source import LocalSource
from torch.utils._sympy.value_ranges import ValueRanges
from torch.fx.experimental.symbolic_shapes import ShapeEnv, ConstraintViolationError


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_record_retains_the_inclusive_range(self):
        constraint = StrictMinMaxConstraint(warn_only=False, vr=ValueRanges(2, 8))
        self.assertEqual((constraint.vr.lower, constraint.vr.upper), (2, 8))
        self.assertFalse(constraint.warn_only)

    def test_singleton_range_specializes_a_matching_hint(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        fixed = StrictMinMaxConstraint(warn_only=False, vr=ValueRanges(4, 4))
        symbol = env.create_unspecified_symbol(4, LocalSource("size"), constraint_dim=fixed)
        self.assertEqual(symbol, 4)

    def test_static_constraint_mismatch_is_rejected(self):
        constraint = StrictMinMaxConstraint(warn_only=True, vr=ValueRanges(4, 4))
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        with self.assertRaises(ConstraintViolationError):
            env.create_unspecified_symbol(5, LocalSource("size"), constraint_dim=constraint)

    def test_constraint_record_is_frozen(self):
        constraint = StrictMinMaxConstraint(warn_only=True, vr=ValueRanges(4, 4))
        with self.assertRaises(FrozenInstanceError):
            constraint.warn_only = False

    def test_interval_constraint_accepts_its_inclusive_lower_bound(self):
        constraint = StrictMinMaxConstraint(False, ValueRanges(2, 8))
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        symbol = env.create_unspecified_symbol(2, LocalSource("lower"), constraint_dim=constraint)
        self.assertEqual(env.guarding_hint_or_throw(symbol), 2)

    def test_interval_constraint_accepts_its_inclusive_upper_bound(self):
        constraint = StrictMinMaxConstraint(False, ValueRanges(2, 8))
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        symbol = env.create_unspecified_symbol(8, LocalSource("upper"), constraint_dim=constraint)
        self.assertEqual(env.guarding_hint_or_throw(symbol), 8)

    def test_interval_constraint_rejects_an_out_of_range_hint(self):
        constraint = StrictMinMaxConstraint(False, ValueRanges(2, 8))
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        with self.assertRaises(ConstraintViolationError):
            env.create_unspecified_symbol(9, LocalSource("outside"), constraint_dim=constraint)


if __name__ == "__main__":
    run_tests()
