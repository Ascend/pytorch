# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.TrackedFake 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.TrackedFake
API 签名：TrackedFake(fake, source, symbolic_context)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | fake、source、symbolic_context 均为必传参数 |
| 等价类/边界值 | 已覆盖：不同 FakeTensor/Source，context 不参与相等性；不同来源的跟踪项；无提示 SymInt/SymFloat 的记录行为 |
| 正常传参场景 | 已覆盖：同一 FakeTensor、同名 Source 的相等和哈希行为 |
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

from torch.fx.experimental.symbolic_shapes import TrackedFake
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import SymbolicContext


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_same_fake_and_source_name_define_equality_and_hash(self):
        mode = FakeTensorMode()
        with mode:
            fake = torch.empty(2, 3)
        first = TrackedFake(fake, LocalSource("tensor"), None)
        same = TrackedFake(fake, LocalSource("tensor"), SymbolicContext())
        self.assertEqual(first, same)
        self.assertEqual({first: "tracked"}[same], "tracked")
        self.assertIs(first.fake, fake)

    def test_distinct_fake_tensors_have_distinct_tracking_entries(self):
        mode = FakeTensorMode()
        with mode:
            first_fake, second_fake = torch.empty(2, 3), torch.empty(2, 3)
        source = LocalSource("tensor")
        self.assertNotEqual(TrackedFake(first_fake, source, None), TrackedFake(second_fake, source, None))

    def test_unrelated_object_is_not_a_tracking_entry(self):
        with FakeTensorMode():
            fake = torch.empty(2, 3)
        self.assertNotEqual(TrackedFake(fake, LocalSource("tensor"), None), object())

    def test_same_tensor_with_a_different_source_name_remains_a_separate_tracking_entry(self):
        mode = FakeTensorMode()
        with mode:
            fake = torch.empty((2, 3))
        left = TrackedFake(fake, LocalSource("left"), None)
        right = TrackedFake(fake, LocalSource("right"), None)
        entries = {left: 1, right: 2}
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[TrackedFake(fake, LocalSource("left"), SymbolicContext())], 1)

    def test_unbacked_symbolic_integer_is_stored_without_forcing_a_guard(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        record = TrackedFake(value, LocalSource("integer"), None)
        self.assertIs(record.fake, value)
        self.assertEqual(record, TrackedFake(value, LocalSource("integer"), None))
        self.assertEqual(env.guards, [])

    def test_unbacked_symbolic_float_is_stored_without_hashing_or_guarding(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symfloat()
        record = TrackedFake(value, LocalSource("floating"), None)
        self.assertIs(record.fake, value)
        self.assertEqual(record, TrackedFake(value, LocalSource("floating"), None))
        self.assertEqual(env.guards, [])


if __name__ == "__main__":
    run_tests()
