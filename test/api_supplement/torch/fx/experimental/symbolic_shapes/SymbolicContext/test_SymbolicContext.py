# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.SymbolicContext 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.SymbolicContext
API 签名：SymbolicContext()

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 基类不接收参数；额外位置参数与关键字参数均被拒绝 |
| 等价类/边界值 | 已覆盖：基础与派生上下文类型区分；基类构造协议；基类不提供逐维动态策略 |
| 正常传参场景 | 已覆盖：无字段基础上下文作为可哈希缓存 key |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import SymbolicContext
from torch.fx.experimental.symbolic_shapes import SymIntSymbolicContext


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_empty_base_context_equality_and_hash_key(self):
        first = SymbolicContext()
        second = SymbolicContext()
        self.assertIs(type(first), SymbolicContext)
        self.assertIs(type(second), SymbolicContext)
        self.assertIsNot(first, second)
        self.assertEqual(first, second)
        self.assertEqual({first: "base-context"}[second], "base-context")

    def test_base_and_specialized_context_are_distinct(self):
        base = SymbolicContext()
        self.assertIs(type(base), SymbolicContext)
        specialized = SymIntSymbolicContext(None)
        self.assertIsInstance(specialized, SymbolicContext)
        self.assertNotEqual(base, specialized)
        self.assertEqual(len({base, specialized}), 2)

    def test_base_context_rejects_specialized_constructor_fields(self):
        with self.assertRaises(TypeError):
            SymbolicContext(constraint=None)

    def test_base_context_rejects_positional_configuration(self):
        with self.assertRaises(TypeError):
            SymbolicContext([1, 2])

    def test_base_context_has_no_per_dimension_policy(self):
        from dataclasses import fields

        context = SymbolicContext()
        self.assertEqual(fields(context), ())
        self.assertFalse(hasattr(context, "dynamic_sizes"))
        self.assertFalse(hasattr(context, "constraint_sizes"))


if __name__ == "__main__":
    run_tests()
