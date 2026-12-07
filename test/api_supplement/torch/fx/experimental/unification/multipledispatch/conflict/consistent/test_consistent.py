# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.consistent 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.consistent
API 签名：consistent(a, b) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | a、b 均为必传参数 |
| 等价类/边界值 | 已覆盖：空签名和不同长度可变参数；固定参数个数不匹配；可变参数尾部；自定义继承兼容性 |
| 正常传参场景 | 已覆盖：可共同满足与不兼容的类型组合 |
| 异常传参场景 | 未覆盖：没有声明额外参数校验 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import consistent
from torch.fx.experimental.unification.multipledispatch.variadic import Variadic


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_partially_overlapping_signatures_are_consistent(self):
        self.assertTrue(consistent((int, object), (object, int)))

    def test_unrelated_types_are_inconsistent(self):
        self.assertFalse(consistent((int,), (str,)))

    def test_subclass_matches_superclass(self):
        self.assertTrue(consistent((bool,), (int,)))

    def test_empty_signatures_are_consistent(self):
        self.assertTrue(consistent((), ()))

    def test_empty_variadic_tail_is_allowed(self):
        self.assertTrue(consistent((), (Variadic[int],)))

    def test_repeated_types_can_fill_variadic_signature(self):
        self.assertTrue(consistent((int, int), (Variadic[int],)))

    def test_fixed_arity_mismatch_is_inconsistent(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import consistent as target
        self.assertFalse(target((int,), (int, int)))
        self.assertFalse(target((int, int), (int,)))

    def test_variadic_tail_accepts_subclasses_but_rejects_mixed_types(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import consistent as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        self.assertTrue(target((str, bool, int), (str, Variadic[int])))
        self.assertFalse(target((str, int, bytes), (str, Variadic[int])))

    def test_custom_inheritance_compatibility_is_symmetric(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import consistent as target

        class Parent:
            pass

        class Child(Parent):
            pass
        self.assertTrue(target((Child, str), (Parent, object)))
        self.assertTrue(target((Parent, object), (Child, str)))


if __name__ == "__main__":
    run_tests()
