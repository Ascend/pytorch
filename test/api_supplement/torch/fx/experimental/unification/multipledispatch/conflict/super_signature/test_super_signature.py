# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.super_signature 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.super_signature
API 签名：super_signature(signatures) -> list[type]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | signatures 为必传参数 |
| 等价类/边界值 | 已覆盖：零参数和不等长签名；三个签名逐项求解；自定义继承；输入不变性 |
| 正常传参场景 | 已覆盖：逐位置最具体的消歧签名 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import super_signature


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_resolution_uses_most_specific_component(self):
        self.assertEqual(super_signature([(int, object), (object, int)]), [int, int])
        self.assertEqual(super_signature([(object,), (bool,)]), [bool])

    def test_zero_arity_signatures_unify(self):
        self.assertEqual(super_signature([(), ()]), [])

    def test_mixed_arity_is_rejected(self):
        with self.assertRaises(AssertionError):
            super_signature([(int,), (int, str)])

    def test_three_signatures_resolve_each_argument_independently(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import super_signature as target
        self.assertEqual(target([(int, object), (object, str), (bool, object)]), [bool, str])

    def test_custom_inheritance_chooses_deepest_component(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import super_signature as target

        class Parent:
            pass

        class Child(Parent):
            pass
        self.assertEqual(target([(object, Child), (Parent, Parent), (Child, object)]), [Child, Child])

    def test_input_signature_sequence_is_not_mutated(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import super_signature as target
        signatures = [[int, object], [object, str]]
        result = target(signatures)
        self.assertEqual(result, [int, str])
        self.assertEqual(signatures, [[int, object], [object, str]])


if __name__ == "__main__":
    run_tests()
