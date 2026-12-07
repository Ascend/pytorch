# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.ordering 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.ordering
API 签名：ordering(signatures) -> list[tuple[type, ...]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | signatures 为必传参数 |
| 等价类/边界值 | 已覆盖：空与单签名；独立继承链；一次性输入；多参数交叉特化优先级 |
| 正常传参场景 | 已覆盖：继承关系决定的偏序和原输入不变 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import ordering


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_ordering_subclass_precedes_parent(self):
        signatures = [(object,), (int,), (bool,)]
        self.assertEqual(ordering(signatures), [(bool,), (int,), (object,)])
        self.assertEqual(signatures, [(object,), (int,), (bool,)])

    def test_empty_signature_set(self):
        self.assertEqual(ordering([]), [])

    def test_one_signature_is_its_own_order(self):
        self.assertEqual(ordering([(str,)]), [(str,)])

    def test_independent_chains_preserve_each_subclass_precedence(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ordering as target

        class Parent:
            pass

        class Child(Parent):
            pass
        signatures = [(object,), (str,), (Parent,), (Child,)]
        result = target(signatures)
        self.assertEqual(set(result), set(signatures))
        self.assertLess(result.index((Child,)), result.index((Parent,)))
        self.assertLess(result.index((Parent,)), result.index((object,)))
        self.assertLess(result.index((str,)), result.index((object,)))

    def test_generator_input_retains_all_unrelated_signatures(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ordering as target
        signatures = [(int,), (str,), (bytes,)]
        self.assertEqual(set(target(iter(signatures))), set(signatures))

    def test_multi_argument_specialization_precedes_both_parents(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ordering as target
        signatures = [(int, object), (object, int), (int, int)]
        result = target(signatures)
        self.assertEqual(set(result), set(signatures))
        self.assertEqual(result[0], (int, int))


if __name__ == "__main__":
    run_tests()
