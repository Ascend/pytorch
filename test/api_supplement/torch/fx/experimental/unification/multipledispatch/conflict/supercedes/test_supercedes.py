# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.supercedes 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.supercedes
API 签名：supercedes(a, b) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | a、b 均为必传参数 |
| 等价类/边界值 | 已覆盖：空签名和可变参数；零参数可变尾部；必需前缀；尾部所有类型约束 |
| 正常传参场景 | 已覆盖：子类特异性与相同签名 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import supercedes
from torch.fx.experimental.unification.multipledispatch.variadic import Variadic


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_subclasses_specialize_a_fixed_signature(self):
        self.assertTrue(supercedes((bool, int), (int, object)))
        self.assertFalse(supercedes((object, int), (int, object)))

    def test_identical_nonempty_signatures_specialize_each_other(self):
        self.assertTrue(supercedes((int,), (int,)))

    def test_empty_signatures_specialize_each_other(self):
        self.assertTrue(supercedes((), ()))

    def test_variadic_integer_signature_accepts_integer_tail(self):
        self.assertTrue(supercedes((int, int), (Variadic[int],)))

    def test_variadic_integer_signature_rejects_string(self):
        self.assertFalse(supercedes((str,), (Variadic[int],)))

    def test_empty_actual_signature_only_specializes_a_variadic_tail(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import supercedes as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        self.assertTrue(target((), (Variadic[int],)))
        self.assertFalse(target((), (int,)))

    def test_required_prefix_prevents_shorter_signature_specialization(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import supercedes as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        self.assertFalse(target((str,), (str, Variadic[int])))

    def test_variadic_prefix_checks_every_tail_component(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import supercedes as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        self.assertTrue(target((str, bool, int), (str, Variadic[int])))
        self.assertFalse(target((str, int, bytes), (str, Variadic[int])))


if __name__ == "__main__":
    run_tests()
