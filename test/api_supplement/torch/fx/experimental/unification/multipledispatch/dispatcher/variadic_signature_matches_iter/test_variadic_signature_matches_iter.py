# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.dispatcher.variadic_signature_matches_iter 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.dispatcher.variadic_signature_matches_iter
API 签名：variadic_signature_matches_iter(types, full_signature) -> Generator[bool, None, None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | types、full_signature 均为必传参数 |
| 等价类/边界值 | 已覆盖：子类、不匹配类型与零参数；必需固定前缀；混合尾部类型；迭代器消费协议 |
| 正常传参场景 | 已覆盖：固定前缀和可变参数尾部匹配 |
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

from torch.fx.experimental.unification.multipledispatch.dispatcher import variadic_signature_matches_iter
from torch.fx.experimental.unification.multipledispatch.variadic import Variadic


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_repeated_types_match_variadic_tail(self):
        signature = (str, Variadic[int])
        for types in ((str,), (str, int), (str, int, bool)):
            with self.subTest(types=types):
                self.assertTrue(all(variadic_signature_matches_iter(types, signature)))

    def test_incompatible_variadic_argument_is_rejected(self):
        signature = (Variadic[int],)
        types = (str,)
        self.assertFalse(all(variadic_signature_matches_iter(types, signature)))

    def test_empty_variadic_tail_matches(self):
        signature = (Variadic[int],)
        types = ()
        self.assertTrue(all(variadic_signature_matches_iter(types, signature)))

    def test_required_fixed_prefix_cannot_be_omitted(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import (
            variadic_signature_matches_iter as target,
        )
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        actual, signature = (), (str, Variadic[int])
        self.assertFalse(all(target(actual, signature)))

    def test_first_incompatible_tail_type_fails_the_match(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import (
            variadic_signature_matches_iter as target,
        )
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        actual, signature = (str, int, bytes), (str, Variadic[int])
        self.assertFalse(all(target(actual, signature)))

    def test_matching_iterator_is_lazy_until_consumed(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import (
            variadic_signature_matches_iter as target,
        )
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        matches = target((str, bool, int), (str, Variadic[int]))
        self.assertIs(iter(matches), matches)
        self.assertTrue(next(matches))
        self.assertEqual(list(matches), [True, True, True])


if __name__ == "__main__":
    run_tests()
