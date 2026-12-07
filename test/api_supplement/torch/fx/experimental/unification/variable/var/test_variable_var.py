# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.variable.var 接口功能正确性
API 名称：torch.fx.experimental.unification.variable.var
API 签名：var() -> Callable[..., Var]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：零 token 和多个 token；非字符串标记；独立工厂的变量相等性；匿名标识符状态 |
| 正常传参场景 | 已覆盖：当前版本工厂接口的具名变量语义 |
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

from torch.fx.experimental.unification.variable import var
from torch.fx.experimental.unification.variable import Var


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_factory_creates_named_variables(self):
        factory = var()
        self.assertEqual(factory("x"), Var("x"))
        self.assertNotEqual(factory("x"), factory("y"))
        self.assertEqual(factory("x", "y"), Var("x", "y"))

    def test_anonymous_tokens_are_distinct(self):
        previous = Var._id
        self.addCleanup(setattr, Var, "_id", previous)
        factory = var()
        first, second = factory(), factory()
        self.assertNotEqual(first, second)
        self.assertEqual(Var._id, previous + 2)

    def test_factory_supports_non_string_hashable_tokens(self):
        from torch.fx.experimental.unification.variable import var as target
        factory = target()
        first, second = factory(17), factory(("scope", 17))
        self.assertEqual(first, factory(17))
        self.assertNotEqual(first, second)
        self.assertEqual({first: "number", second: "tuple"}[factory(17)], "number")

    def test_separate_factories_agree_on_explicit_token_identity(self):
        from torch.fx.experimental.unification.variable import var as target
        left, right = target(), target()
        self.assertIsNot(left, right)
        self.assertEqual(left("shared"), right("shared"))
        self.assertEqual(hash(left("shared")), hash(right("shared")))

    def test_factory_creation_does_not_consume_anonymous_identifiers(self):
        from torch.fx.experimental.unification.variable import var as target
        from torch.fx.experimental.unification.variable import Var
        previous = Var._id
        self.addCleanup(setattr, Var, "_id", previous)
        target()
        target()
        self.assertEqual(Var._id, previous)


if __name__ == "__main__":
    run_tests()
