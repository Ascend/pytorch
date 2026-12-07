# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.variable.vars 接口功能正确性
API 名称：torch.fx.experimental.unification.variable.vars
API 签名：vars() -> Callable[[int], list[Callable[..., Var]]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：零和负数量的 range 语义；匿名变量独立性；数量类型错误；延迟创建变量 |
| 正常传参场景 | 已覆盖：当前版本返回工厂的变量构造结果 |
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

from torch.fx.experimental.unification.variable import vars
from torch.fx.experimental.unification.variable import Var


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_vars_factories_create_usable_logic_variables(self):
        factories = vars()(3)
        self.assertEqual(len(factories), 3)
        values = [factory(str(index)) for index, factory in enumerate(factories)]
        self.assertEqual(values, [Var("0"), Var("1"), Var("2")])
        self.assertEqual(len(set(values)), 3)

    def test_vars_zero_and_negative_counts(self):
        self.assertEqual(vars()(0), [])
        self.assertEqual(vars()(-1), [])

    def test_factories_produce_independent_anonymous_variables(self):
        from torch.fx.experimental.unification.variable import vars as target
        from torch.fx.experimental.unification.variable import Var
        previous = Var._id
        self.addCleanup(setattr, Var, "_id", previous)
        factories = target()(3)
        values = [factory() for factory in factories]
        self.assertEqual(len(set(values)), 3)
        self.assertEqual(Var._id, previous + 3)

    def test_non_integer_factory_count_is_rejected(self):
        from torch.fx.experimental.unification.variable import vars as target
        with self.assertRaises(TypeError):
            target()(2.5)

    def test_creating_factories_does_not_allocate_variable_tokens(self):
        from torch.fx.experimental.unification.variable import vars as target
        from torch.fx.experimental.unification.variable import Var
        previous = Var._id
        self.addCleanup(setattr, Var, "_id", previous)
        factories = target()(4)
        self.assertEqual(len(factories), 4)
        self.assertEqual(Var._id, previous)
        self.assertEqual([factory("same") for factory in factories], [Var("same")] * 4)


if __name__ == "__main__":
    run_tests()
