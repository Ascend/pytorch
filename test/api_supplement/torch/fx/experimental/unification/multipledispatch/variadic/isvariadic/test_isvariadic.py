# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.variadic.isvariadic 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.variadic.isvariadic
API 签名：isvariadic(obj) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | obj 为必传参数 |
| 等价类/边界值 | 已覆盖：普通实例与 None；用户类；类型容器；联合可变签名的类型约束 |
| 正常传参场景 | 已覆盖：可变参数类型与具体类型 |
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

from torch.fx.experimental.unification.multipledispatch.variadic import isvariadic
from torch.fx.experimental.unification.multipledispatch.variadic import Variadic


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_variadic_signature_is_recognized(self):
        self.assertTrue(isvariadic(Variadic[int]))

    def test_ordinary_type_is_not_variadic(self):
        self.assertFalse(isvariadic(int))

    def test_isvariadic_instances_are_not_variadic_types(self):
        self.assertFalse(isvariadic(3))
        self.assertFalse(isvariadic(None))

    def test_user_defined_class_is_not_a_variadic_signature(self):
        from torch.fx.experimental.unification.multipledispatch.variadic import isvariadic as target

        class Example:
            pass
        self.assertFalse(target(Example))

    def test_container_of_types_is_not_itself_a_variadic_type(self):
        from torch.fx.experimental.unification.multipledispatch.variadic import isvariadic as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        self.assertFalse(target((int, str)))
        self.assertFalse(target([Variadic[int]]))

    def test_nested_union_variadic_marker_remains_a_variadic_type(self):
        from torch.fx.experimental.unification.multipledispatch.variadic import isvariadic as target
        from torch.fx.experimental.unification.multipledispatch.variadic import Variadic
        marker = Variadic[int, str]
        self.assertTrue(target(marker))
        self.assertTrue(issubclass(int, marker))
        self.assertTrue(issubclass(str, marker))
        self.assertFalse(issubclass(bytes, marker))


if __name__ == "__main__":
    run_tests()
