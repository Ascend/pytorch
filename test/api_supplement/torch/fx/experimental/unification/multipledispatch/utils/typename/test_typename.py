# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.utils.typename 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.utils.typename
API 签名：typename(type) -> str

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | type 为必传参数 |
| 等价类/边界值 | 已覆盖：单元素和空元组；空类型元组；嵌套备选；用户类名称 |
| 正常传参场景 | 已覆盖：单个、联合和自定义类型名称 |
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

from torch.fx.experimental.unification.multipledispatch.utils import typename


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_single_type_name(self):
        self.assertEqual(typename(int), "int")

    def test_union_type_names_are_parenthesized(self):
        self.assertEqual(typename((int, str)), "(int, str)")

    def test_singleton_union_omits_parentheses(self):
        self.assertEqual(typename((bool,)), "bool")

    def test_empty_type_alternatives_have_parenthesized_representation(self):
        from torch.fx.experimental.unification.multipledispatch.utils import typename as target
        self.assertEqual(target(()), "()")

    def test_nested_type_alternatives_are_formatted_recursively(self):
        from torch.fx.experimental.unification.multipledispatch.utils import typename as target
        self.assertEqual(target(((int, str), float)), "((int, str), float)")

    def test_user_defined_class_name_is_not_module_qualified(self):
        from torch.fx.experimental.unification.multipledispatch.utils import typename as target

        class LocalValue:
            pass
        self.assertEqual(target(LocalValue), "LocalValue")


if __name__ == "__main__":
    run_tests()
