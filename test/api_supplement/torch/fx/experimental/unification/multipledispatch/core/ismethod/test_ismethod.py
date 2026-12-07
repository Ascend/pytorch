# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.core.ismethod 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.core.ismethod
API 签名：ismethod(func) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | func 为必传参数 |
| 等价类/边界值 | 已覆盖：零参数函数；未绑定方法声明；静态函数；不可调用输入 |
| 正常传参场景 | 已覆盖：有 self 参数和普通函数 |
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

from torch.fx.experimental.unification.multipledispatch.core import ismethod


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_self_parameter_marks_a_method(self):
        def method(self, value):
            return value

        self.assertTrue(ismethod(method))

    def test_parameterless_callable(self):
        self.assertFalse(ismethod(lambda: 4))

    def test_class_method_declaration_is_recognized_before_binding(self):
        from torch.fx.experimental.unification.multipledispatch.core import ismethod as target

        class Example:
            def method(self, value=1):
                return value
        self.assertTrue(target(Example.method))

    def test_static_function_without_self_is_not_a_method(self):
        from torch.fx.experimental.unification.multipledispatch.core import ismethod as target

        class Example:
            @staticmethod
            def function(value):
                return value
        self.assertFalse(target(Example.function))

    def test_non_callable_input_reports_signature_error(self):
        from torch.fx.experimental.unification.multipledispatch.core import ismethod as target
        with self.assertRaises(TypeError):
            target(42)


if __name__ == "__main__":
    run_tests()
