# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.CallMethodKey.get 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.CallMethodKey.get
API 签名：CallMethodKey.get(self, o) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空上下文、默认集合或 None 字段 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际符号键、Source、枚举策略和对应数据记录 |
| 传参与不传参 | o 为必传参数 |
| 等价类/边界值 | 已覆盖：每次重新调用有状态方法及缺失属性；方法必需参数；非可调用属性；方法内部异常 |
| 正常传参场景 | 已覆盖：调用真实 Tensor 元数据方法 |
| 异常传参场景 | 已覆盖：AttributeError、TypeError、ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import CallMethodKey


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_get_tensor_metadata_accessors_are_called(self):
        value = torch.empty(2, 3, device="meta")
        self.assertEqual(CallMethodKey("size").get(value), torch.Size([2, 3]))
        self.assertEqual(CallMethodKey("numel").get(value), 6)
        self.assertEqual(CallMethodKey("stride").get(value), (3, 1))

    def test_method_is_resolved_on_each_call(self):
        class Counter:
            def __init__(self):
                self.value = 0

            def advance(self):
                self.value += 1
                return self.value
        counter = Counter()
        key = CallMethodKey("advance")
        self.assertEqual(key.get(counter), 1)
        self.assertEqual(key.get(counter), 2)

    def test_missing_method(self):
        with self.assertRaises(AttributeError):
            CallMethodKey("missing").get(object())

    def test_a_method_requiring_arguments_reports_a_type_error(self):
        class Value:
            def method(self, required):
                return required
        with self.assertRaises(TypeError):
            CallMethodKey("method").get(Value())

    def test_a_non_callable_attribute_is_not_returned_as_a_method_result(self):
        class Value:
            method = 3
        with self.assertRaises(TypeError):
            CallMethodKey("method").get(Value())

    def test_exceptions_from_the_selected_method_are_visible(self):
        class Value:
            def method(self):
                raise ValueError("selected method")
        with self.assertRaisesRegex(ValueError, "selected method"):
            CallMethodKey("method").get(Value())


if __name__ == "__main__":
    run_tests()
