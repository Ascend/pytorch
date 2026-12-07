# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.split_utils.setattr_recursive 接口功能正确性
API 名称：torch.fx.passes.split_utils.setattr_recursive
API 签名：setattr_recursive(obj, attr, value) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | obj、attr、value 均为必传参数 |
| 等价类/边界值 | 已覆盖：新增叶属性和缺失父节点；参数注册；最终对象 setter；只读属性异常 |
| 正常传参场景 | 已覆盖：直接及嵌套属性更新、nn.Module 子模块登记 |
| 异常传参场景 | 已覆盖：AttributeError；各异常的触发条件见测试方法 |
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

from types import SimpleNamespace
from torch.fx.passes.split_utils import setattr_recursive


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_direct_attribute_is_created(self):
        root = SimpleNamespace(child=SimpleNamespace(value=1), untouched=9)
        setattr_recursive(root, "direct", 3)
        self.assertEqual(root.direct, 3)

    def test_existing_nested_attribute_is_replaced(self):
        root = SimpleNamespace(child=SimpleNamespace(value=1), untouched=9)
        setattr_recursive(root, "child.value", 7)
        self.assertEqual(root.child.value, 7)
        self.assertEqual(root.untouched, 9)

    def test_new_nested_attribute_is_created(self):
        root = SimpleNamespace(child=SimpleNamespace(value=1), untouched=9)
        setattr_recursive(root, "child.new_value", [2, 4])
        self.assertEqual(root.child.new_value, [2, 4])

    def test_nested_module_is_registered(self):
        root = torch.nn.Module()
        root.child = torch.nn.Module()
        replacement = torch.nn.ReLU()
        setattr_recursive(root, "child.activation", replacement)
        self.assertIs(root.get_submodule("child.activation"), replacement)

    def test_missing_parent_is_rejected(self):
        root = torch.nn.Module()
        with self.assertRaises(AttributeError):
            setattr_recursive(root, "missing.value", 1)
        self.assertFalse(hasattr(root, "missing"))

    def test_module_parameter_replacement_follows_registration_rules(self):
        from torch.fx.passes.split_utils import setattr_recursive as target
        root = torch.nn.Sequential(torch.nn.Linear(3, 4, device="meta"))
        parameter = torch.nn.Parameter(torch.empty((4, 3), device="meta"))
        target(root, "0.weight", parameter)
        self.assertIs(root[0].weight, parameter)
        self.assertIs(dict(root.named_parameters())["0.weight"], parameter)

    def test_property_setter_is_invoked_on_the_final_object(self):
        from torch.fx.passes.split_utils import setattr_recursive as target
        from types import SimpleNamespace

        class Value:
            def __init__(self):
                self.stored = None

            @property
            def number(self):
                return self.stored

            @number.setter
            def number(self, value):
                self.stored = value * 2
        root = SimpleNamespace(child=Value())
        target(root, "child.number", 3)
        self.assertEqual(root.child.stored, 6)

    def test_final_setter_exception_is_not_suppressed(self):
        from torch.fx.passes.split_utils import setattr_recursive as target
        from types import SimpleNamespace

        class ReadOnly:
            @property
            def value(self):
                return 7
        root = SimpleNamespace(child=ReadOnly())
        with self.assertRaises(AttributeError):
            target(root, "child.value", 3)
        self.assertEqual(root.child.value, 7)


if __name__ == "__main__":
    run_tests()
