# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.valfilter 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.valfilter
API 签名：valfilter(predicate, d, factory=dict) -> dict[_K, _V]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空/非空映射；键和值包含 None 和容器 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | dict/MappingProxyType、函数/可调用对象和 dict/OrderedDict 工厂 |
| 传参与不传参 | factory 省略及显式 dict/OrderedDict/None |
| 等价类/边界值 | 空映射不调用回调；逐项转换/过滤、值身份及原映射保持；谓词真值而非仅布尔返回；自定义工厂；异常传播与输入保持 |
| 正常传参场景 | 过滤结果、保留原输入与显式工厂 |
| 异常传参场景 | 已覆盖：AttributeError、TypeError、ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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

from collections import OrderedDict
from torch.fx.experimental.unification.unification_tools import valfilter


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_filter_retains_only_matches(self):
        original = {1: 2, 2: 3, 3: 5, 4: 7}
        actual = valfilter(lambda value: value < 5, original)
        self.assertEqual(actual, {1: 2, 2: 3})
        self.assertEqual(original, {1: 2, 2: 3, 3: 5, 4: 7})

    def test_empty_input_produces_empty_result(self):
        self.assertEqual(valfilter(lambda value: True, {}), {})

    def test_ordered_mapping_factory(self):
        result = valfilter(lambda value: True, {"a": 0, "b": None}, factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(list(result.items()), [("a", 0), ("b", None)])

    def test_read_only_mapping_is_traversed_once_with_callable_object(self):
        from types import MappingProxyType
        from collections import OrderedDict
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return True
        original = {None: None, "list": [], (1, 2): {"a": 3}}
        result = valfilter(Callback(), MappingProxyType(original), factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(list(result), list(original))
        for key in original:
            self.assertIs(result[key], original[key])
        self.assertEqual(len(calls), 3)

    def test_absent_callback_is_ignored_for_empty_mapping(self):
        self.assertEqual(valfilter(None, {}, factory=dict), {})

    def test_absent_callback_is_rejected_for_nonempty_mapping(self):
        with self.assertRaises(TypeError):
            valfilter(None, {"key": 1})

    def test_none_mapping_is_rejected(self):
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return True
        with self.assertRaises(AttributeError):
            valfilter(Callback(), None)

    def test_none_factory_is_rejected(self):
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return True
        with self.assertRaises(TypeError):
            valfilter(Callback(), {}, factory=None)

    def test_predicate_truthiness_and_custom_factory_preserve_selected_values(self):
        from torch.fx.experimental.unification.unification_tools import valfilter as target
        from collections import UserDict
        original = {"a": 1, "b": 2}
        result = target(lambda value: "keep" if value > 1 else [], original, factory=UserDict)
        self.assertIsInstance(result, UserDict)
        self.assertEqual(result, {"b": 2})
        self.assertEqual(original, {"a": 1, "b": 2})

    def test_predicate_exception_is_visible_and_source_is_not_mutated(self):
        from torch.fx.experimental.unification.unification_tools import valfilter as target
        original = {"a": 1, "b": 2}
        calls = []

        def predicate(value):
            calls.append(value)
            raise ValueError("predicate failed")
        with self.assertRaisesRegex(ValueError, "predicate failed"):
            target(predicate, original)
        self.assertEqual(len(calls), 1)
        self.assertEqual(original, {"a": 1, "b": 2})


if __name__ == "__main__":
    run_tests()
