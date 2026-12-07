# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.itemmap 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.itemmap
API 签名：itemmap(func, d, factory=dict) -> dict[object, object]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空/非空映射；键和值包含 None 和容器 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | dict/MappingProxyType、函数/可调用对象和 dict/OrderedDict 工厂 |
| 传参与不传参 | factory 省略及显式 dict/OrderedDict/None |
| 等价类/边界值 | 空映射不调用回调；逐项转换/过滤、值身份及原映射保持；自定义映射工厂；回调异常传播与输入保持 |
| 正常传参场景 | 键/值/条目转换及不修改原映射 |
| 异常传参场景 | 已覆盖：AttributeError、LookupError、TypeError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.unification.unification_tools import itemmap


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_mapping_changes_expected_component(self):
        original = {"a": 2, "b": 7}
        self.assertEqual(itemmap(lambda pair: (pair[1], pair[0]), original), {2: 'a', 7: 'b'})
        self.assertEqual(original, {"a": 2, "b": 7})

    def test_empty_input_produces_empty_result(self):
        self.assertEqual(itemmap(lambda pair: (pair[1], pair[0]), {}), {})

    def test_ordered_mapping_factory(self):
        result = itemmap(lambda pair: (pair[1], pair[0]), {"a": 2, "b": 7}, factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(result, {2: 'a', 7: 'b'})

    def test_read_only_mapping_is_traversed_once_with_callable_object(self):
        from types import MappingProxyType
        from collections import OrderedDict
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return value
        original = {None: None, "list": [], (1, 2): {"a": 3}}
        result = itemmap(Callback(), MappingProxyType(original), factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(list(result), list(original))
        for key in original:
            self.assertIs(result[key], original[key])
        self.assertEqual(len(calls), 3)

    def test_absent_callback_is_ignored_for_empty_mapping(self):
        self.assertEqual(itemmap(None, {}, factory=dict), {})

    def test_absent_callback_is_rejected_for_nonempty_mapping(self):
        with self.assertRaises(TypeError):
            itemmap(None, {"key": 1})

    def test_none_mapping_is_rejected(self):
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return value
        with self.assertRaises(AttributeError):
            itemmap(Callback(), None)

    def test_none_factory_is_rejected(self):
        calls = []

        class Callback:
            def __call__(self, value):
                calls.append(value)
                return value
        with self.assertRaises(TypeError):
            itemmap(Callback(), {}, factory=None)

    def test_custom_mapping_factory_receives_transformed_items(self):
        from torch.fx.experimental.unification.unification_tools import itemmap as target
        from collections import UserDict
        original = {"a": 1, "b": 2}
        result = target(lambda item: ("mapped_" + item[0], item[1] + 10), original, factory=UserDict)
        self.assertIsInstance(result, UserDict)
        self.assertEqual(result, {"mapped_a": 11, "mapped_b": 12})
        self.assertEqual(original, {"a": 1, "b": 2})

    def test_callback_failure_keeps_source_mapping_unchanged(self):
        from torch.fx.experimental.unification.unification_tools import itemmap as target
        original = {"a": 1, "b": 2}
        calls = []

        def callback(item):
            calls.append(item)
            raise LookupError("mapping callback failed")
        with self.assertRaisesRegex(LookupError, "mapping callback failed"):
            target(callback, original)
        self.assertEqual(len(calls), 1)
        self.assertEqual(original, {"a": 1, "b": 2})


if __name__ == "__main__":
    run_tests()
