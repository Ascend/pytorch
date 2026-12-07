# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.assoc_in 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.assoc_in
API 签名：assoc_in(d, keys, value, factory=dict) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空与非空输入 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | dict/MappingProxyType、list/tuple/迭代器路径、None 键/叶子和任意值对象 |
| 传参与不传参 | factory 省略及显式 dict/OrderedDict |
| 等价类/边界值 | 空/缺失路径、嵌套复制和叶子身份；祖先路径拷贝；自定义嵌套映射；生成器与复合键路径 |
| 正常传参场景 | 嵌套赋值、原值隔离及工厂 |
| 异常传参场景 | 已覆盖：StopIteration、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.unification_tools import assoc_in


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_copy_preserves_original(self):
        original = {"a": {"b": 4, "keep": 8}, "keep": 2}
        actual = assoc_in(original, ["a", "b"], 7)
        self.assertEqual(actual, {"a": {"b": 7, "keep": 8}, "keep": 2})
        self.assertEqual(original, {"a": {"b": 4, "keep": 8}, "keep": 2})

    def test_empty_key_path(self):
        with self.assertRaises(StopIteration):
            assoc_in({}, [], 1)

    def test_updating_a_read_only_mapping_keeps_the_original_leaf(self):
        from types import MappingProxyType
        mapping = MappingProxyType({None: {"leaf": None}})
        payload = object()
        result = assoc_in(mapping, [None, "leaf"], payload, factory=dict)
        self.assertIs(result[None]["leaf"], payload)
        self.assertIsNone(mapping[None]["leaf"])

    def test_absent_key_path_is_rejected(self):
        with self.assertRaises(TypeError):
            assoc_in({}, None, 1)

    def test_nested_update_copies_only_ancestors_and_preserves_siblings(self):
        from torch.fx.experimental.unification.unification_tools import assoc_in as target
        shared = [1]
        original = {"branch": {"value": 2}, "sibling": shared}
        result = target(original, ("branch", "value"), 7)
        self.assertEqual(result, {"branch": {"value": 7}, "sibling": [1]})
        self.assertIsNot(result["branch"], original["branch"])
        self.assertIs(result["sibling"], shared)
        self.assertEqual(original["branch"], {"value": 2})

    def test_missing_ancestors_use_custom_mapping_factory(self):
        from torch.fx.experimental.unification.unification_tools import assoc_in as target
        from collections import UserDict
        original = UserDict({"keep": 4})
        result = target(original, ("a", "b", "c"), None, factory=UserDict)
        self.assertIsInstance(result, UserDict)
        self.assertIsInstance(result["a"], UserDict)
        self.assertIsInstance(result["a"]["b"], UserDict)
        self.assertIsNone(result["a"]["b"]["c"])
        self.assertEqual(original, {"keep": 4})

    def test_generator_path_can_contain_tuple_and_integer_keys(self):
        from torch.fx.experimental.unification.unification_tools import assoc_in as target
        keys = (("tuple", 1), 0, None)
        result = target({}, (key for key in keys), "leaf")
        self.assertEqual(result, {("tuple", 1): {0: {None: "leaf"}}})


if __name__ == "__main__":
    run_tests()
