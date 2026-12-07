# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.merge 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.merge
API 签名：merge(*dicts, **kwargs) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空与非空输入 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | dict/OrderedDict/MappingProxyType，list/tuple/迭代器入口和 None 值 |
| 传参与不传参 | 零/单/多映射；factory 省略及显式 OrderedDict/None |
| 等价类/边界值 | 空映射、同键合并顺序、输入保持和有序工厂；后项覆盖和浅值身份；映射生成器与工厂次数；空映射夹杂 |
| 正常传参场景 | 后值覆盖、序列入口和工厂 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.unification.unification_tools import merge


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_variadic_merge_prefers_the_last_value_without_modifying_sources(self):
        old, new = [], []
        first = {"same": old, "left": 1}
        second = {"same": new, "right": 2}
        result = merge(first, second)
        self.assertEqual(result, {"same": new, "left": 1, "right": 2})
        self.assertIs(result["same"], new)
        self.assertIs(first["same"], old)
        self.assertEqual(first, {"same": old, "left": 1})
        self.assertEqual(second, {"same": new, "right": 2})

    def test_no_mappings_produces_empty_result(self):
        self.assertEqual(merge(), {})

    def test_ordered_factory_preserves_insertion_order(self):
        result = merge({"a": 2}, {"b": 3}, factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(list(result.items()), [("a", 2), ("b", 3)])

    def test_sequence_of_mappings_accepts_list_and_tuple(self):
        for form in (list, tuple):
            with self.subTest(form=form):
                self.assertEqual(merge(form([{"a": 2}, {"b": 5}])), {"a": 2, "b": 5})

    def test_unknown_keyword_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "unexpected keyword"):
            merge(unexpected=True)

    def test_none_factory_is_rejected(self):
        with self.assertRaises(TypeError):
            merge({}, factory=None)

    def test_none_mapping_is_rejected(self):
        with self.assertRaises(TypeError):
            merge(None)

    def test_single_read_only_mapping_is_copied_as_a_mapping(self):
        from types import MappingProxyType

        source = MappingProxyType({"key": 3})
        result = merge(source)
        self.assertEqual(result, {"key": 3})
        result["key"] = 7
        self.assertEqual(source["key"], 3)

    def test_generator_of_mappings_uses_one_factory_result(self):
        from torch.fx.experimental.unification.unification_tools import merge as target
        from collections import UserDict
        calls = []

        def factory():
            calls.append(1)
            return UserDict()
        result = target((mapping for mapping in [{"a": 1}, {"b": 2}]), factory=factory)
        self.assertIsInstance(result, UserDict)
        self.assertEqual(result, {"a": 1, "b": 2})
        self.assertEqual(calls, [1])

    def test_empty_mappings_do_not_erase_previously_merged_items(self):
        from torch.fx.experimental.unification.unification_tools import merge as target
        self.assertEqual(target({}, {"a": None}, {}, {"b": 0}, {}), {"a": None, "b": 0})


if __name__ == "__main__":
    run_tests()
