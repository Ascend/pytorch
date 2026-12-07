# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.assoc 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.assoc
API 签名：assoc(d, key, value, factory=dict) -> dict[_K, _V]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空/非空映射；None/空/非空键值 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | dict 与只读 MappingProxyType 输入；None/int/str/tuple 键；None、整数与可变载荷 |
| 传参与不传参 | factory 省略及显式 OrderedDict、自定义可调用对象和 None |
| 等价类/边界值 | 新增/覆盖、零值、值身份和原映射保持；自定义工厂调用次数；浅拷贝共享值与替换值身份 |
| 正常传参场景 | 新增、覆盖及原映射不变 |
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
from torch.fx.experimental.unification.unification_tools import assoc


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_overwrite_changes_only_the_supplied_key(self):
        original = {"x": 3, "other": 9}
        self.assertEqual(assoc(original, "x", 7), {"x": 7, "other": 9})
        self.assertEqual(original, {"x": 3, "other": 9})

    def test_new_key_can_hold_none(self):
        original = {"x": 3, "other": 9}
        self.assertEqual(assoc(original, "new", None), {"x": 3, "other": 9, "new": None})

    def test_empty_and_explicit_factory(self):
        result = assoc({}, "x", 0, factory=OrderedDict)
        self.assertIsInstance(result, OrderedDict)
        self.assertEqual(list(result.items()), [("x", 0)])


    def test_read_only_mapping_is_copied_before_adding_the_key(self):
        from types import MappingProxyType

        original = MappingProxyType({"existing": 3})
        result = assoc(original, "new", 4)
        self.assertEqual(result, {"existing": 3, "new": 4})
        self.assertEqual(dict(original), {"existing": 3})

    def test_hashable_keys_are_retrievable_without_conversion(self):
        for key in (None, 0, "", ("axis", 2)):
            with self.subTest(key=key):
                self.assertEqual(assoc({}, key, 7)[key], 7)

    def test_unhashable_key_is_rejected(self):
        with self.assertRaises(TypeError):
            assoc({}, [], 1)

    def test_noncallable_factory_is_rejected(self):
        with self.assertRaises(TypeError):
            assoc({}, "key", 1, factory=None)

    def test_missing_mapping_is_rejected(self):
        with self.assertRaises(TypeError):
            assoc(None, "key", 1)

    def test_custom_factory_is_invoked_once_and_retains_mapping_type(self):
        from torch.fx.experimental.unification.unification_tools import assoc as target
        from collections import UserDict
        calls = []

        def factory():
            calls.append("created")
            return UserDict()
        original = {"before": 1}
        result = target(original, "after", 2, factory=factory)
        self.assertIsInstance(result, UserDict)
        self.assertEqual(result, {"before": 1, "after": 2})
        self.assertEqual(calls, ["created"])
        self.assertEqual(original, {"before": 1})

    def test_untouched_values_keep_identity_while_mapping_is_copied(self):
        from torch.fx.experimental.unification.unification_tools import assoc as target
        shared = [1, 2]
        original = {"shared": shared, "replace": 3}
        replacement = ["new"]
        result = target(original, "replace", replacement)
        self.assertIsNot(result, original)
        self.assertIs(result["shared"], shared)
        self.assertIs(result["replace"], replacement)
        self.assertEqual(original["replace"], 3)


if __name__ == "__main__":
    run_tests()
