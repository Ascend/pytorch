# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.unification_tools.get_in 接口功能正确性
API 名称：torch.fx.experimental.unification.unification_tools.get_in
API 签名：get_in(keys, coll, default=None, no_default=False) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | None/标量/空集合，空/非空路径及默认值 |
| 枚举选项 | no_default=False/True |
| 参数类型 | 字典/列表/元组、list/tuple/迭代器路径、None 键和任意默认值 |
| 传参与不传参 | default/no_default 省略及显式 None/对象/布尔两值 |
| 等价类/边界值 | 缺失键、越界、空路径返回原集合及默认值身份；负索引遵循序列协议；非查找异常不被默认值吞掉 |
| 正常传参场景 | 字典/列表混合访问、默认值和严格模式 |
| 异常传参场景 | 已覆盖：IndexError、KeyError、RuntimeError、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.unification_tools import get_in


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_mapping_and_list_lookup_accepts_a_single_pass_key_path(self):
        data = {"rows": [{"name": "first"}, {"name": "second"}]}
        keys = (key for key in ("rows", 1, "name"))
        self.assertEqual(get_in(keys, data), "second")

    def test_falsey_leaf_takes_precedence_over_default(self):
        self.assertEqual(get_in(("a", "zero"), {"a": {"zero": 0}}, default=99), 0)

    def test_empty_path_returns_original_collection(self):
        data = {"a": 1}
        self.assertIs(get_in([], data), data)

    def test_missing_key_uses_omitted_default(self):
        self.assertIsNone(get_in(["missing"], {}))

    def test_out_of_range_index_uses_default(self):
        self.assertEqual(get_in([4], [1], default=23), 23)

    def test_strict_missing_key_raises_key_error(self):
        with self.assertRaises(KeyError):
            get_in(["missing"], {}, no_default=True)

    def test_strict_bad_index_raises_index_error(self):
        with self.assertRaises(IndexError):
            get_in([4], [1], no_default=True)

    def test_strict_non_subscriptable_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            get_in(["a", "b"], {"a": 1}, no_default=True)

    def test_failed_lookup_returns_explicit_default_by_identity(self):
        default = object()
        for collection in (None, 0, [], {}, ()):
            with self.subTest(collection=collection):
                self.assertIs(get_in(["missing"], collection, default=default, no_default=False), default)

    def test_present_none_is_distinct_from_missing_key(self):
        self.assertIsNone(get_in([None], {None: None}, default=9, no_default=True))

    def test_none_path_is_rejected_in_strict_mode(self):
        with self.assertRaises(TypeError):
            get_in(None, {}, no_default=True)

    def test_none_path_in_non_strict_mode_returns_the_default(self):
        self.assertIsNone(get_in(None, {}, no_default=False))

    def test_sequence_negative_indices_follow_python_indexing(self):
        from torch.fx.experimental.unification.unification_tools import get_in as target
        data = {"rows": [(2, 3), (5, 7)]}
        self.assertEqual(target(("rows", -1, -2), data, no_default=True), 5)
        self.assertEqual(data, {"rows": [(2, 3), (5, 7)]})

    def test_non_lookup_errors_from_custom_mapping_propagate(self):
        from torch.fx.experimental.unification.unification_tools import get_in as target

        class BrokenMapping:
            def __getitem__(self, key):
                raise RuntimeError("lookup failed")
        with self.assertRaisesRegex(RuntimeError, "lookup failed"):
            target(["key"], BrokenMapping(), default="fallback")


if __name__ == "__main__":
    run_tests()
