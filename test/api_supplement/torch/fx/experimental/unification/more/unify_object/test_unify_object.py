# -*- coding: utf-8 -*-
"""
测试目的：验证同类型对象的字段参与统一，并检测类型或字段结构不匹配。
API 名称：torch.fx.experimental.unification.more.unify_object
API 签名：unify_object(u: object, v: object, s: dict[Var, object]) -> dict[Var, object] | bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空字段、非空字段和空、非空替换映射 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：普通对象、带 slots 的对象和替换字典 |
| 传参与不传参 | u、v、s 均为必传参数 |
| 等价类/边界值 | 已覆盖：相同字段、嵌套字段、预绑定和字段长度冲突 |
| 正常传参场景 | 已覆盖：绑定单个或多个 slots 字段的变量，并保留已有替换 |
| 异常传参场景 | 已覆盖：对象类型或字段结构不匹配时返回 False |
| 混合设备类型 | 不适用：只处理 Python 对象和符号变量 |
"""
import os
import unittest
from unittest import TestCase

from torch.fx.experimental.unification.more import unify_object
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


class Record:
    def __init__(self, value):
        self.value = value


class ShapeTerm:
    __slots__ = ("dims",)

    def __init__(self, dims):
        self.dims = dims


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestUnifyObject(TestCase):
    def test_empty_object_fields(self):
        class EmptyRecord:
            pass

        self.assertEqual(unify_object(EmptyRecord(), EmptyRecord(), {}), {})

    def test_identical_dictionary_fields_preserve_substitution(self):
        known_batch = Var("known_batch")
        substitutions = {known_batch: 4}
        actual = unify_object(Record(2), Record(2), substitutions)
        self.assertEqual(actual, {known_batch: 4})
        self.assertEqual(substitutions, {known_batch: 4})

    def test_slotted_dimensions_bind_variable(self):
        batch = Var("batch")
        self.assertEqual(
            unify_object(ShapeTerm((batch, 8)), ShapeTerm((4, 8)), {}),
            {batch: 4},
        )

    def test_slotted_dimensions_extend_existing_substitution(self):
        batch, width = Var("batch"), Var("width")
        substitutions = {batch: 4}
        actual = unify_object(ShapeTerm((batch, width)), ShapeTerm((4, 8)), substitutions)
        self.assertEqual(actual, {batch: 4, width: 8})
        self.assertEqual(substitutions, {batch: 4})

    def test_two_slots_contribute_separate_bindings(self):
        class MatrixShape:
            __slots__ = ("rows", "cols")

            def __init__(self, rows, cols):
                self.rows = rows
                self.cols = cols

        rows, cols = Var("rows"), Var("cols")
        actual = unify_object(MatrixShape(rows, cols), MatrixShape(4, 8), {})
        self.assertEqual(actual, {rows: 4, cols: 8})

    def test_slotted_dimensions_reject_different_lengths(self):
        self.assertIs(unify_object(ShapeTerm((4,)), ShapeTerm((4, 8)), {}), False)

    def test_different_object_types_do_not_unify(self):
        class DerivedRecord(Record):
            pass

        self.assertIs(unify_object(Record(4), DerivedRecord(4), {}), False)


if __name__ == "__main__":
    unittest.main()
