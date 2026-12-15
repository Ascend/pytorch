# -*- coding: utf-8 -*-
"""
测试目的：验证对象类型注册后可参与统一和变量替换。
API 名称：torch.fx.experimental.unification.more.unifiable
API 签名：unifiable(cls: type) -> type

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：cls 是类对象 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：普通类、带 slots 的类及其子类 |
| 传参与不传参 | cls 为必传参数 |
| 等价类/边界值 | 已覆盖：独立类型规则、子类派发及拒绝非类输入 |
| 正常传参场景 | 已覆盖：注册类、统一符号字段并替换字段值 |
| 异常传参场景 | 已覆盖：拒绝把非类对象注册为分发类型 |
| 混合设备类型 | 不适用：只操作 Python 类型和分发表 |
"""
import os
import unittest
from unittest import TestCase

from torch.fx.experimental.unification.core import _reify, _unify, reify, unify
from torch.fx.experimental.unification.more import reify_object, unifiable, unify_object
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


class Record:
    def __init__(self, value):
        self.value = value


class SlottedRecord:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestUnifiable(TestCase):
    def setUp(self):
        super().setUp()
        for dispatcher in (unify, _unify, _reify):
            self.addCleanup(
                self._restore_dispatcher,
                dispatcher,
                dict(dispatcher.funcs),
                dict(dispatcher._cache),
                getattr(dispatcher, "_ordering", None),
            )

    @staticmethod
    def _restore_dispatcher(dispatcher, funcs, cache, ordering):
        dispatcher.funcs.clear()
        dispatcher.funcs.update(funcs)
        dispatcher._cache.clear()
        dispatcher._cache.update(cache)
        if ordering is not None:
            dispatcher._ordering = ordering
        elif hasattr(dispatcher, "_ordering"):
            del dispatcher._ordering

    def test_returns_class_and_registers_both_rules(self):
        self.assertIs(unifiable(Record), Record)
        self.assertIs(_unify.funcs[(Record, Record, dict)], unify_object)
        self.assertIs(_reify.funcs[(Record, dict)], reify_object)

    def test_slot_class_decorator_enables_unification(self):
        @unifiable
        class Dimension:
            __slots__ = ("size",)

            def __init__(self, size):
                self.size = size

        size = Var("size")
        self.assertEqual(unify(Dimension(size), Dimension(8), {}), {size: 8})

    def test_registered_dictionary_fields_support_reification(self):
        unifiable(Record)
        dims = Var("dims")
        original = Record([dims, 8])
        result = reify(original, {dims: 4})
        self.assertIs(type(result), Record)
        self.assertEqual(result.value, [4, 8])
        self.assertEqual(original.value, [dims, 8])

    def test_base_class_registration_dispatches_for_subclass(self):
        class Derived(Record):
            pass

        unifiable(Record)
        value = Var("value")
        result = reify(Derived(value), {value: 4})
        self.assertIs(type(result), Derived)
        self.assertEqual(result.value, 4)

    def test_second_registration_preserves_existing_rules(self):
        unifiable(Record)
        unify_rules, reify_rules = dict(_unify.funcs), dict(_reify.funcs)

        unifiable(SlottedRecord)

        self.assertEqual(
            _unify.funcs, {**unify_rules, (SlottedRecord, SlottedRecord, dict): unify_object}
        )
        self.assertEqual(_reify.funcs, {**reify_rules, (SlottedRecord, dict): reify_object})

    def test_non_class_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "Tried to dispatch on non-type"):
            unifiable(None)


if __name__ == "__main__":
    unittest.main()
