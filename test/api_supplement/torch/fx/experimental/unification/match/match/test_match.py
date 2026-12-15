# -*- coding: utf-8 -*-
"""
测试目的：验证模式分发的注册、优先级和回调调用方式。
API 名称：torch.fx.experimental.unification.match.match
API 签名：match(*signature: object, **kwargs: object) -> Callable[..., object]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：零参数和非空模式、空命名空间 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：符号变量、标量、序列模式、命名空间和分发器类型 |
| 传参与不传参 | 已覆盖：默认参数、显式 namespace 和 Dispatcher |
| 等价类/边界值 | 已覆盖：具体模式优先、容器模式和参数个数不匹配 |
| 正常传参场景 | 已覆盖：独立命名空间、匹配模式和按变量名传参 |
| 异常传参场景 | 已覆盖：分发调用的参数个数不匹配 |
| 混合设备类型 | 不适用：只处理 Python 模式和回调 |
"""
import os
import unittest
from unittest import TestCase
from unittest.mock import patch

from torch.fx.experimental.unification.match import VarDispatcher, global_namespace, match
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMatch(TestCase):
    def test_default_namespace_registers_zero_argument_rule(self):
        with patch.dict(global_namespace, clear=True):
            @match()
            def zero_arg():
                return "empty"

            self.assertIs(global_namespace["zero_arg"], zero_arg)
            self.assertEqual(zero_arg(), "empty")

    def test_local_namespaces_isolate_same_function_name(self):
        left, right = {}, {}
        pattern = Var("value")

        def route(value):
            return value + 1

        left_dispatcher = match(pattern, namespace=left)(route)

        def other_route(value):
            return value * 2

        other_route.__name__ = route.__name__
        right_dispatcher = match(pattern, namespace=right)(other_route)

        self.assertIs(left["route"], left_dispatcher)
        self.assertIs(right["route"], right_dispatcher)
        self.assertEqual(left_dispatcher(3), 4)
        self.assertEqual(right_dispatcher(3), 6)

    def test_specific_sequence_pattern_takes_precedence(self):
        namespace = {}

        def fallback(shape):
            return ("fallback", shape)

        def exact(shape):
            return ("exact", shape)

        exact.__name__ = fallback.__name__
        route = match(Var("shape"), namespace=namespace)(fallback)
        match((4, 8), namespace=namespace)(exact)

        self.assertEqual(route((4, 8)), ("exact", (4, 8)))
        self.assertEqual(route((4,)), ("fallback", (4,)))

    def test_list_pattern_matches_nested_tuple_arguments(self):
        @match([Var("item"), None], namespace={})
        def extract(value):
            return value[0]

        self.assertEqual(extract(("node", None)), "node")

    def test_custom_dispatcher_passes_variables_by_name(self):
        @match(Var("right"), Var("left"), namespace={}, Dispatcher=VarDispatcher)
        def difference(left, right):
            return left - right

        self.assertIsInstance(difference, VarDispatcher)
        self.assertEqual(difference(2, 7), 5)

    def test_call_with_unmatched_arity_raises(self):
        @match(Var("argument"), namespace={})
        def identity(value):
            return value

        with self.assertRaisesRegex(NotImplementedError, "No match found"):
            identity()


if __name__ == "__main__":
    unittest.main()
