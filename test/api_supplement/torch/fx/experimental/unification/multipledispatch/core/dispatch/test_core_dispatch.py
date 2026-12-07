# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.core.dispatch 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.core.dispatch
API 签名：dispatch(*types, **kwargs) -> Callable[[Callable[..., _T]], Callable[..., _T]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：零参数签名与非空参数签名 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：整数、浮点、字符串、列表与子类；普通函数和实例方法 |
| 传参与不传参 | 默认全局 namespace 和显式传入的独立 namespace |
| 等价类/边界值 | 已覆盖：无匹配类型、子类优先路由、零参数和二元签名 |
| 正常传参场景 | 已覆盖：隔离注册、二元类型分派与重载构造方法绑定 |
| 异常传参场景 | 已覆盖：NotImplementedError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.multipledispatch.core import dispatch


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_dispatch_local_namespace_dispatches_distinct_types(self):
        namespace = {}

        def integer(value):
            return value + 3

        def floating(value):
            return value * 2

        integer.__name__ = floating.__name__ = "graph_dispatch"
        fn = dispatch(int, namespace=namespace)(integer)
        self.assertIs(dispatch(float, namespace=namespace)(floating), fn)
        self.assertEqual(fn(4), 7)
        self.assertEqual(fn(2.5), 5.0)
        self.assertEqual(set(namespace), {"graph_dispatch"})

    def test_unsupported_type_has_no_dispatch(self):
        namespace = {}
        fn = dispatch(int, namespace=namespace)(lambda value: value - 2)
        with self.assertRaises(NotImplementedError):
            fn("invalid")

    def test_subclass_dispatch_selects_the_more_specific_registered_rule(self):
        from torch.fx.experimental.unification.multipledispatch.core import dispatch as target
        namespace = {}

        def parent(value):
            return "parent"

        def child(value):
            return "child"
        parent.__name__ = child.__name__ = "select_rule"
        rule = target(object, namespace=namespace)(parent)
        target(int, namespace=namespace)(child)
        self.assertEqual(rule(True), "child")
        self.assertEqual(rule("text"), "parent")

    def test_same_function_name_in_different_namespaces_stays_isolated(self):
        from torch.fx.experimental.unification.multipledispatch.core import dispatch as target
        left, right = {}, {}

        def rule(value):
            return value + 1
        first = target(int, namespace=left)(rule)

        def rule(value):
            return value * 3
        second = target(int, namespace=right)(rule)
        self.assertIsNot(first, second)
        self.assertEqual(first(4), 5)
        self.assertEqual(second(4), 12)

    def test_zero_argument_dispatch_uses_empty_signature(self):
        from torch.fx.experimental.unification.multipledispatch.core import dispatch as target
        namespace = {}

        def rule():
            return "empty"
        dispatched = target(namespace=namespace)(rule)
        self.assertEqual(dispatched(), "empty")
        with self.assertRaises(NotImplementedError):
            dispatched(1)

    def test_default_namespace_dispatches_on_the_second_argument(self):
        from torch.fx.experimental.unification.multipledispatch.core import global_namespace

        def repeat(text, times):
            return text * times

        def join(text, suffix):
            return text + suffix

        key = "graph_ut_binary_dispatch"
        repeat.__name__ = join.__name__ = key
        absent = object()
        previous = global_namespace.pop(key, absent)
        try:
            rule = dispatch(str, int)(repeat)
            dispatch(str, str)(join)
            self.assertIs(global_namespace[key], rule)
            self.assertEqual(rule("ab", 2), "abab")
            self.assertEqual(rule("ab", "cd"), "abcd")
        finally:
            if previous is absent:
                global_namespace.pop(key, None)
            else:
                global_namespace[key] = previous

    def test_method_dispatch_binds_the_selected_overload_to_the_instance(self):
        class Holder:
            @dispatch(int)
            def __init__(self, item):
                self.items = [item]

            @dispatch(list)
            def __init__(self, items):  # noqa: F811
                self.items = items

        values = [3, 4]
        self.assertEqual(Holder(3).items, [3])
        self.assertIs(Holder(values).items, values)


if __name__ == "__main__":
    run_tests()
