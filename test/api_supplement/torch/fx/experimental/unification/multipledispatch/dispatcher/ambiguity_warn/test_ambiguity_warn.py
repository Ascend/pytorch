# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.dispatcher.ambiguity_warn 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.dispatcher.ambiguity_warn
API 签名：ambiguity_warn(dispatcher, ambiguities) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | dispatcher、ambiguities 均为必传参数 |
| 等价类/边界值 | 已覆盖：空歧义集合；多个歧义对的建议；用户类名称；空分派名称 |
| 正常传参场景 | 已覆盖：警告类别、文本和注册表不变 |
| 异常传参场景 | 未覆盖：没有声明额外参数校验 |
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

from torch.fx.experimental.unification.multipledispatch.dispatcher import ambiguity_warn
import warnings
from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher
from torch.fx.experimental.unification.multipledispatch.conflict import AmbiguityWarning


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_emits_specific_warning_without_changing_dispatch(self):
        dispatcher = Dispatcher("graph_rule")
        dispatcher.add((int,), lambda value: value + 4)
        snapshot = dict(dispatcher.funcs)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            ambiguity_warn(dispatcher, {((int, object), (object, int))})
        self.assertEqual(len(captured), 1)
        self.assertTrue(issubclass(captured[0].category, AmbiguityWarning))
        self.assertIn("@dispatch(int, int)", str(captured[0].message))
        self.assertEqual(dispatcher.funcs, snapshot)
        self.assertEqual(dispatcher(3), 7)

    def test_empty_ambiguity_warning_keeps_name(self):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            ambiguity_warn(Dispatcher("empty_rule"), set())
        self.assertEqual(len(captured), 1)
        self.assertIn("empty_rule", str(captured[0].message))

    def test_multiple_pairs_keep_both_resolution_suggestions(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import ambiguity_warn as target
        import warnings
        from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher, AmbiguityWarning
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", AmbiguityWarning)
            target(Dispatcher('multi_rule'), {((int, object), (object, int)), ((str, object), (object, str))})
        self.assertEqual(len(captured), 1)
        result = str(captured[0].message)

        self.assertIn("@dispatch(int, int)", result)
        self.assertIn("@dispatch(str, str)", result)
        self.assertIn("multi_rule", result)

    def test_custom_classes_are_named_in_ambiguity_details(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import ambiguity_warn as target
        import warnings
        from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher, AmbiguityWarning

        class Parent:
            pass

        class Child(Parent):
            pass
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", AmbiguityWarning)
            target(Dispatcher('custom_rule'), {((Child, Parent), (Parent, Child))})
        self.assertEqual(len(captured), 1)
        result = str(captured[0].message)

        self.assertIn("[Child, Parent]", result)
        self.assertIn("@dispatch(Child, Child)", result)

    def test_empty_dispatcher_name_still_keeps_signature_details(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import ambiguity_warn as target
        import warnings
        from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher, AmbiguityWarning
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", AmbiguityWarning)
            target(Dispatcher(''), {((int, object), (object, int))})
        self.assertEqual(len(captured), 1)
        result = str(captured[0].message)

        self.assertIn("[int, object]", result)
        self.assertIn("@dispatch(int, int)", result)


if __name__ == "__main__":
    run_tests()
