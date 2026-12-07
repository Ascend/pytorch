# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.dispatcher.warning_text 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.dispatcher.warning_text
API 签名：warning_text(name, amb) -> str

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | name、amb 均为必传参数 |
| 等价类/边界值 | 已覆盖：空歧义集合；多个歧义对的建议；用户类名称；空分派名称 |
| 正常传参场景 | 已覆盖：警告对象、歧义类型及消歧建议 |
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

from torch.fx.experimental.unification.multipledispatch.dispatcher import warning_text


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_warning_text_warning_identifies_ambiguity_and_resolution(self):
        result = warning_text("graph_rule", {((int, object), (object, int))})
        self.assertIn("graph_rule", result)
        self.assertIn("[int, object]", result)
        self.assertIn("[object, int]", result)
        self.assertIn("@dispatch(int, int)", result)

    def test_warning_text_empty_ambiguity_set_has_no_resolution_decorator(self):
        result = warning_text("empty_rule", set())
        self.assertIn("empty_rule", result)
        self.assertNotIn("@dispatch(", result)

    def test_multiple_pairs_keep_both_resolution_suggestions(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import warning_text as target
        result = target('multi_rule', {((int, object), (object, int)), ((str, object), (object, str))})

        self.assertIn("@dispatch(int, int)", result)
        self.assertIn("@dispatch(str, str)", result)
        self.assertIn("multi_rule", result)

    def test_custom_classes_are_named_in_ambiguity_details(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import warning_text as target

        class Parent:
            pass

        class Child(Parent):
            pass
        result = target('custom_rule', {((Child, Parent), (Parent, Child))})

        self.assertIn("[Child, Parent]", result)
        self.assertIn("@dispatch(Child, Child)", result)

    def test_empty_dispatcher_name_still_keeps_signature_details(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import warning_text as target
        result = target('', {((int, object), (object, int))})

        self.assertIn("[int, object]", result)
        self.assertIn("@dispatch(int, int)", result)


if __name__ == "__main__":
    run_tests()
