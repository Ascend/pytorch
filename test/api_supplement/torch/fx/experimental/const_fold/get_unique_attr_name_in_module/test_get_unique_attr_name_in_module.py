# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.const_fold.get_unique_attr_name_in_module 接口功能正确性
API 名称：torch.fx.experimental.const_fold.get_unique_attr_name_in_module
API 签名：get_unique_attr_name_in_module(mod_traced, name) -> str

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | mod_traced、name 均为必传参数 |
| 等价类/边界值 | 已覆盖：连续冲突和已有数字后缀；清理后的名称冲突；数字后缀进位；纯标点输入 |
| 正常传参场景 | 已覆盖：非法字符规范化和数字开头名字 |
| 异常传参场景 | 不适用：使用有效图或辅助对象 |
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

from torch.fx.experimental.const_fold import get_unique_attr_name_in_module


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_punctuation_is_replaced_with_underscores(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        self.assertEqual(get_unique_attr_name_in_module(module, "a.b/c"), "a_b_c")
        self.assertFalse(hasattr(module, "a_b_c"))

    def test_leading_digit_is_prefixed(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        self.assertEqual(get_unique_attr_name_in_module(module, "12 value"), "_12_value")

    def test_valid_identifier_is_preserved(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        self.assertEqual(get_unique_attr_name_in_module(module, "already_valid"), "already_valid")

    def test_collision_suffixes_are_incremented(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        module.buffer = "occupied"
        module.buffer_1 = "occupied"
        module.buffer_2 = "occupied"
        self.assertEqual(get_unique_attr_name_in_module(module, "buffer"), "buffer_3")
        self.assertEqual(get_unique_attr_name_in_module(module, "buffer_1"), "buffer_3")
        self.assertEqual(module.buffer_2, "occupied")

    def test_sanitized_name_collides_with_registered_submodule(self):
        from torch.fx.experimental.const_fold import get_unique_attr_name_in_module as target
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        module.add_module("a_b", torch.nn.Identity())
        self.assertEqual(target(module, "a.b"), "a_b_1")
        self.assertIsInstance(module.a_b, torch.nn.Identity)

    def test_numeric_suffix_advances_across_digit_width_boundary(self):
        from torch.fx.experimental.const_fold import get_unique_attr_name_in_module as target
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        module.value_9 = 9
        module.value_10 = 10
        self.assertEqual(target(module, "value_9"), "value_11")

    def test_punctuation_only_name_is_a_usable_python_identifier(self):
        from torch.fx.experimental.const_fold import get_unique_attr_name_in_module as target
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        name = target(module, ".../")
        self.assertEqual(name, "_")
        self.assertTrue(name.isidentifier())
        setattr(module, name, 3)
        self.assertEqual(target(module, ".../"), "__1")


if __name__ == "__main__":
    run_tests()
