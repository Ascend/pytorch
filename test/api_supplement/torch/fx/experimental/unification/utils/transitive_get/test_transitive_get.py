# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.utils.transitive_get 接口功能正确性
API 名称：torch.fx.experimental.unification.utils.transitive_get
API 签名：transitive_get(key, d) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | key、d 均为必传参数 |
| 等价类/边界值 | 已覆盖：空映射及不可哈希的终值；不可哈希终值；无关绑定保持；未绑定变量身份 |
| 正常传参场景 | 已覆盖：多层替换和未映射键 |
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

from torch.fx.experimental.unification.utils import transitive_get


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_lookup_follows_bindings_to_terminal_value(self):
        mapping = {1: 2, 2: 3, 3: 7}
        self.assertEqual(transitive_get(1, mapping), 7)
        self.assertEqual(mapping, {1: 2, 2: 3, 3: 7})

    def test_empty_mapping_returns_the_key(self):
        self.assertEqual(transitive_get("x", {}), "x")

    def test_a_chain_can_terminate_at_an_unhashable_value(self):
        from torch.fx.experimental.unification.utils import transitive_get as target
        from torch.fx.experimental.unification.variable import Var
        start, middle = Var("start"), Var("middle")
        leaf = [1, 2]
        self.assertIs(target(start, {start: middle, middle: leaf}), leaf)

    def test_unrelated_bindings_do_not_affect_the_selected_chain(self):
        from torch.fx.experimental.unification.utils import transitive_get as target
        from torch.fx.experimental.unification.variable import Var
        start, middle, other = Var("start"), Var("middle"), Var("other")
        bindings = {start: middle, middle: 7, other: 99}
        self.assertEqual(target(start, bindings), 7)
        self.assertEqual(bindings[other], 99)
        self.assertIs(bindings[start], middle)

    def test_an_unbound_variable_is_returned_by_identity(self):
        from torch.fx.experimental.unification.utils import transitive_get as target
        from torch.fx.experimental.unification.variable import Var
        value = Var("unbound")
        self.assertIs(target(value, {}), value)


if __name__ == "__main__":
    run_tests()
