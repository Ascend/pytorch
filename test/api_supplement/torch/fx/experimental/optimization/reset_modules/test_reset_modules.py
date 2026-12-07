# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.optimization.reset_modules 接口功能正确性
API 名称：torch.fx.experimental.optimization.reset_modules
API 签名：reset_modules(nodes, modules, old_modules) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | nodes、modules、old_modules 均为必传参数 |
| 等价类/边界值 | 已覆盖：未映射模块、非模块节点与空列表；嵌套路径；未选择替换保持；一次性节点迭代器 |
| 正常传参场景 | 已覆盖：仅恢复映射中的被替换模块 |
| 异常传参场景 | 未覆盖：没有稳定的异常契约 |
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

import operator
from torch.fx.experimental.optimization import reset_modules


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_changed_module_is_restored_in_root_and_lookup(self):
        original = torch.nn.ReLU()
        replacement = torch.nn.Sigmoid()
        root = torch.nn.Sequential(replacement, torch.nn.Identity())
        modules = dict(root.named_modules())
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        changed = graph.call_module("0", (value,))
        unchanged = graph.call_module("1", (value,))
        reset_modules([changed, unchanged], modules, {replacement: original})
        self.assertIs(root[0], original)
        self.assertIs(modules["0"], original)
        self.assertIs(modules["1"], root[1])

    def test_empty_mapping_leaves_modules_untouched(self):
        root = torch.nn.Sequential(torch.nn.ReLU())
        modules = dict(root.named_modules())
        before = modules.copy()
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        call = graph.call_module("0", (value,))
        function = graph.call_function(operator.neg, (value,))
        reset_modules([value, function, call], modules, {})
        self.assertEqual(modules, before)

    def test_empty_node_sequence_does_not_replace_modules(self):
        root = torch.nn.Sequential(torch.nn.ReLU())
        modules = dict(root.named_modules())
        original = root[0]
        reset_modules([], modules, {original: torch.nn.Sigmoid()})
        self.assertIs(root[0], original)

    def test_nested_module_is_restored_to_its_original_instance(self):
        from torch.fx.experimental.optimization import reset_modules as target
        original, replacement = torch.nn.ReLU(), torch.nn.Identity()
        root = torch.nn.Sequential(torch.nn.Sequential(replacement))
        node = torch.fx.Graph().call_module("0.0", ())
        modules = dict(root.named_modules())
        target([node], modules, {replacement: original})
        self.assertIs(root[0][0], original)

    def test_unselected_replacements_are_not_restored(self):
        from torch.fx.experimental.optimization import reset_modules as target
        left, right = torch.nn.Identity(), torch.nn.Identity()
        root = torch.nn.Sequential(left, right)
        node = torch.fx.Graph().call_module("0", ())
        target([node], dict(root.named_modules()), {right: torch.nn.ReLU()})
        self.assertIs(root[0], left)
        self.assertIs(root[1], right)

    def test_single_pass_node_iterator_is_supported(self):
        from torch.fx.experimental.optimization import reset_modules as target
        replacement, original = torch.nn.Identity(), torch.nn.ReLU()
        root = torch.nn.Sequential(replacement)
        node = torch.fx.Graph().call_module("0", ())
        target(iter([node]), dict(root.named_modules()), {replacement: original})
        self.assertIs(root[0], original)


if __name__ == "__main__":
    run_tests()
