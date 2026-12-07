# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.optimization.replace_node_module 接口功能正确性
API 名称：torch.fx.experimental.optimization.replace_node_module
API 签名：replace_node_module(node, modules, new_module) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | node、modules、new_module 均为必传参数 |
| 等价类/边界值 | 已覆盖：非字符串 target 拒绝；执行使用新模块；未替换模块保持；参数注册 |
| 正常传参场景 | 已覆盖：嵌套和根级模块双向替换 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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
from torch.fx.experimental.optimization import replace_node_module


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_replace_node_module_nested_replacement_updates_module_and_lookup(self):
        root = torch.nn.Module()
        root.child = torch.nn.Module()
        root.child.activation = torch.nn.ReLU()
        modules = dict(root.named_modules())
        graph = torch.fx.Graph()
        node = graph.call_module("child.activation", (graph.placeholder("x"),))
        replacement = torch.nn.Sigmoid()
        replace_node_module(node, modules, replacement)
        self.assertIs(root.child.activation, replacement)
        self.assertIs(modules["child.activation"], replacement)

    def test_replacing_direct_child_updates_root(self):
        root = torch.nn.Sequential(torch.nn.ReLU())
        modules = dict(root.named_modules())
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        node = graph.call_module("0", (value,))
        replacement = torch.nn.Identity()
        replace_node_module(node, modules, replacement)
        self.assertIs(root[0], replacement)

    def test_non_string_target_is_rejected(self):
        root = torch.nn.Sequential(torch.nn.ReLU())
        modules = dict(root.named_modules())
        graph = torch.fx.Graph()
        value = graph.placeholder("x")
        replacement = torch.nn.Identity()
        with self.assertRaisesRegex(AssertionError, "Expected str target"):
            replace_node_module(graph.call_function(operator.neg, (value,)), modules, replacement)

    def test_replaced_module_is_used_by_the_executable_graph(self):
        from torch.fx.experimental.optimization import replace_node_module as target
        module = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.ReLU()))
        node = next(node for node in module.graph.nodes if node.op == "call_module")
        target(node, dict(module.named_modules()), torch.nn.Identity())
        value = torch.tensor([-2.0, 3.0], device=self.device)
        torch.testing.assert_close(module(value).cpu(), value.cpu())

    def test_replacing_one_submodule_keeps_the_others(self):
        from torch.fx.experimental.optimization import replace_node_module as target
        root = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Sigmoid())
        modules = dict(root.named_modules())
        node = torch.fx.Graph().call_module("0", ())
        second = root[1]
        target(node, modules, torch.nn.Identity())
        self.assertIs(root[1], second)
        self.assertIs(modules["1"], second)

    def test_replacement_keeps_the_new_parameter_registration(self):
        from torch.fx.experimental.optimization import replace_node_module as target
        root = torch.nn.Sequential(torch.nn.Linear(3, 4, device="meta"))
        modules = dict(root.named_modules())
        node = torch.fx.Graph().call_module("0", ())
        replacement = torch.nn.Linear(3, 5, device="meta")
        target(node, modules, replacement)
        self.assertIs(dict(root.named_parameters())["0.weight"], replacement.weight)


if __name__ == "__main__":
    run_tests()
