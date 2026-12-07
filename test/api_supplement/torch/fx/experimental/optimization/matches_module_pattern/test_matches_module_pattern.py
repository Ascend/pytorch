# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.optimization.matches_module_pattern 接口功能正确性
API 名称：torch.fx.experimental.optimization.matches_module_pattern
API 签名：matches_module_pattern(pattern, node, modules) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | pattern、node、modules 均为必传参数 |
| 等价类/边界值 | 已覆盖：类型次序错误、非模块节点和缺失模块；单元素模式；函数生产者；输入映射保持 |
| 正常传参场景 | 已覆盖：两模块模式按顺序与精确类型匹配 |
| 异常传参场景 | 未覆盖：没有稳定的异常契约 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 参数类型：仅覆盖源码支持的两节点模式，未声明任意长度模式匹配。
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

from torch.fx.experimental.optimization import matches_module_pattern


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _fixture(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4, device="meta"), torch.nn.ReLU())
        module = torch.fx.symbolic_trace(model)
        nodes = [node for node in module.graph.nodes if node.op == "call_module"]
        return module, nodes

    def test_producer_and_consumer_match_in_declared_order(self):
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        self.assertTrue(matches_module_pattern((torch.nn.Linear, torch.nn.ReLU), nodes[1], modules))

    def test_reversed_module_order_is_rejected(self):
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        self.assertFalse(matches_module_pattern((torch.nn.ReLU, torch.nn.Linear), nodes[1], modules))

    def test_a_base_class_does_not_match_its_subclass(self):
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        self.assertFalse(matches_module_pattern((torch.nn.Module, torch.nn.ReLU), nodes[1], modules))

    def test_placeholder_cannot_match_a_module(self):
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        pattern = (torch.nn.Linear, torch.nn.ReLU)
        self.assertFalse(matches_module_pattern(pattern, next(iter(module.graph.nodes)), modules))

    def test_missing_submodule_lookup_prevents_match(self):
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        pattern = (torch.nn.Linear, torch.nn.ReLU)
        modules.pop(nodes[0].target)
        self.assertFalse(matches_module_pattern(pattern, nodes[1], modules))

    def test_one_type_pattern_matches_the_producer_module(self):
        from torch.fx.experimental.optimization import matches_module_pattern as target
        module, nodes = self._fixture()
        self.assertTrue(target((torch.nn.Linear,), nodes[1], dict(module.named_modules())))

    def test_call_function_producer_does_not_match_a_module_pattern(self):
        from torch.fx.experimental.optimization import matches_module_pattern as target
        module, nodes = self._fixture()
        source = next(iter(module.graph.nodes))
        function = module.graph.call_function(torch.neg, (source,))
        nodes[1].args = (function,)
        self.assertFalse(target((torch.nn.Linear, torch.nn.ReLU), nodes[1], dict(module.named_modules())))

    def test_classification_does_not_modify_the_module_lookup(self):
        from torch.fx.experimental.optimization import matches_module_pattern as target
        module, nodes = self._fixture()
        modules = dict(module.named_modules())
        before = dict(modules)
        target((torch.nn.Linear, torch.nn.ReLU), nodes[1], modules)
        self.assertEqual(modules, before)


if __name__ == "__main__":
    run_tests()
