# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.relu_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.relu_inference_rule
API 签名：relu_inference_rule(n, module_instance) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | n、module_instance 均为必传参数 |
| 等价类/边界值 | 已覆盖：完全 Dyn 输入与矛盾输出；完全动态；空输入；错误 IR 输入 |
| 正常传参场景 | 已覆盖：输入/输出注解合并与状态更新 |
| 异常传参场景 | 已覆盖：AssertionError、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import relu_inference_rule
from torch.fx.tensor_type import Dyn, TensorType


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _node(self, input_type, target=torch.relu, arguments=(), module=False):
        graph = torch.fx.Graph()
        argument = graph.placeholder("x", type_expr=input_type)
        if module:
            node = graph.call_module("layer", (argument, *arguments), {})
        else:
            node = graph.call_function(target, (argument, *arguments), {})
        node.type = Dyn
        graph.output(node)
        return argument, node


    def test_refines_complementary_annotations(self):
        argument, node = self._node(TensorType((2, Dyn)), module=True)
        node.type = TensorType((Dyn, 3))
        self.assertEqual(relu_inference_rule(node, torch.nn.ReLU()), TensorType((2, 3)))
        self.assertEqual(node.type, TensorType((2, 3)))
        self.assertEqual(argument.type, TensorType((2, Dyn)))

    def test_concrete_output_refines_dynamic_input_rank(self):
        argument, node = self._node(Dyn, module=True)
        node.type = TensorType((2, 3))
        self.assertEqual(relu_inference_rule(node, torch.nn.ReLU()), TensorType((2, 3)))
        self.assertEqual(argument.type, TensorType((Dyn, Dyn)))

    def test_incompatible_output_annotation_is_rejected(self):
        _, bad = self._node(TensorType((2, 3)), module=True)
        bad.type = TensorType((2, 4))
        with self.assertRaises(TypeError):
            relu_inference_rule(bad, torch.nn.ReLU())

    def test_whole_dynamic_input_and_output_remain_dynamic(self):
        from torch.fx.experimental.graph_gradual_typechecker import relu_inference_rule as target
        _, node = self._node(Dyn, module=True)
        self.assertEqual(target(node, torch.nn.ReLU()), Dyn)

    def test_zero_sized_input_refines_the_output_annotation(self):
        from torch.fx.experimental.graph_gradual_typechecker import relu_inference_rule as target
        _, node = self._node(TensorType((0, 3)), module=True)
        self.assertEqual(target(node, torch.nn.ReLU()), TensorType((0, 3)))

    def test_literal_source_is_not_a_valid_annotated_module_input(self):
        from torch.fx.experimental.graph_gradual_typechecker import relu_inference_rule as target
        graph = torch.fx.Graph()
        node = graph.call_function(tuple, (7,))
        with self.assertRaises(AssertionError):
            target(node, torch.nn.ReLU())


if __name__ == "__main__":
    run_tests()
