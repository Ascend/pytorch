# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.linear_inference_rule 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.linear_inference_rule
API 签名：linear_inference_rule(n, module_instance) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | n、module_instance 均为必传参数 |
| 等价类/边界值 | 已覆盖：不兼容的输入注解；已有输出秩引导；输出注解冲突；完全动态 |
| 正常传参场景 | 已覆盖：模块参数参与推导、结果与节点状态 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import linear_inference_rule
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

    def test_inferred_shape_updates_node(self):
        argument, node = self._node(TensorType((2, 3, 4)), module=True)
        actual = linear_inference_rule(node, torch.nn.Linear(4, 7, device="meta"))
        self.assertEqual(actual, TensorType((2, 3, 7)))
        self.assertEqual(node.type, TensorType((2, 3, 7)))
        self.assertEqual(argument.type, TensorType((2, 3, 4)))

    def test_incompatible_input_annotation(self):
        _, node = self._node(TensorType((2, 3, 5)), module=True)
        with self.assertRaises(TypeError):
            linear_inference_rule(node, torch.nn.Linear(4, 7, device="meta"))

    def test_dynamic_input_uses_the_existing_output_rank(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_inference_rule as target
        argument, node = self._node(Dyn, module=True)
        node.type = TensorType((2, 7))
        self.assertEqual(target(node, torch.nn.Linear(4, 7, device="meta")), TensorType((2, 7)))
        self.assertEqual(argument.type, TensorType((Dyn, Dyn)))

    def test_inconsistent_existing_output_annotation_is_rejected(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_inference_rule as target
        _, node = self._node(TensorType((2, 4)), module=True)
        node.type = TensorType((2, 8))
        with self.assertRaises(TypeError):
            target(node, torch.nn.Linear(4, 7, device="meta"))

    def test_whole_dynamic_input_and_output_remain_dynamic(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_inference_rule as target
        _, node = self._node(Dyn, module=True)
        self.assertEqual(target(node, torch.nn.Linear(4, 7, device="meta")), Dyn)


if __name__ == "__main__":
    run_tests()
