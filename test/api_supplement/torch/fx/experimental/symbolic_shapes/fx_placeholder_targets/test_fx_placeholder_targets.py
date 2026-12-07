# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.fx_placeholder_targets 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.fx_placeholder_targets
API 签名：fx_placeholder_targets(gm) -> list[str]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | gm 为必传参数 |
| 等价类/边界值 | 已覆盖：零 placeholder 和默认值 placeholder；Node 名称与参数目标区别；未使用参数；返回容器独立 |
| 正常传参场景 | 已覆盖：只返回 placeholder 且顺序保持 |
| 异常传参场景 | 不适用：有效符号输入的确定结果 |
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

from torch.fx.experimental.symbolic_shapes import fx_placeholder_targets


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_only_placeholders_are_returned_in_graph_order(self):
        graph = torch.fx.Graph()
        left = graph.placeholder("left")
        right = graph.placeholder("right")
        result = graph.call_function(torch.add, (left, right))
        graph.output(result)
        self.assertEqual(fx_placeholder_targets(torch.fx.GraphModule({}, graph)), ["left", "right"])

    def test_no_placeholders_produces_an_empty_list(self):
        graph = torch.fx.Graph()
        graph.output(3)
        self.assertEqual(fx_placeholder_targets(torch.fx.GraphModule({}, graph)), [])

    def test_optional_placeholder_remains_in_signature(self):
        graph = torch.fx.Graph()
        value = graph.placeholder("optional", default_value=4)
        graph.output(value)
        self.assertEqual(fx_placeholder_targets(torch.fx.GraphModule({}, graph)), ["optional"])

    def test_target_names_are_independent_of_generated_node_names(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("actual_argument")
        source.name = "renamed_node"
        graph.output(source)
        self.assertEqual(fx_placeholder_targets(torch.fx.GraphModule({}, graph)), ["actual_argument"])

    def test_unused_placeholder_is_still_a_declared_argument(self):
        graph = torch.fx.Graph()
        graph.placeholder("unused")
        graph.output(7)
        self.assertEqual(fx_placeholder_targets(torch.fx.GraphModule({}, graph)), ["unused"])

    def test_returned_target_list_does_not_modify_the_graph_signature(self):
        module = torch.fx.symbolic_trace(torch.nn.Identity())
        before = fx_placeholder_targets(module)
        result = fx_placeholder_targets(module)
        result.clear()
        self.assertEqual(fx_placeholder_targets(module), before)


if __name__ == "__main__":
    run_tests()
