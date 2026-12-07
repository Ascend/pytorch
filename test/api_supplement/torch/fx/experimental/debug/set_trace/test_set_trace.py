# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.debug.set_trace 接口功能正确性
API 名称：torch.fx.experimental.debug.set_trace
API 签名：set_trace(gm) -> torch.fx.graph_module.GraphModule

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | gm 为必传参数 |
| 等价类/边界值 | 已覆盖：已有代码转换器组合及作用域退出恢复；每次调用的断点；断点异常；IR 节点保持 |
| 正常传参场景 | 已覆盖：实际生成代码包含并调用 breakpoint，前向值保持 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- mock 仅替代交互式 pdb 回调，避免阻塞自动化；未模拟设备能力或图后端。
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

from unittest import mock
from torch.fx.experimental.debug import set_trace


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_set_trace_inserts_live_breakpoint_and_keeps_forward_result(self):
        module = torch.fx.symbolic_trace(lambda value: value + 3)
        self.assertIs(set_trace(module), module)
        self.assertIn("pdb.set_trace()", module.code)
        with mock.patch("pdb.set_trace") as breakpoint:
            self.assertEqual(module(4), 7)
        breakpoint.assert_called_once_with()

    def test_existing_codegen_transformer_is_composed(self):
        module = torch.fx.symbolic_trace(lambda value: value * 2)

        def transformer(previous):
            def body_transform(body):
                return ["# prior-transformer\n", *(previous(body) if previous else body)]

            return body_transform
        with module.graph.on_generate_code(transformer):
            set_trace(module)
            self.assertIn("prior-transformer", module.code)
            with mock.patch("pdb.set_trace") as breakpoint:
                self.assertEqual(module(3), 6)
            breakpoint.assert_called_once_with()

    def test_breakpoint_codegen_is_scoped(self):
        module = torch.fx.symbolic_trace(lambda value: value * 2)
        set_trace(module)
        module.recompile()
        with mock.patch("pdb.set_trace") as breakpoint:
            self.assertEqual(module(4), 8)
        breakpoint.assert_not_called()

    def test_breakpoint_is_reached_on_each_graph_invocation(self):
        module = set_trace(torch.fx.symbolic_trace(lambda value: value + 1))
        with mock.patch("pdb.set_trace") as breakpoint:
            self.assertEqual(module(2), 3)
            self.assertEqual(module(4), 5)
        self.assertEqual(breakpoint.call_count, 2)

    def test_breakpoint_error_is_visible_to_the_graph_caller(self):
        module = set_trace(torch.fx.symbolic_trace(lambda value: value + 1))
        with mock.patch("pdb.set_trace", side_effect=ValueError("debug callback")):
            with self.assertRaisesRegex(ValueError, "debug callback"):
                module(2)

    def test_adding_a_breakpoint_does_not_change_graph_ir_nodes(self):
        module = torch.fx.symbolic_trace(lambda value: value * 2)
        before = tuple(module.graph.nodes)
        set_trace(module)
        self.assertEqual(tuple(module.graph.nodes), before)
        with mock.patch("pdb.set_trace"):
            self.assertEqual(module(3), 6)


if __name__ == "__main__":
    run_tests()
