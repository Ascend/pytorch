# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.selective_decompose 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.selective_decompose
API 签名：selective_decompose(joint_gm, *args, decomposition, should_decompose, trace_joint_graph) -> fx.GraphModule

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | decomposition=None/空/非空映射，选中/未选中节点 |
| 枚举选项 | trace_joint_graph=False/True，节点选择回调的两种结果 |
| 参数类型 | GraphModule、Tensor、分解映射/回调和 primals/tangents 列表 |
| 传参与不传参 | 可变位置实参；三个关键字形参均必传 |
| 等价类/边界值 | 普通/joint 图、选中/未选中和改变输入；选择谓词异常 |
| 正常传参场景 | 选择性分解、两路 primals/tangents 结果和图结构 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 未覆盖：同一加速器输入，不涉及混合设备语义 |

未覆盖项及原因：
- 图执行方式：直接调用被测 tracing/dispatch 入口并执行返回的 FX 图；未覆盖 Inductor codegen。
- eager 对照：相同设备及输入下验证 ATen 图，包含不同输入的重复执行。
- autograd：联合图同时处理原始输入与切线；不覆盖端到端训练。
- RNG：使用确定输入。
- 参数类型：未覆盖未绑定形状 epoch 分支。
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

from torch.fx.experimental import proxy_tensor as pt


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _rewrite(self, selected):
        self.assertIsNotNone(self.device)
        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3) - 2

        def function(x):
            return torch.ops.aten.neg.default(x) + 2

        original = pt.make_fx(function, decomposition_table={})(value)
        rewritten = pt.selective_decompose(
            original, value, decomposition={torch.ops.aten.neg.default: lambda x: x * -1},
            should_decompose=lambda node: selected and node.target is torch.ops.aten.neg.default,
            trace_joint_graph=False,
        )
        for current in (value, value + 3):
            actual = rewritten(current)
            torch.testing.assert_close(actual.cpu(), function(current).cpu())
            self.assertEqual(actual.device.type, self.device_name)
            self.assertEqual(actual.shape, current.shape)
            self.assertEqual(actual.dtype, current.dtype)
        rewritten.graph.lint()
        return rewritten

    def test_selected_operator_is_replaced_with_decomposition(self):
        graph = self._rewrite(True)
        targets = [node.target for node in graph.graph.nodes if node.op == "call_function"]
        self.assertNotIn(torch.ops.aten.neg.default, targets)
        self.assertIn(torch.ops.aten.mul.Tensor, targets)

    def test_unselected_operator_is_preserved(self):
        graph = self._rewrite(False)
        self.assertTrue(any(node.target is torch.ops.aten.neg.default for node in graph.graph.nodes))

    def test_joint_graph_preserves_primal_and_tangent_inputs(self):
        value = torch.arange(6, dtype=torch.float32, device=self.device)
        tangent = torch.ones_like(value)

        def joint(primals, tangents):
            return [-primals[0], -tangents[0]]

        original = pt.make_fx(joint, decomposition_table={})([value], [tangent])
        rewritten = pt.selective_decompose(
            original, [value], [tangent], decomposition={torch.ops.aten.neg.default: lambda x: x * -1},
            should_decompose=lambda node: node.target is torch.ops.aten.neg.default, trace_joint_graph=True)
        inputs = [node.target.partition("_")[0] for node in rewritten.graph.nodes if node.op == "placeholder"]
        self.assertEqual(inputs, ["primals", "tangents"])
        targets = [node.target for node in rewritten.graph.nodes if node.op == "call_function"]
        self.assertNotIn(torch.ops.aten.neg.default, targets)
        self.assertIn(torch.ops.aten.mul.Tensor, targets)
        for left, right in ((value, tangent), (value + 2, tangent - 3)):
            torch.testing.assert_close(rewritten([left], [right]), joint([left], [right]))

    def test_selected_operator_without_decomposition_is_preserved(self):
        value = torch.tensor([2., -3.], device=self.device)
        original = pt.make_fx(torch.neg, decomposition_table={})(value)
        for table in (None, {}):
            with self.subTest(table=table):
                rewritten = pt.selective_decompose(original, value, decomposition=table,
                                                   should_decompose=lambda node: node.target is torch.ops.aten.neg.default,
                                                   trace_joint_graph=False)
                targets = [node.target for node in rewritten.graph.nodes if node.op == "call_function"]
                self.assertIn(torch.ops.aten.neg.default, targets)
                for current in (value, value + 1):
                    torch.testing.assert_close(rewritten(current), -current)

    def test_selection_predicate_exception_is_visible(self):
        value = torch.arange(6, device=self.device, dtype=torch.float32)
        original = pt.make_fx(lambda item: -item)(value)

        def fail(node):
            raise ValueError("selection predicate")
        with self.assertRaisesRegex(ValueError, "selection predicate"):
            pt.selective_decompose(original, value, decomposition={}, should_decompose=fail, trace_joint_graph=False)


if __name__ == "__main__":
    run_tests()
