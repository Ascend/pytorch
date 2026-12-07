# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.Graph.materialize_symint 接口功能正确性
API 名称：torch.fx.Graph.materialize_symint
API 签名：Graph.materialize_symint(self, value) -> Node | int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | value 为必传参数 |
| 等价类/边界值 | 已覆盖：零/负值、符号计算和缺失 producer；显式插入点；多个符号输入；缺失生产者的图保持 |
| 正常传参场景 | 已覆盖：int 保持与有生产节点的符号表达式物化 |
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

from torch.fx.experimental.symbolic_shapes import ShapeEnv


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_plain_integers_do_not_add_graph_nodes(self):
        graph = torch.fx.Graph()
        for value in (0, -3, 7):
            with self.subTest(value=value):
                self.assertEqual(graph.materialize_symint(value), value)
        self.assertEqual(list(graph.nodes), [])

    def test_float_is_rejected(self):
        graph = torch.fx.Graph()
        with self.assertRaises(TypeError):
            graph.materialize_symint(2.5)

    def test_existing_symbol_reuses_its_placeholder(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        graph = torch.fx.Graph()
        source = graph.placeholder("size")
        source.meta["val"] = value
        self.assertIs(graph.materialize_symint(value), source)

    def test_materialized_expression_executes_for_new_values(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        graph = torch.fx.Graph()
        source = graph.placeholder("size")
        source.meta["val"] = value
        result = graph.materialize_symint(value * 2 + 1)
        self.assertIsInstance(result, torch.fx.Node)
        graph.output(result)
        graph.lint()
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(3), 7)
        self.assertEqual(module(0), 1)

    def test_materialization_respects_an_explicit_body_insertion_point(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        size = env.create_unbacked_symint()
        graph = torch.fx.Graph()
        source = graph.placeholder("size")
        source.meta["val"] = size
        output = graph.output(source)
        with graph.inserting_before(output):
            result = graph.materialize_symint(size + 3)
        output.args = (result,)
        graph.lint()
        self.assertIs(list(graph.nodes)[-1], output)
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(2), 5)
        self.assertEqual(module(5), 8)

    def test_expression_combines_two_independent_symbolic_inputs(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        left, right = env.create_unbacked_symint(), env.create_unbacked_symint()
        graph = torch.fx.Graph()
        for name, value in (("left", left), ("right", right)):
            graph.placeholder(name).meta["val"] = value
        result = graph.materialize_symint(left * right + 1)
        graph.output(result)
        graph.lint()
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(3, 5), 16)
        self.assertEqual(module(0, 7), 1)

    def test_missing_symbol_producer_does_not_invent_a_placeholder(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        graph = torch.fx.Graph()
        with self.assertRaisesRegex(AssertionError, "no producer"):
            graph.materialize_symint(env.create_unbacked_symint())
        self.assertEqual(list(graph.nodes), [])


if __name__ == "__main__":
    run_tests()
