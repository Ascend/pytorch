# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.make_fx 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.make_fx
API 签名：make_fx(f, decomposition_table=None, tracing_mode='real', _allow_non_fake_inputs=False, *, pre_dispatch=False,
    record_module_stack=False, _allow_fake_constant=False, _error_on_data_dependent_ops=True,
    record_stack_traces=False, proxy_module_inputs=False, _disable_torch_fn_metadata_mode=False, dynamic_shapes=None)
    -> Callable[..., GraphModule]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：未提供分解表、空分解表和自定义分解表 |
| 枚举选项 | 已覆盖：real、fake、symbolic 及非法模式 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | 覆盖捕获模式、分解、动态轴、数据依赖操作、非 Fake 输入及追踪元数据开关 |
| 等价类/边界值 | 已覆盖：非连续输入、不同输入重复执行及非法 mode；符号动态形状；显式分解；predispatch |
| 正常传参场景 | 已覆盖：真实与 fake ATen 图捕获、结构及设备数值 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
| 混合设备类型 | 未覆盖：同一加速器输入，不涉及混合设备语义 |

未覆盖项及原因：
- 参数类型：模块作为独立输入时，验证执行期读取实际传入模块的参数。
- 图执行方式：直接调用被测 tracing/dispatch 入口并执行返回的 FX 图；未覆盖 Inductor codegen。
- eager 对照：相同设备及输入下验证 ATen 图，包含不同输入的重复执行。
- autograd：未覆盖 backward；本文件验证前向捕获。
- RNG：使用确定输入。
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

    def _compare(self, graph, function, value):
        for current in (value, value + 0.4):
            actual, expected = graph(current), function(current)
            self.assertEqual(actual.keys(), expected.keys())
            for name in expected:
                torch.testing.assert_close(actual[name].cpu(), expected[name].cpu())
                self.assertEqual(actual[name].device.type, self.device_name)
                self.assertEqual(actual[name].shape, expected[name].shape)
                self.assertEqual(actual[name].dtype, expected[name].dtype)

    def test_make_fx_real_tracing_captures_aten_graph_and_executes_changed_inputs(self):
        self.assertIsNotNone(self.device)
        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3) / 4

        def function(x):
            return {"value": x.sin() + 2, "view": x.transpose(0, 1)}

        graph = pt.make_fx(function, record_stack_traces=True)(value)
        self.assertTrue(any(node.target is torch.ops.aten.sin.default for node in graph.graph.nodes))
        graph.graph.lint()
        self._compare(graph, function, value)

    def test_fake_tracing_runs_device_inputs(self):
        self.assertIsNotNone(self.device)
        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(3, 2).transpose(0, 1)

        def function(x):
            return {"value": x.cos() * 3, "view": x.transpose(0, 1)}
        graph = pt.make_fx(function, tracing_mode="fake", decomposition_table={})(value)
        self._compare(graph, function, value)

    def test_invalid_tracing_mode_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "tracing_mode must be"):
            pt.make_fx(torch.neg, tracing_mode="invalid")

    def test_symbolic_capture_executes_multiple_runtime_shapes(self):
        def function(value):
            return value.sin().reshape(value.shape[0], -1)
        value = torch.arange(6, device=self.device, dtype=torch.float32).reshape(2, 3)
        graph = pt.make_fx(function, tracing_mode="symbolic")(value)
        for shape in ((2, 3), (4, 3)):
            current = torch.arange(shape[0] * shape[1], device=self.device, dtype=torch.float32).reshape(shape)
            torch.testing.assert_close(graph(current).cpu(), function(current).cpu())
        graph.graph.lint()

    def test_explicit_decomposition_replaces_the_selected_aten_operation(self):
        value = torch.arange(6, device=self.device, dtype=torch.float32)

        def function(value):
            return torch.ops.aten.neg.default(value)
        graph = pt.make_fx(function, decomposition_table={torch.ops.aten.neg.default: lambda item: item * -1})(value)
        self.assertFalse(any(node.target is torch.ops.aten.neg.default for node in graph.graph.nodes))
        for current in (value, value + 1):
            torch.testing.assert_close(graph(current).cpu(), (-current).cpu())

    def test_pre_dispatch_keeps_matmul_as_a_single_aten_operation(self):
        def matrix_product(left, right):
            return torch.matmul(left, right)

        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3)
        weight = torch.arange(12, dtype=torch.float32, device=self.device).reshape(3, 4)
        graph = pt.make_fx(matrix_product, pre_dispatch=True)(value, weight)
        targets = [node.target for node in graph.graph.nodes if node.op == "call_function"]
        self.assertIn(torch.ops.aten.matmul.default, targets)
        self.assertNotIn(torch.ops.aten.mm.default, targets)
        torch.testing.assert_close(graph(value + 1, weight), matrix_product(value + 1, weight))

    def test_nonfake_constant_can_be_used_in_fake_tracing_when_allowed(self):
        value = torch.arange(3, device=self.device, dtype=torch.float32)
        constant = torch.ones_like(value)

        def add_constant(x):
            return x + constant

        graph = pt.make_fx(add_constant, tracing_mode="fake", _allow_non_fake_inputs=True)(value)
        torch.testing.assert_close(graph(value + 1), add_constant(value + 1))

    def test_data_dependent_scalar_extraction_requires_opt_in(self):
        def scale(x):
            return x * x.sum().item()

        with self.assertRaises(RuntimeError):
            pt.make_fx(scale)(torch.ones(2, device=self.device))

    def test_opt_in_to_data_dependent_ops_captures_example_scalar(self):
        def scale(x):
            return x * x.sum().item()

        example = torch.tensor([1.0, 2.0], device=self.device)
        graph = pt.make_fx(scale, _error_on_data_dependent_ops=False)(example)
        current = torch.tensor([4.0, 5.0], device=self.device)
        torch.testing.assert_close(graph(current), current * 3)

    def test_recorded_stack_points_back_to_traced_forward(self):
        from unittest.mock import patch
        from torch.fx import config as fx_config

        def forward(x):
            return x.sin()

        with patch.object(fx_config, "do_not_emit_stack_traces", False):
            graph = pt.make_fx(forward, record_stack_traces=True)(torch.ones(2, device=self.device))
        sin = next(node for node in graph.graph.nodes if node.target is torch.ops.aten.sin.default)
        self.assertIn("forward", sin.meta["stack_trace"])

    def test_disabling_torch_function_metadata_keeps_module_stack(self):
        module = torch.nn.Sequential(torch.nn.ReLU())

        def forward(x):
            return module(x)

        forward._orig_mod = module
        graph = pt.make_fx(forward, record_module_stack=True, _disable_torch_fn_metadata_mode=True)(
            torch.ones(2, device=self.device))
        relu = next(node for node in graph.graph.nodes if node.target is torch.ops.aten.relu.default)
        self.assertTrue(relu.meta["nn_module_stack"])
        self.assertNotIn("torch_fn", relu.meta)

    def test_declared_dynamic_axis_is_unbacked_in_fake_mode(self):
        from torch.fx.experimental.dynamic_spec import ParamsSpec, ShapeVar, ShapesSpec, TensorSpec

        def forward(x):
            return x.sin()

        sample = torch.ones(2, 3, device=self.device)
        for form in (dict, ParamsSpec, ShapesSpec):
            with self.subTest(form=form.__name__):
                spec = form({"x": TensorSpec([ShapeVar("batch", min=0, max=16), None])})
                graph = pt.make_fx(forward, tracing_mode="fake", dynamic_shapes=spec)(sample)
                placeholder = next(node for node in graph.graph.nodes if node.op == "placeholder")
                batch, columns = placeholder.meta["val"].shape
                self.assertIsInstance(batch, torch.SymInt)
                self.assertFalse(batch.node.has_hint())
                self.assertEqual(columns, 3)
                changed = torch.ones(4, 3, device=self.device)
                torch.testing.assert_close(graph(changed), forward(changed))

    def test_fake_constant_is_retained_as_an_operand(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            value = torch.empty(2, 3, device=self.device)
            constant = torch.empty(2, 3, device=self.device)
            graph = pt.make_fx(lambda x: x + constant, tracing_mode="fake", _allow_fake_constant=True)(value)
        add = next(node for node in graph.graph.nodes if node.target is torch.ops.aten.add.Tensor)
        self.assertEqual(tuple(operand.op for operand in add.args), ("placeholder", "get_attr"))

    def test_module_argument_reads_the_runtime_parameter_when_proxied(self):
        def weight(module):
            return module.weight.neg()

        first = torch.nn.Linear(2, 1, bias=False, device=self.device)
        second = torch.nn.Linear(2, 1, bias=False, device=self.device)
        with torch.no_grad():
            first.weight.fill_(2)
            second.weight.fill_(5)
        graph = pt.make_fx(weight, proxy_module_inputs=True)(first)
        torch.testing.assert_close(graph(first), -first.weight)
        torch.testing.assert_close(graph(second), -second.weight)


if __name__ == "__main__":
    run_tests()
