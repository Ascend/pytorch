# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.regional_inductor.regional_inductor 接口功能正确性
API 名称：torch.fx.passes.regional_inductor.regional_inductor
API 签名：regional_inductor(gm, *example_args) -> torch.fx.graph_module.GraphModule

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：没有标记区域 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX GraphModule，零个或一个 Tensor 示例参数；区域标记及配置字典 |
| 传参与不传参 | 常量图省略 example_args，设备图传入 Tensor 示例 |
| 等价类/边界值 | 已覆盖：已标记或未标记的区域、无输入常量图、嵌套输出与非法配置键 |
| 正常传参场景 | 已覆盖：直接 regional_inductor 编译标记区域并执行真实设备结果 |
| 异常传参场景 | 已覆盖：不存在的 Inductor 配置键触发 ValueError |
| 混合设备类型 | 未覆盖：单设备图，无混合设备输入 |

未覆盖项及原因：
- 图执行方式：直接区域编译，核对 standalone_compile 的子图算子、产物对象及输出依赖。
- eager 对照：两组同设备输入，标记区域编译后与原函数对照。
- autograd：未覆盖区域 backward 及序列化的 RegionalOutputCode。
- RNG：确定输入。
- 参数类型：未覆盖嵌套 HOP、异构区域配置和跨 shape 重编译。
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

from unittest.mock import patch
import torch._functorch.config as functorch_config
import torch._inductor
from torch._guards import TracingContext, tracing
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.regional_inductor import regional_inductor


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    @staticmethod
    def _function(x):
        return x.sin() * 2 + 1

    def _trace_region(self, annotation=None):
        self.assertIsNotNone(self.device)
        self.addCleanup(torch._dynamo.reset)
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3) / 5
        fake_mode = FakeTensorMode(shape_env=env)
        with fake_mode:
            example = fake_mode.from_tensor(value, static_shapes=True)
            graph = make_fx(self._function)(example)
        if annotation is not None:
            for node in graph.graph.nodes:
                if node.target in (torch.ops.aten.sin.default, torch.ops.aten.mul.Tensor):
                    node.meta["custom"] = {"compile_with_inductor": annotation}
        return graph, example, fake_mode, value

    def _compile_region(self, graph, example, fake_mode):
        real_compile = torch._inductor.standalone_compile
        calls = []

        def recording_compile(subgraph, *args, **kwargs):
            targets = [node.target for node in subgraph.graph.nodes if node.op == "call_function"]
            artifact = real_compile(subgraph, *args, **kwargs)
            calls.append((targets, artifact))
            return artifact

        with functorch_config.patch(force_autograd_cache=False):
            with patch.object(torch._inductor, "standalone_compile", recording_compile):
                with tracing(TracingContext(fake_mode)):
                    result = regional_inductor(graph, example)
        return result, calls

    def _assert_device_results(self, graph, value):
        for current in (value, value + 0.4):
            actual = graph([current]) if getattr(graph, "_boxed_call", False) else graph(current)
            torch.testing.assert_close(actual, self._function(current))

    def _output_depends_on(self, node, dependency):
        if node is dependency:
            return True
        return any(self._output_depends_on(parent, dependency) for parent in node.all_input_nodes)

    def test_marked_operations_feed_the_output_through_the_compiled_artifact(self):
        from torch._inductor.standalone_compile import AOTCompiledArtifact

        graph, example, mode, value = self._trace_region(annotation=0)
        result, calls = self._compile_region(graph, example, mode)
        self.assertEqual(len(calls), 1)
        targets, artifact = calls[0]
        self.assertCountEqual(targets, [torch.ops.aten.sin.default, torch.ops.aten.mul.Tensor])
        self.assertIsInstance(artifact, AOTCompiledArtifact)
        artifact_calls = [node for node in result.graph.nodes if node.op == "call_function"
                          and getattr(node.target, "__wrapped__", None) is artifact]
        self.assertEqual(len(artifact_calls), 1)
        self.assertTrue(self._output_depends_on(result.graph.output_node(), artifact_calls[0]))
        self._assert_device_results(result, value)

    def test_unmarked_graph_executes_without_compiling_a_region(self):
        graph, example, mode, value = self._trace_region()
        result, calls = self._compile_region(graph, example, mode)
        self.assertEqual(calls, [])
        self._assert_device_results(result, value)

    def test_unmarked_constant_graph_supports_no_example_arguments(self):
        module = torch.fx.symbolic_trace(lambda: 7)
        with functorch_config.patch(force_autograd_cache=False):
            result = regional_inductor(module)
        self.assertEqual(result(), 7)

    def test_unknown_inductor_config_key_is_rejected(self):
        annotation = {"inductor_configs": {"unknown_regional_test_setting": True}}
        graph, example, mode, _ = self._trace_region(annotation)
        with tracing(TracingContext(mode)):
            with self.assertRaisesRegex(ValueError, "Invalid inductor config key 'unknown_regional_test_setting'"):
                regional_inductor(graph, example)

    def test_unmarked_graph_keeps_nested_return_structure(self):
        module = torch.fx.symbolic_trace(lambda value: {"value": value + 1, "other": (value * 2,)})
        with functorch_config.patch(force_autograd_cache=False):
            result = regional_inductor(module)
        self.assertEqual(result(3), {"value": 4, "other": (6,)})


if __name__ == "__main__":
    run_tests()
