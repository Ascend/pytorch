# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.meta_tracer.gen_constructor_wrapper 接口功能正确性
API 名称：torch.fx.experimental.meta_tracer.gen_constructor_wrapper
API 签名：gen_constructor_wrapper(target) -> tuple[collections.abc.Callable[..., typing.Any], ~_C]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的零尺寸或标量输入 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：meta Tensor、对应 nn.Module 或真实 FX Proxy |
| 传参与不传参 | target 为必传参数 |
| 等价类/边界值 | 已覆盖：嵌套 Proxy 参数生成可执行 meta 图；关键字中的 Proxy；构造回调异常；多个符号维度的位置 |
| 正常传参场景 | 已覆盖：无 Proxy 的真实构造器参数和返回元数据 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 该接口用于 meta 分析；返回原输入的 override 仅验证元数据契约，不声明对应算子的数值正确性。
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

from torch.fx.experimental.meta_tracer import gen_constructor_wrapper
from torch.fx.proxy import GraphAppendingTracer


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_gen_constructor_wrapper_non_proxy_constructor_keeps_target_and_result_metadata(self):
        wrapped, target = gen_constructor_wrapper(torch.zeros)
        self.assertIs(target, torch.zeros)
        result = wrapped((2, 3), device="meta", dtype=torch.float16)
        self.assertEqual(result.shape, torch.Size([2, 3]))
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result.device.type, "meta")
        self.assertEqual(wrapped.__name__, target.__name__)

    def test_gen_constructor_wrapper_nested_proxy_argument_creates_constructor_node(self):
        graph = torch.fx.Graph()
        size = graph.placeholder("size")
        proxy = torch.fx.Proxy(size, GraphAppendingTracer(graph))
        wrapped, _ = gen_constructor_wrapper(torch.zeros)
        result = wrapped((proxy, 3), device="meta", dtype=torch.float32)
        self.assertIsInstance(result, torch.fx.Proxy)
        self.assertIs(result.node.target, torch.zeros)
        self.assertEqual(result.node.args, ((size, 3),))
        self.assertEqual(result.node.kwargs, {"device": "meta", "dtype": torch.float32})
        graph.output(result.node)
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(2).shape, torch.Size([2, 3]))
        graph.lint()

    def test_proxy_in_keyword_argument_creates_an_executable_constructor_node(self):
        from torch.fx.experimental.meta_tracer import gen_constructor_wrapper as target
        graph = torch.fx.Graph()
        tracer = GraphAppendingTracer(graph)
        size = tracer.create_proxy("placeholder", "size", (), {})
        wrapped, original = target(torch.empty)
        result = wrapped(size=(size, 3), device="meta")
        self.assertIs(result.node.target, original)
        graph.output(result.node)
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(2).shape, (2, 3))

    def test_ordinary_constructor_exception_is_not_hidden(self):
        from torch.fx.experimental.meta_tracer import gen_constructor_wrapper as target

        def constructor(value):
            raise ValueError("constructor failure")
        wrapped, original = target(constructor)
        self.assertIs(original, constructor)
        with self.assertRaisesRegex(ValueError, "constructor failure"):
            wrapped(3)

    def test_multiple_proxy_dimensions_keep_their_argument_positions(self):
        from torch.fx.experimental.meta_tracer import gen_constructor_wrapper as target
        graph = torch.fx.Graph()
        tracer = GraphAppendingTracer(graph)
        left = tracer.create_proxy("placeholder", "left", (), {})
        right = tracer.create_proxy("placeholder", "right", (), {})
        wrapped, _ = target(torch.empty)
        result = wrapped((left, right), device="meta")
        self.assertEqual(result.node.args, ((left.node, right.node),))
        graph.output(result.node)
        module = torch.fx.GraphModule({}, graph)
        self.assertEqual(module(2, 5).shape, (2, 5))


if __name__ == "__main__":
    run_tests()
