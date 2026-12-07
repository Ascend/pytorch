# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.track_tensor 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.track_tensor
API 签名：track_tensor(tensor, proxy, *, constant, tracer) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | tensor、proxy、constant、tracer 均为必传参数 |
| 等价类/边界值 | 已覆盖：无常量及延迟 size proxy 强制执行；tracer 隔离；空 Tensor；符号转置步长 |
| 正常传参场景 | 已覆盖：Tensor/常量记录、覆盖更新与真实符号 size 绑定 |
| 异常传参场景 | 未覆盖：无稳定异常契约 |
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

from torch.fx.experimental import proxy_tensor as pt
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _tracer(self):
        tracer = pt.PythonKeyTracer()
        tracer.root = torch.nn.Module()
        tracer.graph = torch.fx.Graph()
        return tracer

    def test_tracking_records_proxy_and_constant(self):
        tracer = self._tracer()
        tensor = torch.empty(2, 3, device="meta")
        constant = torch.empty_like(tensor)
        first = tracer.create_proxy("placeholder", "first", (), {})
        pt.track_tensor(tensor, first, constant=constant, tracer=tracer)
        slot = pt.fetch_object_proxy(tracer, tensor)
        self.assertIs(slot.proxy, first)
        self.assertIs(slot.constant, constant)

    def test_tracking_again_replaces_proxy_and_constant(self):
        tracer = self._tracer()
        tensor = torch.empty(2, 3, device="meta")
        constant = torch.empty_like(tensor)
        first = tracer.create_proxy("placeholder", "first", (), {})
        second = tracer.create_proxy("placeholder", "second", (), {})
        pt.track_tensor(tensor, first, constant=constant, tracer=tracer)
        pt.track_tensor(tensor, second, constant=None, tracer=tracer)
        self.assertIs(pt.fetch_object_proxy(tracer, tensor).proxy, second)
        self.assertIsNone(pt.fetch_object_proxy(tracer, tensor).constant)

    def test_track_tensor_symbolic_sizes_receive_lazy_proxy_bindings(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        mode = FakeTensorMode(shape_env=env)
        tensor = mode.from_tensor(torch.empty(2, 3), static_shapes=False)
        tracer = self._tracer()
        proxy = tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(tensor, proxy, constant=None, tracer=tracer)
        size_proxy = pt.fetch_sym_proxy(tracer)(tensor.shape[0])
        self.assertIsInstance(size_proxy, torch.fx.Proxy)
        self.assertIs(size_proxy.node.target, torch.ops.aten.sym_size.int)
        self.assertIs(size_proxy.node.args[0], proxy.node)
        self.assertEqual(size_proxy.node.args[1], 0)
        self.assertFalse(tracer.enable_thunkify)

    def test_different_tracers_can_track_the_same_tensor_independently(self):
        value = torch.empty((2, 3), device="meta")
        left, right = self._tracer(), self._tracer()
        left_proxy = left.create_proxy("placeholder", "left", (), {})
        right_proxy = right.create_proxy("placeholder", "right", (), {})
        pt.track_tensor(value, left_proxy, constant=None, tracer=left)
        pt.track_tensor(value, right_proxy, constant=None, tracer=right)
        self.assertIs(pt.fetch_object_proxy(left, value).proxy, left_proxy)
        self.assertIs(pt.fetch_object_proxy(right, value).proxy, right_proxy)

    def test_empty_tensor_receives_a_valid_proxy_record(self):
        value = torch.empty((0, 3), device="meta")
        tracer = self._tracer()
        proxy = tracer.create_proxy("placeholder", "empty", (), {})
        pt.track_tensor(value, proxy, constant=None, tracer=tracer)
        self.assertTrue(pt.has_proxy_slot(value, tracer))
        self.assertIs(pt.fetch_object_proxy(tracer, value).proxy, proxy)

    def test_symbolic_transposed_strides_receive_lazy_proxy_bindings(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        mode = FakeTensorMode(shape_env=env)
        value = mode.from_tensor(torch.empty((2, 3)).transpose(0, 1), static_shapes=False)
        tracer = self._tracer()
        proxy = tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(value, proxy, constant=None, tracer=tracer)
        stride_proxy = pt.fetch_sym_proxy(tracer)(value.stride()[1])
        self.assertIs(stride_proxy.node.target, torch.ops.aten.sym_stride.int)
        self.assertEqual(stride_proxy.node.args, (proxy.node, 1))


if __name__ == "__main__":
    run_tests()
