# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.has_proxy_slot 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.has_proxy_slot
API 签名：has_proxy_slot(obj, tracer) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | obj、tracer 均为必传参数 |
| 等价类/边界值 | 已覆盖：空 Tensor 与不合法对象；多个已注册 tracer；动态形状 Tensor 的 slot 查询不强制求值；查询无副作用 |
| 正常传参场景 | 已覆盖：注册前后 slot 存在性和 tracer 隔离 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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

    def test_slot_presence_changes_after_tracking_and_is_tracer_local(self):
        first, second = self._tracer(), self._tracer()
        tensor = torch.empty(2, 3, device="meta")
        self.assertFalse(pt.has_proxy_slot(tensor, first))
        proxy = first.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(tensor, proxy, constant=None, tracer=first)
        self.assertTrue(pt.has_proxy_slot(tensor, first))
        self.assertFalse(pt.has_proxy_slot(tensor, second))

    def test_empty_untracked_tensor_has_no_slot(self):
        tracer = self._tracer()
        self.assertFalse(pt.has_proxy_slot(torch.empty(0, device="meta"), tracer))

    def test_integer_is_not_a_tensor_slot_key(self):
        tracer = self._tracer()
        with self.assertRaisesRegex(AssertionError, "Expected Tensor or SymNode"):
            pt.has_proxy_slot(3, tracer)

    def test_two_registered_tracers_both_have_their_own_slot(self):
        value = torch.empty((2, 3), device="meta")
        left, right = self._tracer(), self._tracer()
        for tracer in (left, right):
            proxy = tracer.create_proxy("placeholder", "value", (), {})
            pt.track_tensor(value, proxy, constant=None, tracer=tracer)
        self.assertTrue(pt.has_proxy_slot(value, left))
        self.assertTrue(pt.has_proxy_slot(value, right))

    def test_symbolic_tensor_slot_presence_does_not_materialize_lazy_sizes(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        mode = FakeTensorMode(shape_env=env)
        value = mode.from_tensor(torch.empty((2, 3)), static_shapes=False)
        tracer = self._tracer()
        proxy = tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(value, proxy, constant=None, tracer=tracer)
        before = list(tracer.graph.nodes)
        self.assertTrue(pt.has_proxy_slot(value, tracer))
        self.assertEqual(list(tracer.graph.nodes), before)
        size_proxy = pt.fetch_sym_proxy(tracer)(value.shape[0])
        self.assertNotIn(size_proxy.node, before)

    def test_querying_a_missing_slot_does_not_register_one(self):
        tracer = self._tracer()
        value = torch.empty((2, 3), device="meta")
        self.assertFalse(pt.has_proxy_slot(value, tracer))
        self.assertIs(pt.fetch_object_proxy(tracer, value), value)
        self.assertEqual(list(tracer.graph.nodes), [])


if __name__ == "__main__":
    run_tests()
