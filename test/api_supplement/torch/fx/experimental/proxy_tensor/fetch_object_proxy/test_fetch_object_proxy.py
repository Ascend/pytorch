# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.fetch_object_proxy 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.fetch_object_proxy
API 签名：fetch_object_proxy(tracer, t) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | tracer、t 均为必传参数 |
| 等价类/边界值 | 已覆盖：无记录、空 Tensor 与 tracer 隔离；常量引用；slot 更新；同 Tensor 的 tracer 隔离 |
| 正常传参场景 | 已覆盖：按 tracer 获取真实 Tensor proxy 记录 |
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

    def test_fetch_object_proxy_tracked_tensor_returns_proxy_record_with_original_proxy(self):
        tracer = self._tracer()
        tensor = torch.empty(2, 3, device="meta")
        proxy = tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(tensor, proxy, constant=None, tracer=tracer)
        slot = pt.fetch_object_proxy(tracer, tensor)
        self.assertIs(slot.proxy, proxy)
        self.assertIsNone(slot.constant)

    def test_untracked_tensor_returns_original(self):
        tracer = self._tracer()
        tensor = torch.empty(0, device="meta")
        self.assertIs(pt.fetch_object_proxy(tracer, tensor), tensor)

    def test_tracked_tensor_from_another_tracer_returns_original(self):
        first, second = self._tracer(), self._tracer()
        tensor = torch.empty(0, device="meta")
        proxy = first.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(tensor, proxy, constant=None, tracer=first)
        self.assertIs(pt.fetch_object_proxy(second, tensor), tensor)

    def test_constant_tensor_reference_is_preserved_in_the_proxy_record(self):
        tracer = self._tracer()
        value = torch.empty((2, 3), device="meta")
        constant = torch.empty_like(value)
        proxy = tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(value, proxy, constant=constant, tracer=tracer)
        self.assertIs(pt.fetch_object_proxy(tracer, value).constant, constant)

    def test_lookup_observes_the_latest_proxy_slot_registration(self):
        tracer = self._tracer()
        value = torch.empty((2, 3), device="meta")
        first = tracer.create_proxy("placeholder", "first", (), {})
        second = tracer.create_proxy("placeholder", "second", (), {})
        pt.track_tensor(value, first, constant=None, tracer=tracer)
        pt.track_tensor(value, second, constant=None, tracer=tracer)
        self.assertIs(pt.fetch_object_proxy(tracer, value).proxy, second)

    def test_same_tensor_can_have_independent_records_for_two_tracers(self):
        left, right = self._tracer(), self._tracer()
        value = torch.empty((2, 3), device="meta")
        left_proxy = left.create_proxy("placeholder", "left", (), {})
        right_proxy = right.create_proxy("placeholder", "right", (), {})
        pt.track_tensor(value, left_proxy, constant=None, tracer=left)
        pt.track_tensor(value, right_proxy, constant=None, tracer=right)
        self.assertIs(pt.fetch_object_proxy(left, value).proxy, left_proxy)
        self.assertIs(pt.fetch_object_proxy(right, value).proxy, right_proxy)


if __name__ == "__main__":
    run_tests()
