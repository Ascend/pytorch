# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.reset 接口功能正确性
API 名称：torch.accelerator.Graph.reset
API 签名：reset(self) -> None
        （torch/accelerator/graphs.py L107-L114；删除实例当前持有的图，
        之后可重新捕获，并可在重捕获前改设 graph_pool/capture_error_mode）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 对未捕获的空实例 reset 属合法空操作    | 已覆盖（reset_fresh_graph_then_recapture）|
| 枚举选项     | 重捕获前后 capture_error_mode 属性可改设 | 已覆盖（reset_allows_new_capture_settings）|
| 参数类型     | 无入参（无参方法）                     | 不适用                             |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类/边界  | reset 前已捕获 + reset 后重捕获两种状态 | 已覆盖（reset_allows_recapture_after_replay）|
| 正常传参     | reset 后重捕获并 replay 数值正确       | 已覆盖（reset_allows_recapture_after_replay）|
| 异常传参     | 无异常路径（reset 对任意状态均合法）   | 不适用                             |
| 混合设备类型 | 捕获在当前设备侧流上进行，无跨设备输入 | 不适用                             |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- accelerator 不在 torch_npu.npu.__all__（145 条）内，transfer_to_npu 未换绑
  torch.accelerator。
- 实测 torch.accelerator.Graph 是 torch.accelerator.graphs.Graph（pybind11 over
  torch._C._acceleratorGraph），公开成员为 capture_begin / capture_end /
  capture_error_mode / debug_dump / enable_debug_mode / graph_pool / instantiate /
  pool / replay / reset。
- 实测 torch.accelerator.is_available() 为 True、current_accelerator() 返回
  device(type='npu')；capture_begin 在默认流上抛
  RuntimeError: NPU graphs must be captured on a non-default stream；
  pool() 未捕获时抛 RuntimeError: Called NPUGraph::pool() without a preceding
  successful capture。

未覆盖项及原因：
- reset 对共享内存池的释放语义（retain/release pool 细节）：属于后端
  分配器行为，NPU 侧实现不在本仓库，不做伪对照。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# The backend graph implementation registration is a version fact, so no
# module-level runtime probe is done: torch_npu registers a PrivateUse1
# implementation (torch_npu/csrc/core/npu/NPUGraph.cpp:735
# REGISTER_GRAPH_IMPL) covering capture_begin/end/replay, while upstream CUDA
# v2.15.0 registers none (construction raises "Graph is not supported on
# device type: ...", aten/src/ATen/accelerator/Graph.cpp). Functional cases
# on a backend without an implementation fail on construction; they are
# never skipped.


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGraphReset(TestCase):
    """Test cases for torch.accelerator.Graph.reset."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.reset requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_reset_fresh_graph_then_recapture(self):
        """reset() on a never-captured graph is legal and the graph stays reusable."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        ret = g.reset()
        self.assertIsNone(ret)
        # The reset instance can still capture and replay correctly.
        buf = torch.full((8,), 0.0, device=self.device)
        stream = torch.Stream()
        # Warm up the captured op on the capture stream outside the capture
        # window: stream capture forbids lazy init (module/handle loads).
        # A scratch tensor keeps buf at its initialized value.
        warm = torch.zeros(1, device=self.device)
        torch.accelerator.synchronize()
        with stream:
            warm.add_(2.0)
        torch.accelerator.synchronize()
        with stream, g:
            buf.add_(2.0)
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

    def test_reset_allows_recapture_after_replay(self):
        """After capture+replay, reset() enables a fresh capture with new values."""
        self._require_accelerator()
        buf = torch.full((4,), 1.0, device=self.device)
        g = torch.accelerator.Graph()
        stream = torch.Stream()
        # Warm up the captured op on the capture stream outside the capture
        # window (capture forbids lazy init); scratch keeps buf's value.
        warm = torch.zeros(1, device=self.device)
        torch.accelerator.synchronize()
        with stream:
            warm.add_(1.0)
        torch.accelerator.synchronize()
        with stream, g:
            buf.add_(1.0)
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

        ret = g.reset()
        self.assertIsNone(ret)
        # Recapture with a different deterministic write on the same instance.
        stream2 = torch.Stream()
        with stream2, g:
            buf.add_(4.0)
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 6.0))

    def test_reset_allows_new_capture_settings(self):
        """capture_error_mode/graph_pool can be reassigned before the next capture."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        g.reset()
        # Docstring contract (torch/accelerator/graphs.py L111-L112): set the
        # attributes beforehand to use different settings on the next capture.
        g.capture_error_mode = "thread_local"
        g.graph_pool = None
        self.assertEqual(g.capture_error_mode, "thread_local")
        self.assertIsNone(g.graph_pool)
        # The reconfigured instance still captures and replays correctly.
        buf = torch.full((4,), 2.0, device=self.device)
        stream = torch.Stream()
        # Warm up the captured op on the capture stream outside the capture
        # window: stream capture forbids lazy init (module/handle loads).
        # A scratch tensor keeps buf at its initialized value.
        warm = torch.zeros(1, device=self.device)
        torch.accelerator.synchronize()
        with stream:
            warm.add_(3.0)
        torch.accelerator.synchronize()
        with stream, g:
            buf.add_(3.0)
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 5.0))


if __name__ == "__main__":
    run_tests()
