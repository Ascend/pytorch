# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.capture_end 接口功能正确性
API 名称：torch.accelerator.Graph.capture_end
API 签名：capture_end(self) -> None
        （torch/accelerator/graphs.py L87-L93；keep_graph=False 时
        capture_end 内部自动 instantiate，随后即可直接 replay）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                 | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（无参方法）                     | 不适用                             |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（capture_end_auto_instantiates）|
| 等价类/边界  | 未开启捕获即调用 capture_end 的非法态  | 已覆盖（capture_end_before_begin_raises）|
| 正常传参     | begin→end 后无需显式 instantiate 即可 replay | 已覆盖（capture_end_auto_instantiates）|
| 异常传参     | 未捕获即 capture_end → RuntimeError    | 已覆盖（capture_end_before_begin_raises）|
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
- capture_begin 与 capture_end 在不同流上调用（"Capture must end on the
  same stream it began on"，aten/src/ATen/cuda/CUDAGraph.cpp:224）：
  依赖后端实现的流校验细节，NPU 侧实现不在本仓库，不做伪对照。
- capture_end 重复调用：后端校验时机与流状态耦合，无法稳定断言。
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
class TestGraphCaptureEnd(TestCase):
    """Test cases for torch.accelerator.Graph.capture_end."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.capture_end requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_capture_end_auto_instantiates(self):
        """capture_end() returns None; keep_graph=False auto-instantiates for replay."""
        self._require_accelerator()
        buf = torch.full((8,), 1.0, device=self.device)
        g = torch.accelerator.Graph()
        stream = torch.Stream()
        # Warm up the captured op on the capture stream outside the capture
        # window: stream capture forbids lazy init (module/handle loads).
        # A scratch tensor keeps buf at its initialized value.
        warm = torch.zeros(1, device=self.device)
        torch.accelerator.synchronize()
        with stream:
            warm.add_(1.0)
        torch.accelerator.synchronize()
        with stream:
            g.capture_begin()
            buf.add_(1.0)
            ret = g.capture_end()
        self.assertIsNone(ret)
        torch.accelerator.synchronize()
        # keep_graph=False (default): capture_end already instantiated, so
        # replay must work without an explicit instantiate() call
        # (torch/accelerator/graphs.py L18-L19).
        g.replay()
        torch.accelerator.synchronize()
        # Initialization write + one replayed add_.
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

    def test_capture_end_before_begin_raises(self):
        """capture_end() without a preceding capture_begin raises RuntimeError."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        # Backend check "capture_end() called before capture_begin()"
        # (aten/src/ATen/cuda/CUDAGraph.cpp:234-236). Assert the error type
        # only; the message wording is backend-specific.
        with self.assertRaises(RuntimeError):
            g.capture_end()


if __name__ == "__main__":
    run_tests()
