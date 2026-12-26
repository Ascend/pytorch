# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.capture_begin 接口功能正确性
API 名称：torch.accelerator.Graph.capture_begin
API 签名：capture_begin(self) -> None
        （torch/accelerator/graphs.py L76-L85；内部把构造时的 pool 与
        capture_error_mode 转发给 C++ 层 capture_begin）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无可选参数                 | 不适用                             |
| 枚举选项     | capture_error_mode 非默认枚举值功能可用 | 已覆盖（thread_local_mode_captures）|
| 参数类型     | pool 非 tuple 类型触发 pybind TypeError | 已覆盖（pool_wrong_type_raises_type_error）|
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（capture_begin_records_work）|
| 等价类/边界  | 默认流上开启捕获属非法态               | 已覆盖（default_stream_capture_raises）|
| 正常传参     | 侧流上 begin→记录→end→replay 数值正确  | 已覆盖（capture_begin_records_work）|
| 异常传参     | 非法 capture_error_mode → RuntimeError | 已覆盖（unknown_capture_error_mode_raises）|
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
- 同一 Graph 实例重复 capture_begin（未先 capture_end）的错误路径：
  C++ 侧校验顺序依赖后端实现（CUDA: aten/src/ATen/cuda/CUDAGraph.cpp
  L131），NPU 侧实现不在本仓库、错误时机不可稳定断言，不做伪对照。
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
class TestGraphCaptureBegin(TestCase):
    """Test cases for torch.accelerator.Graph.capture_begin."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.capture_begin requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_capture_begin_records_work(self):
        """capture_begin() returns None and records side-stream work for replay."""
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
            ret = g.capture_begin()
            self.assertIsNone(ret)
            buf.add_(1.0)
            g.capture_end()
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        # Initialization write on the default stream + one replayed add_.
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

    def test_thread_local_mode_captures(self):
        """A non-default capture_error_mode still captures and replays correctly."""
        self._require_accelerator()
        buf = torch.full((4,), 1.0, device=self.device)
        g = torch.accelerator.Graph(capture_error_mode="thread_local")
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

    def test_unknown_capture_error_mode_raises(self):
        """An unknown capture_error_mode raises RuntimeError before capture."""
        self._require_accelerator()
        g = torch.accelerator.Graph(capture_error_mode="bogus")
        # Validated in the pybind layer before any backend call
        # (torch/csrc/DeviceAccelerator.cpp:204-216), so the message is
        # backend-independent.
        with self.assertRaises(RuntimeError) as ctx:
            g.capture_begin()
        self.assertIn("Unknown capture error mode", str(ctx.exception))

    def test_pool_wrong_type_raises_type_error(self):
        """A non-tuple pool fails pybind conversion at capture_begin."""
        self._require_accelerator()
        g = torch.accelerator.Graph(pool=123)
        # pool is bound as std::optional<MempoolId_t>, i.e. a (int, int)
        # pair (torch/csrc/DeviceAccelerator.cpp:198); a bare int cannot
        # convert, and argument conversion fails before the C++ body runs.
        with self.assertRaises(TypeError):
            g.capture_begin()

    def test_default_stream_capture_raises(self):
        """capture_begin on the default stream is not allowed."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        # Stream capture is not allowed on the default stream (CUDA check:
        # aten/src/ATen/cuda/CUDAGraph.cpp:139). Assert the error type only;
        # the message wording is backend-specific.
        with self.assertRaises(RuntimeError):
            g.capture_begin()


if __name__ == "__main__":
    run_tests()
