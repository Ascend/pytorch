# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.replay 接口功能正确性
API 名称：torch.accelerator.Graph.replay
API 签名：replay(self) -> None
        （torch/accelerator/graphs.py L103-L105；重复执行捕获的操作，
        keep_graph=True 且未显式 instantiate 时首次 replay 惰性实例化）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                 | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参（无参方法）                     | 不适用                             |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（replay_reruns_captured_ops）|
| 等价类/边界  | 未完成捕获即 replay 的非法态           | 已覆盖（replay_without_capture_raises）|
| 正常传参     | 默认流初始化→侧流捕获→replay 数值为两次写入结果 | 已覆盖（replay_reruns_captured_ops）|
| 异常传参     | 未捕获即 replay → RuntimeError         | 已覆盖（replay_without_capture_raises）|
| 混合设备类型 | 捕获与回放均在当前加速器设备上进行     | 不适用                             |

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
- 无（本接口的可稳定断言契约已全部落在上述用例）。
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
class TestGraphReplay(TestCase):
    """Test cases for torch.accelerator.Graph.replay."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.replay requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_replay_reruns_captured_ops(self):
        """Default-stream init, side-stream capture, replay: two writes total."""
        self._require_accelerator()
        # Initialization write on the default stream.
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
            g.capture_end()
        torch.accelerator.synchronize()
        ret = g.replay()
        self.assertIsNone(ret)
        torch.accelerator.synchronize()
        # The captured add_ did not execute at capture time; one replay adds
        # exactly once on top of the initialization write.
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

    def test_replay_repeats_deterministically(self):
        """Each replay re-executes the captured op exactly once, deterministically."""
        self._require_accelerator()
        buf = torch.full((8,), 0.0, device=self.device)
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
            g.capture_end()
        torch.accelerator.synchronize()
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 1.0))
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 3.0))

    def test_keep_graph_true_lazy_instantiate_on_first_replay(self):
        """keep_graph=True without explicit instantiate(): first replay instantiates."""
        self._require_accelerator()
        buf = torch.full((4,), 1.0, device=self.device)
        g = torch.accelerator.Graph(keep_graph=True)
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
        # No explicit instantiate(): replay instantiates on demand
        # (torch/accelerator/graphs.py L20-L22).
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf, torch.full_like(buf, 2.0))

    def test_replay_without_capture_raises(self):
        """replay() without a preceding successful capture raises RuntimeError."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        # Backend check "Called CUDAGraph::replay without a preceding
        # successful capture" (aten/src/ATen/cuda/CUDAGraph.cpp:322). Assert
        # the error type only; the message wording is backend-specific.
        with self.assertRaises(RuntimeError):
            g.replay()


if __name__ == "__main__":
    run_tests()
