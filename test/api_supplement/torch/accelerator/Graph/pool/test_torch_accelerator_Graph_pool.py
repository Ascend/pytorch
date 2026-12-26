# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.pool 接口功能正确性
API 名称：torch.accelerator.Graph.pool
API 签名：pool(self) -> tuple[int, int]
        （torch/accelerator/graphs.py L116-L134；返回图内存池的不透明
        标识，可传给另一个 Graph 的 pool= 以共享内存池）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 返回的池标识为非空二元组               | 已覆盖（pool_returns_two_int_tuple）|
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 返回类型 tuple[int, int]               | 已覆盖（pool_returns_two_int_tuple）|
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类/边界  | 未完成捕获即调用 pool 的非法态         | 已覆盖（pool_before_capture_end_raises）|
| 正常传参     | 捕获完成后返回可复用的池标识           | 已覆盖（shared_pool_second_graph_replays）|
| 异常传参     | 未捕获即 pool → RuntimeError           | 已覆盖（pool_before_capture_end_raises）|
| 混合设备类型 | 池标识由当前加速器设备分配             | 不适用                             |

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
- 池标识数值本身为不透明值（docstring 明确 opaque token），不对其
  具体数值断言，仅断言类型与可复用性。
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
class TestGraphPool(TestCase):
    """Test cases for torch.accelerator.Graph.pool."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.pool requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_pool_returns_two_int_tuple(self):
        """pool() returns a tuple[int, int] after a completed capture."""
        self._require_accelerator()
        buf = torch.full((4,), 1.0, device=self.device)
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
        with stream, g:
            buf.add_(1.0)
        torch.accelerator.synchronize()
        p = g.pool()
        self.assertIsInstance(p, tuple)
        self.assertEqual(len(p), 2)
        for part in p:
            self.assertIsInstance(part, int)
            self.assertNotIsInstance(part, bool)

    def test_pool_before_capture_end_raises(self):
        """pool() without a preceding successful capture raises RuntimeError."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        torch.accelerator.synchronize()
        # Backend check "Called CUDAGraph::pool() without a preceding
        # successful capture" (aten/src/ATen/cuda/CUDAGraph.cpp:437). Assert
        # the error type only; the message wording is backend-specific.
        with self.assertRaises(RuntimeError):
            g.pool()

    def test_shared_pool_second_graph_replays(self):
        """g1.pool() is accepted as g2's pool= and g2 captures/replays correctly."""
        self._require_accelerator()
        buf1 = torch.full((4,), 1.0, device=self.device)
        g1 = torch.accelerator.Graph()
        stream1 = torch.Stream()
        # Warm up the captured op on the capture stream outside the capture
        # window: stream capture forbids lazy init (module/handle loads).
        # A scratch tensor keeps buf1 at its initialized value.
        warm = torch.zeros(1, device=self.device)
        torch.accelerator.synchronize()
        with stream1:
            warm.add_(1.0)
        torch.accelerator.synchronize()
        with stream1, g1:
            buf1.add_(1.0)
        torch.accelerator.synchronize()
        g1.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf1, torch.full_like(buf1, 2.0))

        # Share g1's memory pool with a new graph (docstring example,
        # torch/accelerator/graphs.py L123-L132).
        pool_id = g1.pool()
        buf2 = torch.full((4,), 3.0, device=self.device)
        g2 = torch.accelerator.Graph(pool=pool_id)
        self.assertEqual(g2.graph_pool, pool_id)
        stream2 = torch.Stream()
        with stream2, g2:
            buf2.add_(1.0)
        torch.accelerator.synchronize()
        g2.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(buf2, torch.full_like(buf2, 4.0))


if __name__ == "__main__":
    run_tests()
