# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph.debug_dump 接口功能正确性
API 名称：torch.accelerator.Graph.debug_dump
API 签名：debug_dump(self, path: str) -> None
        （torch/accelerator/graphs.py L140-L160；在 enable_debug_mode
        开启后把捕获的图转储到 path 指定文件）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 转储文件存在且非空                     | 已覆盖（debug_dump_writes_dot_file）|
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | path 接受字符串路径                    | 已覆盖（debug_dump_writes_dot_file）|
| 传参与不传参 | path 为必填参数，无缺省形态            | 不适用                             |
| 等价类/边界  | 开启调试后完整捕获→转储的正常链路      | 已覆盖（debug_dump_writes_dot_file）|
| 正常传参     | 临时目录下 .dot 路径转储成功返回 None  | 已覆盖（debug_dump_writes_dot_file）|
| 异常传参     | path 传非法类型 → pybind TypeError     | 已覆盖（debug_dump_wrong_path_type_raises）|
| 混合设备类型 | 转储内容来自当前设备捕获的图           | 不适用                             |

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
- path 非 .dot 扩展名的校验：仅 XPU 后端在 C++ 侧强制（aten/src/ATen/
  xpu/XPUGraph.cpp:239-243），CUDA/NPU 侧无此校验证据，后端分叉、不做
  统一断言。
- 未 enable_debug_mode 时是否拒绝转储：XPU 仅告警不写文件（XPUGraph.cpp
  L255-L258），NPU 侧行为不在本仓库，无法两端统一断言，不做伪对照。
- 转储文件内容格式：接口契约明示后端自定义（GraphImplInterface.h
  L73-L75），仅断言文件存在且非空。
"""
import os
import tempfile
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
class TestGraphDebugDump(TestCase):
    """Test cases for torch.accelerator.Graph.debug_dump."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: graph capture needs a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph.debug_dump requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_debug_dump_writes_dot_file(self):
        """enable_debug_mode + capture + debug_dump writes a non-empty file."""
        self._require_accelerator()
        dump_dir = tempfile.mkdtemp(prefix="torch_accel_graph_ut_")
        dump_path = os.path.join(dump_dir, "graph_dump.dot")
        try:
            buf = torch.full((4,), 1.0, device=self.device)
            g = torch.accelerator.Graph()
            g.enable_debug_mode()
            stream = torch.Stream()
            # Warm up the captured op on the capture stream outside the
            # capture window: stream capture forbids lazy init (module/
            # handle loads). A scratch tensor keeps buf at its init value.
            warm = torch.zeros(1, device=self.device)
            torch.accelerator.synchronize()
            with stream:
                warm.add_(1.0)
            torch.accelerator.synchronize()
            with stream, g:
                buf.add_(1.0)
            torch.accelerator.synchronize()
            ret = g.debug_dump(dump_path)
            self.assertIsNone(ret)
            # Docstring contract (torch/accelerator/graphs.py L141-L143): the
            # captured graph is dumped to the file when debugging is enabled.
            self.assertTrue(os.path.isfile(dump_path),
                            "debug_dump must write the captured graph file to path")
            self.assertGreater(os.path.getsize(dump_path), 0)
        finally:
            if os.path.isfile(dump_path):
                os.remove(dump_path)
            os.rmdir(dump_dir)

    def test_debug_dump_wrong_path_type_raises(self):
        """A non-str path fails pybind conversion with TypeError."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        g.enable_debug_mode()
        # The path argument is bound as const std::string& via py::arg("path")
        # (torch/csrc/DeviceAccelerator.cpp:244-248); an int cannot convert.
        with self.assertRaises(TypeError):
            g.debug_dump(12345)


if __name__ == "__main__":
    run_tests()
