# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.Event.from_ipc_handle 接口功能正确性
API 名称：torch.cuda.streams.Event.from_ipc_handle
API 签名：from_ipc_handle(device, handle) -> Event（classmethod）

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | handle 为必填字节串；device 必填         | 已覆盖（两用例均传非空实参）       |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | handle 须为指定长度的字节串              | 已覆盖（wrong_size_rejected）      |
| 传参与不传参 | 双位置参数形态                           | 已覆盖（两用例）                   |
| 等价类/边界  | 长度错误 / 设备类型错误两种非法形态      | 已覆盖（wrong_size、wrong_device） |
| 正常传参     | 真实跨进程句柄导入                       | 未覆盖及原因（见下）               |
| 异常传参 | 非法输入触发 RuntimeError；空句柄/超长句柄/None 均被拒绝 | 已覆盖 |
| 混合设备类型 | device 指定为 CPU 触发设备类型校验       | 已覆盖（wrong_device_rejected）    |

未覆盖项及原因：
- 未覆盖：真实跨进程句柄导入。该场景依赖 multiprocessing 共享内存、
  子进程时序与 HDK IPC 支持，稳定性差，不在本文件构造。
- 异常文案差异说明：CUDA 侧对长度/设备类型有明确文案；NPU 侧
  from_ipc_handle 依赖 HDK 支持并可能直接报 "The from_ipc_handle method
  is not supported..."，两侧文案不可公共化，故只断言 RuntimeError 类型
  （双端均成立）。

注意：断言落在「非法输入必须被拒绝」这一可证伪的原生契约上；若某后端
     对非法输入静默返回对象，用例即失败并暴露缺陷。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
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

# transfer_to_npu rebinds the torch.cuda.* top-level entry points (Stream,
# Event, current_stream, synchronize, ...) to the NPU implementations, so
# the torch.cuda.* call sites resolve to the active backend on both NPU and
# CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaStreamsEventFromIpcHandle(TestCase):
    """Test cases for torch.cuda.streams.Event.from_ipc_handle (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: IPC import contracts need a real accelerator timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.Event.from_ipc_handle requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_wrong_size_rejected(self):
        """A handle with the wrong byte length must be rejected."""
        self._require_accelerator()
        bad_handle = b"\x00" * 8
        # CUDA validates the size (sizeof(cudaIpcEventHandle_t)); NPU may
        # reject earlier when the HDK lacks IPC support. Either way the
        # stable contract is RuntimeError instead of a bogus event.
        with self.assertRaises(RuntimeError):
            torch.cuda.Event.from_ipc_handle(self.device, bad_handle)

    def test_wrong_device_rejected(self):
        """Importing on a non-accelerator device must be rejected."""
        self._require_accelerator()
        dummy_handle = b"\x00" * 64
        # CUDA checks device.type() == kCUDA; NPU checks its device type (or
        # rejects earlier on HDK limitation). Both raise RuntimeError.
        with self.assertRaises(RuntimeError):
            torch.cuda.Event.from_ipc_handle(torch.device('cpu'), dummy_handle)

    def test_empty_handle_rejected(self):
        """An empty byte handle must be rejected with RuntimeError."""
        self._require_accelerator()
        with self.assertRaises(RuntimeError):
            torch.cuda.Event.from_ipc_handle(self.device, b"")

    def test_oversized_handle_rejected(self):
        """A handle longer than the native struct must be rejected."""
        self._require_accelerator()
        with self.assertRaises(RuntimeError):
            torch.cuda.Event.from_ipc_handle(self.device, b"\x00" * 4096)

    def test_none_handle_rejected(self):
        """A None handle must be rejected with TypeError or RuntimeError."""
        self._require_accelerator()
        with self.assertRaises((TypeError, RuntimeError)):
            torch.cuda.Event.from_ipc_handle(self.device, None)


if __name__ == "__main__":
    run_tests()
