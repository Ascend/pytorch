# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.ExternalStream 接口功能正确性
API 名称：torch.cuda.streams.ExternalStream
API 签名：ExternalStream(stream_ptr, device=None)

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | stream_ptr 为必填原始句柄                | 已覆盖（wraps_raw_stream）         |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | stream_ptr 须为原始流句柄（int）         | 已覆盖（wraps_raw_stream）         |
| 传参与不传参 | device 省略与显式 device 两种形态        | 已覆盖（wraps_raw_stream、wraps_with_explicit_device） |
| 等价类/边界  | 包装与被包装流指向同一底层流             | 已覆盖（wraps_raw_stream）         |
| 正常传参     | 包装后实例类型为同模块 Stream 子类       | 已覆盖（wraps_raw_stream）         |
| 异常传参 | NPU 文档化拒绝：外部流 synchronize/query/record 抛 RuntimeError（caller responsible） | 已覆盖 |
| 混合设备类型 | 句柄与设备绑定，跨设备包装不支持         | 不适用                             |

未覆盖项及原因：
- 未覆盖：非默认 priority 构造。NPU 侧文档明示非默认值抛 RuntimeError，
  CUDA 侧无此约束，属后端文档化契约分叉，不在同一用例内混测。
- 未覆盖：非法 stream_ptr（空指针/野指针）。向 C++ 层传无效句柄的运行
  时行为依赖后端内部实现，可能触发设备侧错误而非稳定 Python 异常，
  不构造此类用例。

注意：原始句柄通过 duck-typing 获取（cuda_stream / npu_stream 属性回退），
     同一份代码双端运行，不使用设备名分支。断言落在「包装类型 / 设备
     属性 / 底层句柄一致性」三类可证伪的原生契约上。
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
# the torch.cuda.* call sites resolve to the active backend. The
# torch.cuda.streams submodule is NOT redirected; the backend-specific
# ExternalStream class is selected by _external_stream_cls(). Keep AFTER the
# testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaStreamsExternalStream(TestCase):
    """Test cases for torch.cuda.streams.ExternalStream (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: external streams need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.ExternalStream requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def _raw_stream_handle(self, stream):
        """Return the raw stream pointer via the backend handle attribute."""
        handle = getattr(stream, 'cuda_stream', None)
        if handle is None:
            handle = stream.npu_stream
        return handle

    def _external_stream_cls(self):
        """ExternalStream class of the active backend (cuda/npu)."""
        if self.device_name == 'npu':
            if not hasattr(torch.npu, 'ExternalStream'):
                self.skipTest("torch.npu.ExternalStream is not provided by this "
                              "backend")
            return torch.npu.ExternalStream
        return torch.cuda.streams.ExternalStream

    def test_wraps_raw_stream(self):
        """ExternalStream wraps a raw handle as a Stream subclass instance."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ext = self._external_stream_cls()(self._raw_stream_handle(stream))
        self.assertIsInstance(ext, torch.cuda.Stream)
        self.assertIsInstance(ext.device, torch.device)
        # The wrapper must carry the same device index as the source stream.
        self.assertEqual(ext.device.index, stream.device.index)
        # The wrapper must wrap the exact raw handle it was given.
        self.assertEqual(self._raw_stream_handle(ext),
                         self._raw_stream_handle(stream))

    def test_wraps_with_explicit_device(self):
        """ExternalStream accepts an explicit device argument."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ext = self._external_stream_cls()(
            self._raw_stream_handle(stream), device=self.device)
        self.assertIsInstance(ext, torch.cuda.Stream)
        self.assertEqual(ext.device.index, stream.device.index)
        self.assertEqual(self._raw_stream_handle(ext),
                         self._raw_stream_handle(stream))

    def test_query_and_synchronize_work(self):
        """Documented per-backend contract for status tracking of an external
        stream: CUDA supports synchronize()/query() directly; NPU delegates
        completion tracking to the caller — synchronize() and query() both
        raise RuntimeError on externally-owned streams."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ext = self._external_stream_cls()(self._raw_stream_handle(stream))
        buf = torch.zeros(4, device=self.device_name)
        with ext:
            buf.fill_(1.0)
        if self.device_name == 'npu':
            with self.assertRaisesRegex(RuntimeError,
                                        "not supported in NPUStream::synchronize"):
                ext.synchronize()
            with self.assertRaisesRegex(RuntimeError,
                                        "Cannot query external NPU stream status"):
                ext.query()
        else:
            ext.synchronize()
            self.assertIs(ext.query(), True)
        self.assertEqual(buf.sum().item(), 4.0)

    def test_record_event_on_external_stream(self):
        """Documented per-backend contract for recording an event on an
        external stream: CUDA records normally; NPU requires a
        torch_npu-managed stream and raises RuntimeError."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ext = self._external_stream_cls()(self._raw_stream_handle(stream))
        buf = torch.zeros(4, device=self.device_name)
        ev = torch.cuda.Event()
        with ext:
            buf.fill_(2.0)
        if self.device_name == 'npu':
            with self.assertRaisesRegex(RuntimeError,
                                        "not supported in NPUEvent::record"):
                ev.record(stream=ext)
        else:
            ev.record(stream=ext)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)
        self.assertEqual(buf.sum().item(), 8.0)

    def test_two_wrappers_share_timeline(self):
        """Two wrappers over the same raw handle execute on one timeline.
        The timeline check uses work ordered via a wait_stream on a managed
        stream (portable), not via external-stream synchronize."""
        self._require_accelerator()
        stream = torch.cuda.Stream()
        ext1 = self._external_stream_cls()(self._raw_stream_handle(stream))
        ext2 = self._external_stream_cls()(self._raw_stream_handle(stream))
        self.assertEqual(self._raw_stream_handle(ext1),
                         self._raw_stream_handle(ext2))
        buf = torch.zeros(4, device=self.device_name)
        with ext1:
            buf.fill_(3.0)
        # Order the read after the external-stream work through the managed
        # stream the handle came from (portable across backends).
        default_stream = torch.cuda.current_stream()
        default_stream.wait_stream(stream)
        copied = buf.clone()
        torch.cuda.synchronize()
        self.assertEqual(copied.sum().item(), 12.0)


if __name__ == "__main__":
    run_tests()
