# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.ExternalStream.wait_event 接口功能正确性
API 名称：torch.cuda.streams.ExternalStream.wait_event
API 签名：wait_event(self, event) -> None

覆盖维度表：
| 覆盖维度     | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | 入口可调用并返回预期类型/数值 | 已覆盖（正向用例） |
| 异常传参         | 非法入参被文档规定的异常拒绝 | 已覆盖（正向用例） |
| 混合设备类型     | 单流单设备语义，不涉及多设备输入 | 不适用 |

调用路径（2026-12-26 修订）：
- 本文件按清单 API 名的子模块路径 torch.cuda.streams.ExternalStream 取被测类，不经由
  顶层入口 torch.cuda.ExternalStream，不做设备分支选类。
- torch_npu 2.15.0（v2.15.0-26.3.0）的 transfer_to_npu 已把 torch.cuda.streams 子模块中与
  torch_npu.npu.streams.__all__ 同名的类（Stream / Event / ExternalStream 等）逐个替换为
  NPU 实现（torch_npu/contrib/transfer_to_npu.py 的 _patch_cuda，经
  torch_npu/_init/patches/monkey_patches.py 的 _apply_patches 生效），该子模块路径在 NPU 上
  执行的是 NPU 实现。
- 用例中配套使用的 torch.cuda.streams.Stream / Event（用于提供原始句柄或作为入参，不是
  被测类）同样按子模块路径创建。
- A5 实测（torch 2.15.0+cpu / torch_npu 2.15.0）：本文件用例在 NPU 上全部通过。

版本差异（2026-12-15 修订的依据与现状）：
- 2026-12-15 修订时的 A5 实测基于当时的 torch_npu 源码构建（2026-12-22 才换成官方 2.15.0
  安装包）：当时 torch.cuda.streams 子模块未映射，外部流上的 wait_event() 被实现拒绝
  （RuntimeError），该修订据此把这条路径登记为缺口。
- torch_npu 2.15.0（v2.15.0-26.3.0）中子模块已映射；torch_npu/npu/streams.py 中 ExternalStream
  的说明写明，流的同步与查询、普通事件的记录与等待均支持外部流。
- 正向用例按 CUDA 契约断言，不做设备分支，也不回退到顶层入口。在 torch_npu 2.15.0 上这条
  子模块路径可直接执行；在子模块未映射的旧版本上，用例会在 torch.cuda.streams.Stream 的
  构造处报错（2026-12-15 的 A5 实测为 RuntimeError: torch.cuda.Stream requires CUDA support）。

未覆盖项及原因：
- 外部流按 device 参数指向非当前设备的场景未覆盖：单卡环境无法构造。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen at that point.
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
    # TestCase.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds the top-level names on the torch.cuda module
# (ExternalStream, current_stream, synchronize, ...) and, in torch_npu
# 2.15.0, every name that torch_npu.npu.streams.__all__ shares with the
# torch.cuda.streams submodule (Stream, Event, ExternalStream) to the NPU
# implementations. The device entries of this file and the class under test
# (deliberately taken from the torch.cuda.streams submodule path, see the
# header) therefore follow the selected backend on NPU and CUDA. Keep AFTER
# the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaStreamsExternalStreamWaitEvent(TestCase):
    """Test cases for torch.cuda.streams.ExternalStream.wait_event."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: external streams need a real accelerator stream timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "ExternalStream requires an accelerator stream")

    def _external_stream(self, stream):
        """Wrap the raw handle of the given stream."""
        handle = getattr(stream, 'cuda_stream', None)
        if handle is None:
            handle = stream.npu_stream
        return torch.cuda.streams.ExternalStream(handle)

    def test_entry_is_stream_subclass(self):
        """torch.cuda.streams.ExternalStream must stay a Stream subclass."""
        self.assertTrue(issubclass(torch.cuda.streams.ExternalStream, torch.cuda.streams.Stream))

    def test_wait_event_contract(self):
        """The external stream consumes producer data after wait_event on CUDA."""
        self._require_accelerator()
        consumer = torch.cuda.streams.Stream()
        ext = self._external_stream(consumer)
        default_stream = torch.cuda.current_stream()
        buf = torch.zeros(8, device=self.device_name)
        producer = torch.cuda.streams.Stream()
        ev = torch.cuda.streams.Event()
        with producer:
            producer.wait_stream(default_stream)
            buf.fill_(6.0)
        ev.record(stream=producer)
        ret = ext.wait_event(ev)
        with consumer:
            copied = buf.clone()
        torch.cuda.synchronize()
        self.assertIsNone(ret)
        self.assertEqual(copied.sum().item(), 48.0)

    def test_missing_argument_raises(self):
        """Calling without the required event argument raises TypeError."""
        self._require_accelerator()
        ext = self._external_stream(torch.cuda.streams.Stream())
        with self.assertRaises(TypeError):
            ext.wait_event()

    def test_non_event_argument_rejected(self):
        """A non-Event argument is refused by the Python attribute lookup.

        The implementation calls ``event.wait(self)``, so any object without
        ``wait`` raises AttributeError before any backend binding runs. This
        contract holds on every backend.
        """
        self._require_accelerator()
        ext = self._external_stream(torch.cuda.streams.Stream())
        with self.assertRaisesRegex(AttributeError, "wait"):
            ext.wait_event("not_an_event")


if __name__ == "__main__":
    run_tests()
