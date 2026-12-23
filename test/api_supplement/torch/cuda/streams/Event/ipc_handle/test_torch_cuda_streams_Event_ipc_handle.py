# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.streams.Event.ipc_handle 接口功能正确性
API 名称：torch.cuda.streams.Event.ipc_handle
API 签名：ipc_handle(self) -> bytes

覆盖维度表：
| 覆盖维度     | 说明                                     | 覆盖情况                           |
|--------------|------------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；无必填参数                   | 不适用                             |
| 枚举选项     | 本接口无枚举入参                         | 不适用                             |
| 参数类型     | 无入参                                   | 已覆盖（returns_handle_bytes）     |
| 传参与不传参 | 无参形态，仅默认调用                     | 已覆盖（returns_handle_bytes）     |
| 等价类 | 未记录事件可导出；句柄尺寸跨事件一致；未记录 query=True | 已覆盖 |
| 正常传参 | 导出字节句柄供跨进程共享；本地 record/query 回环可用 | 已覆盖 |
| 异常传参     | 无异常路径（无入参不触发参数校验）       | 不适用                             |
| 混合设备类型 | 句柄与设备绑定，跨设备导入属 from_* 职责 | 不适用                             |

未覆盖项及原因：
- 未覆盖：句柄跨进程导入的端到端共享。该场景依赖 multiprocessing 共享
  内存与子进程时序，稳定性差，不在本文件构造（from_ipc_handle 单独成文）。

注意：CUDA 侧 cudaIpcGetEventHandle 要求事件以 interprocess 标志创建，
     故用例使用 interprocess=True 构造。若某一后端在该形态下抛错，即为
     该后端契约缺陷，按失败暴露并登记。断言落在「返回类型（字节句柄）」
     这一可证伪的原生契约上。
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
class TestCudaStreamsEventIpcHandle(TestCase):
    """Test cases for torch.cuda.streams.Event.ipc_handle (NPU/CUDA)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: IPC handles need a real accelerator event timeline."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.cuda.streams.Event.ipc_handle requires an accelerator")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_returns_handle_bytes(self):
        """An interprocess event exports its IPC handle as bytes."""
        self._require_accelerator()
        ev = torch.cuda.Event(interprocess=True)
        handle = ev.ipc_handle()
        # Both backends document the return value as a byte-like IPC handle.
        self.assertIsInstance(handle, (bytes, bytearray))
        self.assertGreater(len(handle), 0)

    def test_handle_size_consistent_across_events(self):
        """Two freshly exported handles have the same byte length."""
        self._require_accelerator()
        h1 = torch.cuda.Event(interprocess=True).ipc_handle()
        h2 = torch.cuda.Event(interprocess=True).ipc_handle()
        self.assertEqual(len(h1), len(h2))
        self.assertIsInstance(h2, (bytes, bytearray))

    def test_interprocess_event_supports_record_query(self):
        """An interprocess-capable event still works as a local event."""
        self._require_accelerator()
        ev = torch.cuda.Event(interprocess=True)
        buf = torch.zeros(4, device=self.device_name)
        stream = torch.cuda.Stream()
        with stream:
            buf.fill_(1.0)
            ev.record(stream=stream)
        torch.cuda.synchronize()
        self.assertIs(ev.query(), True)

    def test_unrecorded_interprocess_events_query_true(self):
        """Unrecorded interprocess events report query() == True (upstream
        InlineEvent contract, same as plain events)."""
        self._require_accelerator()
        ev1 = torch.cuda.Event(interprocess=True)
        ev2 = torch.cuda.Event(interprocess=True)
        self.assertIs(ev1.query(), True)
        self.assertIs(ev2.query(), True)

    def test_interprocess_event_synchronize_noop_before_record(self):
        """Synchronizing a never-recorded interprocess event is a no-op."""
        self._require_accelerator()
        ev = torch.cuda.Event(interprocess=True)
        ret = ev.synchronize()
        self.assertIsNone(ret)
        self.assertIs(ev.query(), True)


if __name__ == "__main__":
    run_tests()
