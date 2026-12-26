# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.caching_allocator_delete 接口功能正确性
API 名称：torch.cuda.memory.caching_allocator_delete
API 签名：caching_allocator_delete(mem_ptr)

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 释放前指针必须非 0（先分配非空再释放）      | 已覆盖（delete_frees_raw_allocation） |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | mem_ptr 为 raw_alloc 返回的 int 地址        | 已覆盖（delete_frees_raw_allocation） |
| 传参与不传参 | mem_ptr 必填；无缺省形态                    | 已覆盖（各用例）                      |
| 等价类/边界  | 释放后 allocated_bytes.all.freed 增量下界   | 已覆盖（delete_frees_raw_allocation） |
| 正常传参     | 分配-释放往返不报错且统计自洽               | 已覆盖（delete_frees_raw_allocation、 |
|              |                                             | delete_after_stream_alloc）           |
| 异常传参     | 非 raw_alloc 产生的指针属未定义输入         | 不适用（禁止构造未定义行为用例）      |
| 混合设备类型 | 释放按指针内部记录的设备/流执行             | 已覆盖（delete_after_stream_alloc     |
|              |                                             | 显式传 torch.cuda.current_device()）  |

调用路径（2026-12-26 修订）：
- 被测接口按清单 API 名指定的子模块路径调用，即 torch.cuda.memory.caching_allocator_delete(...)，
  不经由顶层入口 torch.cuda.caching_allocator_delete(...)。
- torch_npu 2.15.0（v2.15.0-26.3.0）的 transfer_to_npu 已把 torch.cuda.memory 子模块中与
  torch_npu.npu.memory.__all__ 同名的接口逐个替换为 NPU 实现
  （torch_npu/contrib/transfer_to_npu.py 的 _patch_cuda，经
  torch_npu/_init/patches/monkey_patches.py 的 _apply_patches 生效），该子模块路径在 NPU 上
  执行的是 NPU 实现。
- A5 实测（torch 2.15.0+cpu / torch_npu 2.15.0）：本文件用例在 NPU 上全部通过。
  2026-12-14 的修订曾按当时的 torch_npu 源码（子模块未映射）把该路径登记为缺口。
- 设备入口（torch.cuda.init / is_initialized / is_available / current_device / Stream）与统计观测
  torch.cuda.memory_stats 不是被测接口，仍走已换绑的设备入口，避免观测先于被测调用失败。

未覆盖项及原因：
- 未覆盖：重复释放同一指针、释放非法地址（底层 free 语义下属未定义行为，
  按规则不构造）。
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

# transfer_to_npu rebinds the top-level torch.cuda.* entries and torch.Event to
# the NPU implementations and, in torch_npu 2.15.0, every name that
# torch_npu.npu.memory.__all__ shares with the torch.cuda.memory submodule, so
# the device entries used by this file and the API under test (deliberately
# called through the torch.cuda.memory submodule path, see the header) follow
# the selected backend on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaMemoryCachingAllocatorDelete(TestCase):
    """Test cases for torch.cuda.memory.caching_allocator_delete."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_raw_delete(self):
        self.assertTrue(
            hasattr(torch.cuda.memory, 'caching_allocator_delete')
            and hasattr(torch.cuda.memory, 'caching_allocator_alloc'),
            "The selected backend must provide caching allocator alloc/delete",
        )
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; raw deletion needs a live device")

    def test_delete_frees_raw_allocation(self):
        """Deleting a raw allocation increases allocated_bytes.all.freed by >= size."""
        self._require_raw_delete()
        # device omitted on purpose: the raw alloc defaults to the current device.
        ptr = torch.cuda.memory.caching_allocator_alloc(4096)
        self.assertIsInstance(ptr, int)
        self.assertNotEqual(ptr, 0)
        before = torch.cuda.memory_stats(device=self.device_name)
        torch.cuda.memory.caching_allocator_delete(ptr)
        after = torch.cuda.memory_stats(device=self.device_name)
        before_freed = before['allocated_bytes.all.freed']
        after_freed = after['allocated_bytes.all.freed']
        self.assertGreaterEqual(after_freed - before_freed, 4096)

    def test_delete_after_stream_alloc(self):
        """A raw allocation made on an explicit stream and device is deletable."""
        self._require_raw_delete()
        stream = torch.cuda.Stream()
        ptr = torch.cuda.memory.caching_allocator_alloc(
            2048, device=torch.cuda.current_device(), stream=stream)
        torch.cuda.memory.caching_allocator_delete(ptr)
        # The pointer must have been a genuine allocation address.
        self.assertIsInstance(ptr, int)
        self.assertNotEqual(ptr, 0)


if __name__ == "__main__":
    run_tests()
