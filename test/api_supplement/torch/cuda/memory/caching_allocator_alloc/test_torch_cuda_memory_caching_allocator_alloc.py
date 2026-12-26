# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.caching_allocator_alloc 接口功能正确性
API 名称：torch.cuda.memory.caching_allocator_alloc
API 签名：caching_allocator_alloc(size, device=None, stream=None)

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 分配成功返回非 0 指针（非空地址）           | 已覆盖（alloc_returns_usable_ptr）    |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | stream 必须是 Stream 或 int，否则 TypeError | 已覆盖（invalid_stream_type_raises）  |
| 传参与不传参 | 仅 size 必填；device/stream 可缺省          | 已覆盖（alloc_returns_usable_ptr、    |
|              |                                             | alloc_with_stream_argument）          |
| 等价类/边界  | 分配 1024/2048 字节两档规模                 | 已覆盖（两个正常用例）                |
| 正常传参     | 分配计入 allocated_bytes.all.allocated      | 已覆盖（alloc_counts_in_stats）       |
| 异常传参     | stream 传字符串触发 TypeError               | 已覆盖（invalid_stream_type_raises）  |
| 混合设备类型 | device 缺省用当前设备，显式传当前设备 index | 已覆盖（alloc_with_stream_argument    |
|              | 等价                                        | 显式传 torch.cuda.current_device()）  |

调用路径（2026-12-26 修订）：
- 被测接口按清单 API 名指定的子模块路径调用，即 torch.cuda.memory.caching_allocator_alloc(...)，
  不经由顶层入口 torch.cuda.caching_allocator_alloc(...)。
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
- 未覆盖：负数/超大 size 的分配（负 size 属底层 raw_alloc 未定义输入，超大
  size 触发 OOM 依赖环境内存余量，均不做伪对照）。

本轮修订（CUDA 实测）：
- 原实现未初始化后端就查询统计：torch.cuda.memory_stats() 在
  torch.cuda.is_initialized() 为 False 时直接返回 {}，本文件的
  test_alloc_counts_in_stats 是进程内第一个用例，取 before 快照时 CUDA 尚未
  初始化，实测 KeyError: 'allocated_bytes.all.allocated'。同目录
  caching_allocator_delete 先分配再取快照，同一调用正常通过，可排除键名差异。
- 守卫已补显式初始化（torch.cuda.init()），断言未放宽。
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
class TestCudaMemoryCachingAllocatorAlloc(TestCase):
    """Test cases for torch.cuda.memory.caching_allocator_alloc."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_raw_alloc(self):
        self.assertTrue(
            hasattr(torch.cuda.memory, 'caching_allocator_alloc'),
            "torch.cuda.memory.caching_allocator_alloc must be available on the selected backend",
        )
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; raw allocation needs a live device")
        # torch.cuda.memory_stats() answers an empty dict while
        # torch.cuda.is_initialized() is False (torch/cuda/memory.py), so the
        # snapshot taken before the raw allocation must not be the first backend
        # call of the process. Initialize explicitly; the raw allocation and the
        # measured delta are unaffected.
        if not torch.cuda.is_initialized():
            torch.cuda.init()

    def test_alloc_returns_usable_ptr(self):
        """A raw allocation returns a non-zero int pointer."""
        self._require_raw_alloc()
        # device omitted on purpose: the API defaults to the current device.
        ptr = torch.cuda.memory.caching_allocator_alloc(1024)
        try:
            self.assertIsInstance(ptr, int)
            self.assertNotEqual(ptr, 0)
        finally:
            torch.cuda.memory.caching_allocator_delete(ptr)

    def test_alloc_with_stream_argument(self):
        """Allocating with an explicit stream object and device index is accepted."""
        self._require_raw_alloc()
        stream = torch.cuda.Stream()
        ptr = torch.cuda.memory.caching_allocator_alloc(
            2048, device=torch.cuda.current_device(), stream=stream)
        try:
            self.assertIsInstance(ptr, int)
            self.assertNotEqual(ptr, 0)
        finally:
            torch.cuda.memory.caching_allocator_delete(ptr)

    def test_invalid_stream_type_raises(self):
        """A stream argument that is neither Stream nor int raises TypeError."""
        self._require_raw_alloc()
        with self.assertRaises(TypeError):
            torch.cuda.memory.caching_allocator_alloc(1024, stream="not_a_stream")

    def test_alloc_counts_in_stats(self):
        """The raw allocation is counted in allocated_bytes.all.allocated."""
        self._require_raw_alloc()
        before = torch.cuda.memory_stats(device=self.device_name)
        ptr = torch.cuda.memory.caching_allocator_alloc(1024)
        try:
            after = torch.cuda.memory_stats(device=self.device_name)
            before_alloc = before['allocated_bytes.all.allocated']
            after_alloc = after['allocated_bytes.all.allocated']
            self.assertGreaterEqual(after_alloc - before_alloc, 1024)
        finally:
            torch.cuda.memory.caching_allocator_delete(ptr)


if __name__ == "__main__":
    run_tests()
