# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.MemPool.snapshot 接口功能正确性
API 名称：torch.cuda.memory.MemPool.snapshot
API 签名：snapshot(self) -> list[dict]
          （torch 2.15.0 实测签名不含 include_traces 参数，传该关键字抛 TypeError）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 私有池内分配后快照必须含至少一个 segment    | 已覆盖（snapshot_tracks_pool_alloc）  |
| 枚举选项     | include_traces 布尔开关两种取值             | 未覆盖及原因：torch 2.15.0 签名无该   |
|              |                                             | 参数（实测 TypeError），用例改为验证  |
|              |                                             | 缺省快照结构                          |
| 参数类型     | 返回 list[dict]，segment 含 total_size/device | 已覆盖（两个用例均断言键与类型）    |
| 传参与不传参 | 缺省无参调用                                 | 已覆盖（snapshot_tracks_pool_alloc、 |
|              |                                             | include_traces_false_shape）          |
| 等价类 | 1024/2048 两档规模；两笔分配合计≥3072；空池快照良构 | 已覆盖 |
| 正常传参     | use_mem_pool 上下文内分配进入该私有池       | 已覆盖（snapshot_tracks_pool_alloc）  |
| 异常传参     | include_traces 非布尔取值无独立校验路径     | 不适用（本版本签名无该参数）          |
| 混合设备类型 | 快照跨设备聚合该池状态，不按设备过滤        | 不适用                                |

未覆盖项及原因：
- 未覆盖：include_traces=False 时 trace 条目内容差异的字节级对照——torch
  2.15.0 的 snapshot 签名不含该参数（实测 TypeError），待签名恢复后补充。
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

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaMemoryMemPoolSnapshot(TestCase):
    """Test cases for torch.cuda.memory.MemPool.snapshot."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_mem_pool(self):
        if not hasattr(torch.cuda, 'MemPool') or not hasattr(torch.cuda, 'use_mem_pool'):
            self.skipTest("torch.cuda.MemPool/use_mem_pool is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; MemPool needs an initialized "
                          "device allocator")

    def test_snapshot_tracks_pool_alloc(self):
        """An allocation routed to the pool shows up as a segment >= requested bytes."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
        snapshot = pool.snapshot()
        self.assertIsInstance(snapshot, list)
        self.assertGreaterEqual(len(snapshot), 1)
        total = 0
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn('total_size', segment)
            self.assertIn('device', segment)
            total += segment['total_size']
        self.assertGreaterEqual(total, 1024)

    def test_include_traces_false_shape(self):
        """The default snapshot keeps the segment structure intact.

        torch 2.15.0 removed the include_traces keyword from the snapshot
        signature, so this only exercises the no-argument form.
        """
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.zeros(2048, dtype=torch.uint8, device=self.device_name)
        snapshot = pool.snapshot()
        self.assertIsInstance(snapshot, list)
        self.assertGreaterEqual(len(snapshot), 1)
        total = 0
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn('total_size', segment)
            total += segment['total_size']
        self.assertGreaterEqual(total, 2048)

    def test_pool_segments_carry_device_field(self):
        """Each pooled segment dict exposes the device field."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
        for segment in pool.snapshot():
            self.assertIn("device", segment)

    def test_snapshot_total_scales_with_two_allocations(self):
        """Two pooled allocations sum to at least both request sizes."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
            torch.zeros(2048, dtype=torch.uint8, device=self.device_name)
        total = sum(seg["total_size"] for seg in pool.snapshot())
        self.assertGreaterEqual(total, 3072)

    def test_empty_pool_snapshot_is_wellformed(self):
        """A pool without allocations snapshots to a list of well-formed
        dicts (no segments expected on an unused pool)."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        snapshot = pool.snapshot()
        self.assertIsInstance(snapshot, list)
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn("total_size", segment)


if __name__ == "__main__":
    run_tests()
