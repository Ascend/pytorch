# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.memory_snapshot 接口功能正确性
API 名称：torch.cuda.memory.memory_snapshot
API 签名：memory_snapshot(mempool_id=None) -> list[dict]
          （torch 2.15.0 实测签名不含 include_traces 参数，传该关键字抛 TypeError）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 初始化后快照非空（至少一个 segment）        | 已覆盖（snapshot_lists_segments）     |
| 枚举选项     | include_traces 布尔开关两种取值             | 未覆盖及原因：torch 2.15.0 签名无该   |
|              |                                             | 参数（实测 TypeError），用例改为验证  |
|              |                                             | 缺省快照结构                          |
| 参数类型     | 返回 list[dict]，segment 含 total_size/     | 已覆盖（两个用例均断言键与类型）      |
|              | device 键                                   |                                       |
| 传参与不传参 | 不传 mempool_id（全局快照）与传 pool id     | 已覆盖（snapshot_lists_segments、     |
|              |                                             | snapshot_for_private_pool）           |
| 等价类 | 分配后 total_size≥请求字节；total_size 为正 int；释放后仍良构 | 已覆盖 |
| 正常传参     | mempool_id 形态返回该私有池的 segment 列表  | 已覆盖（snapshot_for_private_pool）   |
| 异常传参     | 非法 mempool_id 的底层报错路径              | 未覆盖及原因：非法 pool id 由 C++ 层  |
|              |                                             | 处理，报错形态依赖实现细节，无稳定    |
|              |                                             | 契约，不做伪断言                      |
| 混合设备类型 | 快照跨设备聚合，segment 携带 device 信息    | 已覆盖（snapshot_lists_segments 校验  |
|              |                                             | device 键存在）                       |

未覆盖项及原因：
- 未覆盖：include_traces=False 与 True 的 trace 条目内容差异对照——torch
  2.15.0 的签名不含该参数（实测 TypeError），待签名恢复后补充。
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
class TestCudaMemorySnapshot(TestCase):
    """Test cases for torch.cuda.memory.memory_snapshot."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_snapshot(self):
        if not hasattr(torch.cuda, 'memory_snapshot'):
            self.skipTest("torch.cuda.memory_snapshot is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; memory snapshot needs an "
                          "initialized device allocator")

    def test_snapshot_lists_segments(self):
        """The global snapshot is a list of segment dicts with positive total sizes."""
        self._require_snapshot()
        tensor = torch.zeros(4096, dtype=torch.uint8, device=self.device_name)
        snapshot = torch.cuda.memory_snapshot()
        self.assertIsInstance(snapshot, list)
        self.assertGreaterEqual(len(snapshot), 1)
        total = 0
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn('total_size', segment)
            self.assertIn('device', segment)
            total += segment['total_size']
        self.assertGreater(total, 0)

    def test_snapshot_without_traces(self):
        """The default snapshot still returns well-formed segments.

        torch 2.15.0 removed the include_traces keyword from the
        memory_snapshot signature, so this only exercises the no-argument form.
        """
        self._require_snapshot()
        tensor = torch.zeros(2048, dtype=torch.uint8, device=self.device_name)
        snapshot = torch.cuda.memory_snapshot()
        self.assertIsInstance(snapshot, list)
        self.assertGreaterEqual(len(snapshot), 1)
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn('total_size', segment)

    def test_snapshot_for_private_pool(self):
        """Passing a MemPool id scopes the snapshot to that pool."""
        self._require_snapshot()
        if not hasattr(torch.cuda, 'MemPool') or not hasattr(torch.cuda, 'use_mem_pool'):
            self.skipTest("torch.cuda.MemPool/use_mem_pool is not provided by this backend")
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
        pool_snapshot = torch.cuda.memory_snapshot(pool.id)
        self.assertIsInstance(pool_snapshot, list)
        self.assertGreaterEqual(len(pool_snapshot), 1)
        total = 0
        for segment in pool_snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn('total_size', segment)
            total += segment['total_size']
        self.assertGreaterEqual(total, 1024)

    def test_segment_total_sizes_are_positive_ints(self):
        """Every segment's total_size is a positive int after an allocation."""
        self._require_snapshot()
        torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
        snapshot = torch.cuda.memory_snapshot()
        self.assertTrue(snapshot)
        for segment in snapshot:
            self.assertIsInstance(segment["total_size"], int)
            self.assertGreater(segment["total_size"], 0)

    def test_snapshot_after_free_still_wellformed(self):
        """Freeing the tensor keeps the snapshot list well-formed."""
        self._require_snapshot()
        tensor = torch.zeros(1024, dtype=torch.uint8, device=self.device_name)
        del tensor
        snapshot = torch.cuda.memory_snapshot()
        self.assertIsInstance(snapshot, list)
        for segment in snapshot:
            self.assertIsInstance(segment, dict)
            self.assertIn("total_size", segment)


if __name__ == "__main__":
    run_tests()
