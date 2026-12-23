# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.MemPool.id 属性功能正确性
API 名称：torch.cuda.memory.MemPool.id
API 签名：id(self) -> tuple[int, int]（property）

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | id 恒为二元组，非空且元素齐全               | 已覆盖（id_is_two_int_tuple）         |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 属性读取；元素必须是 int（非 bool）         | 已覆盖（id_is_two_int_tuple）         |
| 传参与不传参 | property 形态，仅实例属性访问               | 已覆盖（各用例）                      |
| 等价类/边界  | 不同 pool 实例 id 必须互异（唯一性边界）    | 已覆盖（distinct_pools_distinct_ids） |
| 正常传参     | 同一 pool 多次读取 id 稳定一致              | 已覆盖（id_stable_across_reads）      |
| 异常传参 | 无参数校验；id 为只读属性（赋值抛 AttributeError） | 已覆盖 |
| 混合设备类型 | pool id 为分配器级标识，与设备类型无关      | 不适用                                |

未覆盖项及原因：
- 未覆盖：id 元素与分配器内部 pool 编号的具体取值映射（内部实现细节，源码
  仅承诺「二元组两个 int」契约，不承诺具体数值）。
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
class TestCudaMemoryMemPoolId(TestCase):
    """Test cases for torch.cuda.memory.MemPool.id."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_mem_pool(self):
        if not hasattr(torch.cuda, 'MemPool'):
            self.skipTest("torch.cuda.MemPool is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; MemPool needs an initialized "
                          "device allocator")

    def test_id_is_two_int_tuple(self):
        """MemPool.id is a tuple of exactly two non-bool ints."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        pool_id = pool.id
        self.assertIsInstance(pool_id, tuple)
        self.assertEqual(len(pool_id), 2)
        for part in pool_id:
            self.assertIsInstance(part, int)
        # bool is a subclass of int; the id parts must be genuine ints.
        for part in pool_id:
            self.assertNotIsInstance(part, bool)

    def test_id_stable_across_reads(self):
        """Repeated reads of pool.id yield the identical tuple."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        self.assertEqual(pool.id, pool.id)

    def test_distinct_pools_distinct_ids(self):
        """Two freshly created pools must not share the same id."""
        self._require_mem_pool()
        pool_a = torch.cuda.MemPool()
        pool_b = torch.cuda.MemPool()
        self.assertNotEqual(pool_a.id, pool_b.id)

    def test_id_accepted_by_memory_snapshot(self):
        """pool.id is accepted as the pool argument of memory_snapshot."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        snapshot = torch.cuda.memory_snapshot(pool.id)
        self.assertIsInstance(snapshot, list)

    def test_id_is_read_only(self):
        """pool.id is a read-only property; assignment raises AttributeError."""
        self._require_mem_pool()
        pool = torch.cuda.MemPool()
        with self.assertRaises(AttributeError):
            pool.id = (0, 0)


if __name__ == "__main__":
    run_tests()
