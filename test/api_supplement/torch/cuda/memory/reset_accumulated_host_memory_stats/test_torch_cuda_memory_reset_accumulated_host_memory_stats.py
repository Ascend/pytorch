# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.reset_accumulated_host_memory_stats 接口功能正确性
API 名称：torch.cuda.memory.reset_accumulated_host_memory_stats
API 签名：reset_accumulated_host_memory_stats() -> None

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 无空值语义；重置后累计计数归零              | 已覆盖（reset_zeroes_accumulated）    |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 无参形态；返回 None                         | 已覆盖（reset_zeroes_accumulated）    |
| 传参与不传参 | 无参形态，仅默认调用                        | 已覆盖（各用例）                      |
| 等价类/边界  | 重置只清累计（allocated/freed），current    | 已覆盖（reset_keeps_current）         |
|              | 不变                                        |                                       |
| 正常传参     | 重置后再分配，累计计数重新增长              | 已覆盖（reset_then_alloc_regrows）    |
| 异常传参     | 无异常路径（无入参不触发参数校验）          | 不适用                                |
| 混合设备类型 | host pinned 分配器为进程级全局              | 不适用                                |

调用路径（2026-12-26 修订）：
- 被测接口按清单 API 名指定的子模块路径调用，即 torch.cuda.memory.reset_accumulated_host_memory_stats(...)，
  不经由顶层入口 torch.cuda.reset_accumulated_host_memory_stats(...)。
- torch_npu 2.15.0（v2.15.0-26.3.0）的 transfer_to_npu 已把 torch.cuda.memory 子模块中与
  torch_npu.npu.memory.__all__ 同名的接口逐个替换为 NPU 实现
  （torch_npu/contrib/transfer_to_npu.py 的 _patch_cuda，经
  torch_npu/_init/patches/monkey_patches.py 的 _apply_patches 生效），该子模块路径在 NPU 上
  执行的是 NPU 实现。
- A5 实测（torch 2.15.0+cpu / torch_npu 2.15.0）：本文件用例在 NPU 上全部通过。
  2026-12-14 的修订曾按当时的 torch_npu 源码（子模块未映射）把该路径登记为缺口。
- 设备入口（torch.cuda.init / is_initialized / is_available）不是被测接口，仍走已换绑的设备入口。

未覆盖项及原因：
- 未覆盖：peak 计数在重置后的具体取值（peak 由 reset_peak_host_memory_stats
  负责，其行为在该 API 专项文件中验证）。

同进程执行（2026-12-26 修订）：
- 锁页内存块释放后留在主机分配器的缓存中，再次申请同样大小时直接复用，不计入新的分配；
  同一进程中较早执行的用例可能留下这样的空闲块（补充用例流水线把一批文件放在同一个进程里执行）。
- _require_host_stats 在预热分配之前先释放主机分配器的缓存（torch._C._host_emptyCache，
  torch_npu 的 transfer_to_npu 把它重绑为 NPU 实现），保证本文件的分配都是真实的主机分配。

本轮修订（CUDA 实测）：
- 原守卫只做了一次 pinned 预热分配就查询统计。上游 torch/cuda/memory.py 中
  host_memory_stats() 在 torch.cuda.is_initialized() 为 False 时直接返回 {}；
  pinned 分配不进入 CUDA lazy init，CUDA 实测返回空字典
  （missing key pattern allocated_bytes*current: []）。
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
class TestCudaMemoryResetAccumulatedHostMemoryStats(TestCase):
    """Test cases for reset_accumulated_host_memory_stats."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_host_stats(self):
        # Check the device first: on a machine without an accelerator the CUDA
        # binding is legitimately absent (CPU-only builds), which is an
        # environment skip and not a missing backend binding.
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; pinned allocator stats need "
                          "an initialized backend")
        self.assertTrue(
            hasattr(torch.cuda.memory, 'reset_accumulated_host_memory_stats')
            and hasattr(torch.cuda.memory, 'host_memory_stats'),
            "The selected backend must provide host memory stats and reset",
        )
        self.assertTrue(
            hasattr(torch._C, '_cuda_hostMemoryStats')
            or getattr(torch.cuda.memory.host_memory_stats, '__module__', '').startswith('torch_npu'),
            "torch.cuda.memory.host_memory_stats requires a backend binding on the selected backend",
        )
        # torch.cuda.memory.host_memory_stats() delegates to
        # host_memory_stats_as_nested_dict(), which answers an empty dict while
        # torch.cuda.is_initialized() is False (torch/cuda/memory.py). A pinned
        # allocation alone never enters the CUDA lazy init, so the flag must be
        # flipped explicitly before the first stats query.
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        # Tests that ran earlier in the same process (the supplement pipeline
        # runs a batch of files in one pytest process) may have left freed
        # pinned blocks in the host allocator's cache. A request of the same
        # size reuses such a block without a new host allocation, and only a
        # real allocation grows the accumulated counters, so drop the cache
        # before the allocations of this file. torch_npu's transfer_to_npu
        # rebinds this entry to the NPU implementation.
        torch._C._host_emptyCache()
        # Serve one small pinned allocation before any stats query: the host
        # allocator only reports block statistics once it has served one.
        torch.empty(64, dtype=torch.uint8, pin_memory=True)

    def _stat_key(self, stats, prefix, suffix):
        for key in stats.keys():
            if key.startswith(prefix) and key.endswith(suffix):
                return key
        self.fail("host memory stats missing key pattern "
                  f"{prefix}*{suffix}: {sorted(stats.keys())}")

    def test_reset_zeroes_accumulated(self):
        """After the reset, the accumulated allocated/freed counters are zero."""
        self._require_host_stats()
        torch.cuda.memory.reset_accumulated_host_memory_stats()
        stats = torch.cuda.memory.host_memory_stats()
        self.assertEqual(stats[self._stat_key(stats, 'allocations', 'allocated')], 0)
        self.assertEqual(stats[self._stat_key(stats, 'allocations', 'freed')], 0)

    def test_reset_keeps_current(self):
        """The reset must not touch the 'current' counters."""
        self._require_host_stats()
        before = torch.cuda.memory.host_memory_stats()
        torch.cuda.memory.reset_accumulated_host_memory_stats()
        after = torch.cuda.memory.host_memory_stats()
        self.assertEqual(
            before[self._stat_key(before, 'allocated_bytes', 'current')],
            after[self._stat_key(after, 'allocated_bytes', 'current')])

    def test_reset_then_alloc_regrows(self):
        """A pinned allocation after the reset regrows the accumulated counter."""
        self._require_host_stats()
        torch.cuda.memory.reset_accumulated_host_memory_stats()
        pinned = torch.empty(4096, dtype=torch.uint8, pin_memory=True)
        stats = torch.cuda.memory.host_memory_stats()
        key = self._stat_key(stats, 'allocations', 'allocated')
        self.assertGreaterEqual(stats[key], 1)


if __name__ == "__main__":
    run_tests()
