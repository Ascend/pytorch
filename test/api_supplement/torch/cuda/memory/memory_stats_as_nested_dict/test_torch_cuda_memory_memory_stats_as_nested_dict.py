# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.memory_stats_as_nested_dict 接口功能正确性
API 名称：torch.cuda.memory.memory_stats_as_nested_dict
API 签名：memory_stats_as_nested_dict(device: Device | None = None) -> dict[str, Any]

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 初始化后返回非空嵌套统计                    | 已覆盖（nested_core_structure）       |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | allocated_bytes 下按 all/large_pool/        | 已覆盖（nested_core_structure）       |
|              | small_pool 分池且含四度量                   |                                       |
| 传参与不传参 | device 缺省与显式传当前设备两种形态         | 已覆盖（explicit_device_matches）     |
| 等价类/边界  | 分配 8192 字节后 current 增量 >= 8192       | 已覆盖（current_tracks_allocation）   |
| 正常传参     | 设备分配反映到 allocated_bytes.all.current  | 已覆盖（current_tracks_allocation）   |
| 异常传参     | 无异常路径（device 参数由 _get_device_index | 不适用                                |
|              | 归一化，非法设备属底层行为）                |                                       |
| 混合设备类型 | 按 device 参数返回对应设备统计              | 已覆盖（explicit_device_matches）     |

未覆盖项及原因：
- 未覆盖：reserved_bytes_by_private_pools 嵌套键（元组键展平为 "0_1"）的取值
  对照，该键仅在创建过私有池并发生分配时出现，结构由 memory_stats 展平逻辑
  间接保证，此处不重复构造。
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
class TestCudaMemoryStatsAsNestedDict(TestCase):
    """Test cases for torch.cuda.memory.memory_stats_as_nested_dict."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_nested_stats(self):
        if not hasattr(torch.cuda, 'memory_stats_as_nested_dict'):
            self.skipTest("torch.cuda.memory_stats_as_nested_dict is not provided "
                          "by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; device memory stats need an "
                          "initialized device")

    def _warm_up_allocator(self):
        """Serve one small device allocation before querying stats.

        Platform-behavior alignment: stock CUDA builds answer memory stats
        with an empty dict until the caching allocator has served its first
        device allocation (the stats call itself does not trigger lazy
        device init), while the NPU adapter answers with a fully populated
        structure unconditionally. Warming up first puts both platforms in
        the same initialized-allocator state.
        """
        if self.device_name != 'cpu':
            torch.zeros(8, dtype=torch.uint8, device=self.device_name)

    def test_nested_core_structure(self):
        """allocated_bytes is split by pool and carries the four metrics."""
        self._require_nested_stats()
        self._warm_up_allocator()
        nested = torch.cuda.memory_stats_as_nested_dict()
        self.assertIsInstance(nested, dict)
        self.assertGreater(len(nested), 0)
        self.assertIn('allocated_bytes', nested)
        family = nested['allocated_bytes']
        self.assertIsInstance(family, dict)
        for pool in ('all', 'large_pool', 'small_pool'):
            self.assertIn(pool, family)
            for metric in ('current', 'peak', 'allocated', 'freed'):
                self.assertIn(metric, family[pool])

    def test_current_tracks_allocation(self):
        """An 8192-byte device allocation grows allocated_bytes.all.current by >= 8192."""
        self._require_nested_stats()
        self._warm_up_allocator()
        before = torch.cuda.memory_stats_as_nested_dict()
        tensor = torch.zeros(8192, dtype=torch.uint8, device=self.device_name)
        after = torch.cuda.memory_stats_as_nested_dict()
        delta = (after['allocated_bytes']['all']['current']
                 - before['allocated_bytes']['all']['current'])
        self.assertGreaterEqual(delta, 8192)

    def test_explicit_device_matches(self):
        """Passing the current device explicitly matches the default nested stats."""
        self._require_nested_stats()
        self._warm_up_allocator()
        default_stats = torch.cuda.memory_stats_as_nested_dict()
        explicit_stats = torch.cuda.memory_stats_as_nested_dict(
            torch.cuda.current_device())
        self.assertEqual(default_stats['allocated_bytes']['all']['current'],
                         explicit_stats['allocated_bytes']['all']['current'])


if __name__ == "__main__":
    run_tests()
