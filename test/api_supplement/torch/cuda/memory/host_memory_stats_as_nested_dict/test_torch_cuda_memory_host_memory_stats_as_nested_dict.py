# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.host_memory_stats_as_nested_dict 接口功能正确性
API 名称：torch.cuda.memory.host_memory_stats_as_nested_dict
API 签名：host_memory_stats_as_nested_dict() -> dict[str, Any]

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 初始化后返回非空嵌套字典                    | 已覆盖（nested_structure_contract）   |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 返回 dict，核心族下为含 current/peak/       | 已覆盖（nested_structure_contract）   |
|              | allocated/freed 的子字典                    |                                       |
| 传参与不传参 | 无参形态（源码不接收 device 参数）          | 已覆盖（各用例）                      |
| 等价类/边界  | 嵌套结构与 host_memory_stats 展平键集一致   | 已覆盖（nested_matches_flattened）    |
| 正常传参     | allocated_bytes 键存在且含四个度量          | 已覆盖（nested_structure_contract）   |
| 异常传参     | 无异常路径（无入参不触发参数校验）          | 不适用                                |
| 混合设备类型 | host pinned 分配器为进程级全局              | 不适用                                |

调用路径（2026-12-26 修订）：
- 被测接口按清单 API 名指定的子模块路径调用，即 torch.cuda.memory.host_memory_stats_as_nested_dict(...)，
  不经由顶层入口 torch.cuda.host_memory_stats_as_nested_dict(...)。
- torch_npu 2.15.0（v2.15.0-26.3.0）的 transfer_to_npu 已把 torch.cuda.memory 子模块中与
  torch_npu.npu.memory.__all__ 同名的接口逐个替换为 NPU 实现
  （torch_npu/contrib/transfer_to_npu.py 的 _patch_cuda，经
  torch_npu/_init/patches/monkey_patches.py 的 _apply_patches 生效），该子模块路径在 NPU 上
  执行的是 NPU 实现。
- A5 实测（torch 2.15.0+cpu / torch_npu 2.15.0）：本文件用例在 NPU 上全部通过。
  2026-12-14 的修订曾按当时的 torch_npu 源码（子模块未映射）把该路径登记为缺口。
- 设备入口（torch.cuda.init / is_initialized / is_available）不是被测接口，仍走已换绑的设备入口。

未覆盖项及原因：
- 未覆盖：host_alloc_time 计时子结构各字段（total/max/min/count/avg）的数值
  断言，计时值随环境波动，仅键结构已由展平一致性间接覆盖。

本轮修订（CUDA 实测）：
- 原守卫只做了一次 pinned 预热分配就查询统计。上游 torch/cuda/memory.py 中
  host_memory_stats_as_nested_dict() 在 torch.cuda.is_initialized() 为 False 时
  直接返回 {}；pinned 分配不进入 CUDA lazy init，CUDA 实测返回空字典
  （0 not greater than 0）。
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


def _flatten(nested, prefix=""):
    """Flatten a nested stats dict the same way host_memory_stats does."""
    out = {}
    for key, value in nested.items():
        flat_key = prefix + str(key)
        if isinstance(value, dict):
            out.update(_flatten(value, flat_key + "."))
        else:
            out[flat_key] = value
    return out


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaMemoryHostMemoryStatsAsNestedDict(TestCase):
    """Test cases for torch.cuda.memory.host_memory_stats_as_nested_dict."""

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
            hasattr(torch.cuda.memory, 'host_memory_stats_as_nested_dict')
            and hasattr(torch.cuda.memory, 'host_memory_stats'),
            "The selected backend must provide flat and nested host memory stats",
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
        # Serve one small pinned allocation before any stats query: the host
        # allocator only reports block statistics once it has served one.
        torch.empty(64, dtype=torch.uint8, pin_memory=True)

    def test_nested_structure_contract(self):
        """allocated_bytes family carries the four documented metrics."""
        self._require_host_stats()
        nested = torch.cuda.memory.host_memory_stats_as_nested_dict()
        self.assertIsInstance(nested, dict)
        self.assertGreater(len(nested), 0)
        self.assertIn('allocated_bytes', nested)
        family = nested['allocated_bytes']
        self.assertIsInstance(family, dict)
        if 'all' in family:
            family = family['all']
        for metric in ('current', 'peak', 'allocated', 'freed'):
            self.assertIn(metric, family)

    def test_nested_matches_flattened(self):
        """Flattening the nested dict reproduces host_memory_stats' key set."""
        self._require_host_stats()
        nested = torch.cuda.memory.host_memory_stats_as_nested_dict()
        flattened_keys = set(_flatten(nested).keys())
        self.assertGreater(len(flattened_keys), 0)
        stats_keys = set(torch.cuda.memory.host_memory_stats().keys())
        self.assertEqual(flattened_keys, stats_keys)


if __name__ == "__main__":
    run_tests()
