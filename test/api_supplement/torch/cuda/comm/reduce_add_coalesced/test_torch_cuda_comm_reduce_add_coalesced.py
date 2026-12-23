# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.comm.reduce_add_coalesced 接口功能正确性
API 名称：torch.cuda.comm.reduce_add_coalesced
API 签名：reduce_add_coalesced(inputs, destination=None, buffer_size=10485760)
          -> tuple[Tensor, ...]

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | inputs 按张量位置分组的非空嵌套列表；空分组返回空元组 | 已覆盖（empty_groups_return_empty_tuple、各用例） |
| 枚举选项     | 本接口无枚举入参                                       | 不适用                            |
| 参数类型     | inputs: Iterable[Iterable[Tensor]]、destination: int、 | 已覆盖（sums_per_tensor_index、explicit_buffer_size） |
|              | buffer_size: int                                       |                                   |
| 传参与不传参 | destination 省略（当前设备）vs 显式传参；buffer_size   | 已覆盖（default_destination_is_current_device、两用例） |
|              | 默认 vs 显式小值（强制合并分块路径）                   |                                   |
| 等价类/边界值| 边界：单分组输入（按位求和退化为自身）；三分组         | 已覆盖（single_group_passes_through、three_groups_sum_in_order） |
| 正常传参     | 按张量位置跨分组求和，结果与 CPU golden 逐值一致       | 已覆盖（sums_per_tensor_index、integer_dtype_sums） |
| 异常传参     | CPU 输入被拒绝                                        | 已覆盖（rejects_cpu_input） |
| 异常传参     | 分组内形状不一致、分组长度不等                         | 已覆盖（rejects_mismatched_group_sizes、rejects_unequal_group_lengths） |
| 混合设备类型 | 输出落到 destination 设备；CPU 输入被拒绝              | 已覆盖（sums_per_tensor_index、rejects_cpu_input） |

每种错误实现的失效点：
- 分组错位 / 顺序错 / 求和错 → 各正常用例的 assert_close 失败；
- 结果与输入共享存储 → results_do_not_alias_inputs 的数值断言失败；
- 接受了 CPU 输入或不一致形状 → 对应 assertRaises 不再出现。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.cuda.comm 是 torch.cuda 不自动导入的子模块：实测未显式导入时
  torch.cuda.comm 抛 AttributeError，因此文件内显式 import torch.cuda.comm。
- gather / scatter / reduce_add_coalesced 的实现在 torch.nn.parallel.comm（实测
  __module__ 为 torch.nn.parallel.comm），不在 torch_npu.npu.__all__ 内、未换绑，
  经 torch._C._gather 等落到当前设备，destination 支持 CPU。
- 实测这些入口在 NPU 上可正常执行并与 CPU golden 逐值一致，不是缺依赖跳过。

未覆盖项及原因：
- 异常传参未覆盖：inputs 含 CPU 张量时 reduce_add 抛 AssertionError，但
  分组先经 _take_tensors/_flatten_dense_tensors 处理，异常触发点随分组
  结构变化，无法定位稳定异常形态，不构造伪异常。
- 未覆盖：多张加速卡分组。单卡环境无法构造真实多设备分组。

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
    # TestCase. This file compares floating point tensors with the
    # device-agnostic torch.testing.assert_close, so the fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# torch.cuda.comm is a submodule that torch.cuda does not auto-import, so
# torch.cuda.comm would raise AttributeError until it is imported explicitly.
# Import it here so the entry points resolve on every backend.
import torch.cuda.comm  # noqa: F401,E402


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCommReduceAddCoalesced(TestCase):
    """Test cases for torch.cuda.comm.reduce_add_coalesced numeric contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: inputs must live on an accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no accelerator device available: torch.cuda.comm."
                          "reduce_add_coalesced needs device tensors")
        self.assertTrue(hasattr(torch.cuda.comm, 'reduce_add_coalesced'),
                        "torch.cuda.comm.reduce_add_coalesced must be provided "
                        "by this build")

    def test_sums_per_tensor_index(self):
        """Position-wise sums across device groups match the CPU golden.

        Source contract (nn/parallel/comm.py:124-168): inputs[i][j] are
        summed across i for each tensor position j, results returned as a
        tuple in the original order on the destination device. A wrong
        grouping, order, or sum fails the assert_close asserts.
        """
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        b1 = torch.full((2, 3), 10.0, device=self.device)
        a2 = torch.full((2, 3), 2.0, device=self.device)
        b2 = torch.full((2, 3), 20.0, device=self.device)
        results = torch.cuda.comm.reduce_add_coalesced([[a1, b1], [a2, b2]], idx)
        self.assertIsInstance(results, tuple)
        self.assertEqual(len(results), 2)
        for r in results:
            # Results land on the requested destination device; torch.device('npu')
            # never equals torch.device('npu', 0), so compare type and index.
            self.assertEqual(r.device.type, self.device.type)
            self.assertEqual(r.device.index, idx)
        torch.testing.assert_close(results[0].cpu(), a1.cpu() + a2.cpu())
        torch.testing.assert_close(results[1].cpu(), b1.cpu() + b2.cpu())

    def test_explicit_buffer_size(self):
        """A tiny buffer_size forces the coalescing chunking path with equal sums."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        a2 = torch.full((2, 3), 2.0, device=self.device)
        results = torch.cuda.comm.reduce_add_coalesced(
            [[a1], [a2]], idx, buffer_size=1)
        self.assertEqual(len(results), 1)
        torch.testing.assert_close(results[0].cpu(), a1.cpu() + a2.cpu())

    def test_single_group_passes_through(self):
        """A single device group yields each tensor unchanged (sum of one)."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        b1 = torch.full((2, 3), 7.0, device=self.device)
        results = torch.cuda.comm.reduce_add_coalesced([[a1, b1]], idx)
        self.assertEqual(len(results), 2)
        torch.testing.assert_close(results[0].cpu(), a1.cpu())
        torch.testing.assert_close(results[1].cpu(), b1.cpu())

    def test_default_destination_is_current_device(self):
        """Omitting destination places every result on the current device index."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        a2 = torch.full((2, 3), 2.0, device=self.device)
        results = torch.cuda.comm.reduce_add_coalesced([[a1], [a2]])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].device.type, self.device.type)
        self.assertEqual(results[0].device.index, idx)
        torch.testing.assert_close(results[0].cpu(), a1.cpu() + a2.cpu())

    def test_integer_dtype_sums(self):
        """Integer tensors are summed exactly, like the CPU golden."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        i1 = torch.arange(6, dtype=torch.int32, device=self.device).reshape(2, 3)
        i2 = torch.arange(6, dtype=torch.int32, device=self.device).reshape(2, 3)
        results = torch.cuda.comm.reduce_add_coalesced([[i1], [i2]], idx)
        self.assertEqual(results[0].dtype, torch.int32)
        self.assertEqual(results[0].cpu().tolist(), (i1.cpu() + i2.cpu()).tolist())

    def test_three_groups_sum_in_order(self):
        """Three device groups with two different shapes keep position order.

        Failure it exposes: a wrong grouping (adding across positions), a
        reordered result, or a dropped group fails the per-position values.
        """
        self._require_accelerator()
        idx = torch.cuda.current_device()
        small = [torch.full((2, 3), float(v), device=self.device) for v in (1.0, 2.0, 4.0)]
        large = [torch.full((4, 3), float(v), device=self.device) for v in (10.0, 20.0, 40.0)]
        results = torch.cuda.comm.reduce_add_coalesced(
            [[small[0], large[0]], [small[1], large[1]], [small[2], large[2]]], idx
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(tuple(results[0].shape), (2, 3))
        self.assertEqual(tuple(results[1].shape), (4, 3))
        self.assertTrue(bool((results[0].cpu() == 7.0).all()))
        self.assertTrue(bool((results[1].cpu() == 70.0).all()))

    def test_results_do_not_alias_inputs(self):
        """Each result is a fresh tensor: editing an input afterwards leaves it unchanged."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        a2 = torch.full((2, 3), 2.0, device=self.device)
        results = torch.cuda.comm.reduce_add_coalesced([[a1], [a2]], idx)
        self.assertNotEqual(results[0].data_ptr(), a1.data_ptr())
        a1.add_(100.0)
        torch.testing.assert_close(results[0].cpu(), torch.full((2, 3), 3.0))

    def test_empty_groups_return_empty_tuple(self):
        """No tensor in any group yields an empty tuple."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        self.assertEqual(torch.cuda.comm.reduce_add_coalesced([[], []], idx), ())

    def test_rejects_cpu_input(self):
        """A CPU tensor inside a group is rejected (only device tensors are summed)."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        with self.assertRaisesRegex(AssertionError, "reduce_add expects all inputs"):
            torch.cuda.comm.reduce_add_coalesced([[torch.ones(2, 3)], [torch.ones(2, 3)]], idx)

    def test_rejects_mismatched_group_sizes(self):
        """Tensors at one position with different sizes across groups raise ValueError."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        a2 = torch.full((4, 3), 2.0, device=self.device)
        with self.assertRaisesRegex(ValueError, "invalid size"):
            torch.cuda.comm.reduce_add_coalesced([[a1], [a2]], idx)

    def test_rejects_unequal_group_lengths(self):
        """Groups holding different numbers of tensors raise ValueError."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        a1 = torch.full((2, 3), 1.0, device=self.device)
        b1 = torch.full((2, 3), 7.0, device=self.device)
        a2 = torch.full((2, 3), 2.0, device=self.device)
        with self.assertRaises(ValueError):
            torch.cuda.comm.reduce_add_coalesced([[a1, b1], [a2]], idx)


if __name__ == "__main__":
    run_tests()
