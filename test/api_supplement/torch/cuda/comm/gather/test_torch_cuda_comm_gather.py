# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.comm.gather 接口功能正确性
API 名称：torch.cuda.comm.gather
API 签名：gather(tensors, dim=0, destination=None, *, out=None) -> Tensor

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | tensors 列表非空（单元素列表的退化输入）               | 已覆盖（single_tensor_is_identity、concatenates_device_tensors） |
| 枚举选项     | dim 取 0 / 1 / 负数（-1）三个方向                     | 已覆盖（concatenates_device_tensors、gathers_along_dim1） |
| 枚举选项     | 负数 dim（-1）按最后一维拼接                           | 已覆盖（gathers_along_last_dim）       |
| 参数类型     | tensors: list[Tensor]、destination: int/device/str     | 已覆盖（to_cpu_destination）      |
|              | destination 显式传设备序号                             | 已覆盖（explicit_destination_index_matches_default） |
|              | out: 预分配 Tensor（CPU 或设备）                       | 已覆盖（out_keyword_stores_into_existing_tensor） |
| 传参与不传参 | 默认 destination（当前设备）vs 显式传参                | 已覆盖（concatenates_device_tensors、to_cpu_destination） |
|              | out= 变体                                              | 已覆盖（out_keyword_stores_into_existing_tensor） |
| 等价类/边界值| 边界：destination 与 out 互斥；out 形状不符；空列表   | 已覆盖（rejects_out_with_destination、rejects_wrong_out_shape、rejects_empty_list） |
| 正常传参     | 拼接结果与 CPU golden（torch.cat）逐值一致             | 已覆盖（各正常用例）              |
| 异常传参     | 互斥参数 / 形状不符 / 空列表 -> RuntimeError           | 已覆盖（rejects_* 用例）          |
| 混合设备类型 | 设备张量 gather 至 CPU destination；CPU / 设备混合输入被拒绝 | 已覆盖（to_cpu_destination、rejects_cpu_and_mixed_inputs） |

每种错误实现的失效点：
- 拼接顺序错 / 丢张量 / 落错设备 → 各正常用例的 assert_close / device 断言失败；
- out= 没有写入调用者传入的张量 → out_keyword_stores_into_existing_tensor 的 assertIs / 数值断言失败；
- 接受了 CPU 或混合设备输入 → rejects_cpu_and_mixed_inputs 的 assertRaises 不再出现。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.cuda.comm 是 torch.cuda 不自动导入的子模块：实测未显式导入时
  torch.cuda.comm 抛 AttributeError，因此文件内显式 import torch.cuda.comm。
- gather / scatter / reduce_add_coalesced 的实现在 torch.nn.parallel.comm（实测
  __module__ 为 torch.nn.parallel.comm），不在 torch_npu.npu.__all__ 内、未换绑，
  经 torch._C._gather 等落到当前设备，destination 支持 CPU。
- 实测这些入口在 NPU 上可正常执行并与 CPU golden 逐值一致，不是缺依赖跳过。

未覆盖项及原因：
- 未覆盖：多张加速卡场景（tensors 分布在不同设备）。单卡环境无法构造，
  已用同设备双张量覆盖拼接语义与设备放置契约。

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
class TestCommGather(TestCase):
    """Test cases for torch.cuda.comm.gather numeric and placement contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: gather moves device tensors, so a device is required."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no accelerator device available: torch.cuda.comm.gather "
                          "needs device tensors")
        self.assertTrue(hasattr(torch.cuda.comm, 'gather'),
                        "torch.cuda.comm.gather must be provided by this build")

    def test_concatenates_device_tensors(self):
        """Default destination (current device): values equal torch.cat golden.

        A wrong concatenation order, missing tensor, or misplaced result
        device fails the assert_close/device asserts.
        """
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.cuda.comm.gather([t1, t2], dim=0)
        self.assertIsInstance(out, torch.Tensor)
        # torch.device('npu') never equals torch.device('npu', 0), so the
        # contract is checked as "same device type, on the current index":
        # the default destination is the current device.
        self.assertEqual(out.device.type, self.device.type)
        self.assertEqual(out.device.index, torch.cuda.current_device())
        expected = torch.cat([t1.cpu(), t2.cpu()], dim=0)
        torch.testing.assert_close(out.cpu(), expected)

    def test_gathers_along_dim1(self):
        """dim=1 concatenates along the second axis against the CPU golden."""
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.cuda.comm.gather([t1, t2], dim=1)
        self.assertEqual(tuple(out.shape), (2, 6))
        expected = torch.cat([t1.cpu(), t2.cpu()], dim=1)
        torch.testing.assert_close(out.cpu(), expected)

    def test_to_cpu_destination(self):
        """destination='cpu' places the gathered tensor on CPU with correct values.

        Source contract (nn/parallel/comm.py:231): destination may be CPU.
        """
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.cuda.comm.gather([t1, t2], dim=0, destination='cpu')
        self.assertEqual(out.device, torch.device('cpu'))
        expected = torch.cat([t1.cpu(), t2.cpu()], dim=0)
        torch.testing.assert_close(out, expected)

    def test_rejects_out_with_destination(self):
        """destination and out are mutually exclusive -> RuntimeError.

        Source contract (nn/parallel/comm.py:260-263): passing both raises.
        """
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.empty(4, 3, device=self.device)
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.gather([t1, t2], dim=0, destination=self.device, out=out)

    def test_single_tensor_is_identity(self):
        """A one-element list yields that tensor's values unchanged."""
        self._require_accelerator()
        t1 = torch.full((2, 3), 5.0, device=self.device)
        out = torch.cuda.comm.gather([t1], dim=0)
        torch.testing.assert_close(out.cpu(), t1.cpu())

    def test_gathers_along_last_dim(self):
        """A negative dim (-1) concatenates along the last axis like torch.cat."""
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.cuda.comm.gather([t1, t2], dim=-1)
        self.assertEqual(tuple(out.shape), (2, 6))
        torch.testing.assert_close(out.cpu(), torch.cat([t1.cpu(), t2.cpu()], dim=-1))

    def test_explicit_destination_index_matches_default(self):
        """destination=<current device index> equals the default placement and values."""
        self._require_accelerator()
        idx = torch.cuda.current_device()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        out = torch.cuda.comm.gather([t1, t2], dim=0, destination=idx)
        self.assertEqual(out.device.type, self.device.type)
        self.assertEqual(out.device.index, idx)
        torch.testing.assert_close(out.cpu(), torch.cat([t1.cpu(), t2.cpu()], dim=0))

    def test_out_keyword_stores_into_existing_tensor(self):
        """out= returns the caller's tensor itself, filled with the concatenation.

        Source contract (nn/parallel/comm.py:264): the out variant returns the
        out tensor. Both a CPU and a device out tensor are accepted.
        """
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        expected = torch.cat([t1.cpu(), t2.cpu()], dim=0)
        for out in (torch.empty(4, 3), torch.empty(4, 3, device=self.device)):
            with self.subTest(out_device=out.device.type):
                result = torch.cuda.comm.gather([t1, t2], dim=0, out=out)
                self.assertIs(result, out)
                torch.testing.assert_close(result.cpu(), expected)

    def test_rejects_wrong_out_shape(self):
        """An out tensor whose dim size is not the sum of the inputs raises RuntimeError."""
        self._require_accelerator()
        t1 = torch.full((2, 3), 1.0, device=self.device)
        t2 = torch.full((2, 3), 2.0, device=self.device)
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.gather([t1, t2], dim=0, out=torch.empty(3, 3, device=self.device))

    def test_rejects_empty_list(self):
        """An empty tensor list raises RuntimeError instead of returning garbage."""
        self._require_accelerator()
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.gather([], dim=0)

    def test_rejects_cpu_and_mixed_inputs(self):
        """CPU-only and CPU/device mixed inputs are both rejected with RuntimeError."""
        self._require_accelerator()
        cpu_tensor = torch.ones(2, 3)
        device_tensor = torch.full((2, 3), 2.0, device=self.device)
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.gather([cpu_tensor, torch.ones(2, 3)], dim=0)
        with self.assertRaises(RuntimeError):
            torch.cuda.comm.gather([device_tensor, cpu_tensor], dim=0)


if __name__ == "__main__":
    run_tests()
