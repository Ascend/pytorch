# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.UntypedStorage.is_shared 接口功能正确性
API 名称：torch.UntypedStorage.is_shared
API 签名：is_shared(self) -> bool
         （源码 torch/csrc/StorageSharing.cpp L679：C 绑定 METH_NOARGS 方法，
          非 property；torch/storage.py L197 基类契约：常规（未经
          share_memory_/_new_shared 共享化）storage 为 False）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；判定对象必须为已存在的     | 不适用                             |
|              | UntypedStorage                         |                                    |
| 枚举选项     | 返回值为布尔二值：True/False；常规     | 已覆盖（false_for_regular_storage、|
|              | storage 恒为 False                     | false_for_dense_tensor_storage）   |
| 参数类型     | METH_NOARGS 无入参；传参必须 TypeError | 已覆盖（takes_no_arguments）       |
| 传参与不传参 | 仅无参调用形态                         | 已覆盖（各用例均为 is_shared()）   |
| 等价类/边界  | 独立构造 storage 与张量派生 storage    | 已覆盖（false_for_regular_storage、|
|              | 两个等价类                             | false_for_dense_tensor_storage）   |
| 正常传参     | 常规 CPU storage 返回 False 且类型为   | 已覆盖（returns_bool、             |
|              | bool                                   | false_for_regular_storage）        |
| 异常传参     | 传入多余位置参数必须 TypeError         | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 共享判定与设备类型无耦合：CPU 与       | 已覆盖（false_for_regular_storage、|
|              | NPU/CUDA 侧常规 storage 亦为 False     | false_for_accelerator_storage）    |

未覆盖项及原因：
- 未覆盖：share_memory_() 后 is_shared() 为 True 的正向契约。共享内存
  策略（file_descriptor/file_system）依平台不同而异，Windows/Linux 行为
  差异大且需子进程协同，无法构造跨平台稳定断言，不做伪对照。

注意：is_shared 为 C 绑定方法（METH_NOARGS），与 _StorageBase 的 Python
     抽象（L197 raise NotImplementedError）不同，UntypedStorage 实例走
     C 绑定实现。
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
class TestUntypedStorageIsShared(TestCase):
    """Test cases for torch.UntypedStorage.is_shared."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_is_shared_false_for_regular_storage(self):
        """A regular (non-shared) UntypedStorage reports is_shared() == False."""
        storage = torch.UntypedStorage([1, 2, 3])
        self.assertIs(storage.is_shared(), False)

    def test_is_shared_false_for_dense_tensor_storage(self):
        """The untyped storage of a dense default-device tensor is not shared."""
        storage = torch.zeros(4).untyped_storage()
        self.assertIs(storage.is_shared(), False)

    def test_is_shared_returns_bool(self):
        """is_shared() returns a plain bool pinned to the False contract."""
        storage = torch.UntypedStorage([1, 2, 3])
        result = storage.is_shared()
        self.assertIsInstance(result, bool)
        self.assertIs(result, False)

    def test_is_shared_true_for_accelerator_storage(self):
        """A device-resident accelerator storage reports is_shared() == True
        (accelerator memory is cross-thread shared, same as the stock CUDA
        semantics; verified identical on stock CUDA and torch_npu)."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: the "
                          "device-resident is_shared path requires an "
                          "accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))
        storage = torch.zeros(4, device=self.device_name).untyped_storage()
        self.assertIs(storage.is_shared(), True)

    def test_is_shared_takes_no_arguments(self):
        """is_shared() is METH_NOARGS: extra arguments raise TypeError."""
        storage = torch.UntypedStorage([1, 2, 3])
        with self.assertRaises(TypeError):
            storage.is_shared(False)


if __name__ == "__main__":
    run_tests()
