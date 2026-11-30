# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.UntypedStorage.tolist 接口功能正确性
API 名称：torch.UntypedStorage.tolist
API 签名：tolist(self) -> list[int]
         （源码 torch/storage.py L266-L268：UntypedStorage 经基类 _StorageBase
          的实例方法（非 property/classmethod），返回 list(self)，即按字节
          迭代 __getitem__ 的 int 列表；元素取值域 0..255）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空 storage（0 字节）与非空 storage     | 已覆盖（on_empty_storage、         |
|              | 两种形态                               | returns_elements_as_list）         |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参；返回 Python list，元素为 int   | 已覆盖（returns_elements_as_list、 |
|              |                                        | elements_are_python_ints）         |
| 传参与不传参 | 仅无参调用形态；传参必须 TypeError     | 已覆盖（takes_no_arguments）       |
| 等价类/边界  | 字节值边界 0 与 255；与张量视图的      | 已覆盖（elements_are_python_ints、 |
|              | 等价性                                 | matches_tensor_view）              |
| 正常传参     | tolist 内容与底层字节逐一一致          | 已覆盖（returns_elements_as_list） |
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 元素读取经 tensor.set_().item() 路径， | 未覆盖及原因见下                   |
|              | 设备侧语义无独立契约                   |                                    |

未覆盖项及原因：
- 未覆盖：加速器 storage 上的 tolist。元素读取路径在设备侧依赖设备内存
  访问实现，本文件无法在无设备环境构造可证伪断言，不做伪对照。

注意：tolist 与 buffer 内容一致的断言通过「独立构造的字节序列」与
     「张量视图 tolist」双路径交叉验证。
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
class TestUntypedStorageTolist(TestCase):
    """Test cases for torch.UntypedStorage.tolist."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_tolist_returns_elements_as_list(self):
        """tolist() returns a Python list matching the underlying bytes."""
        storage = torch.UntypedStorage([1, 2, 3])
        result = storage.tolist()
        self.assertIsInstance(result, list)
        self.assertEqual(result, [1, 2, 3])

    def test_tolist_elements_are_python_ints(self):
        """tolist() elements are ints covering the byte boundary values 0/255."""
        storage = torch.UntypedStorage([0, 255])
        result = storage.tolist()
        self.assertEqual(result, [0, 255])
        self.assertTrue(all(isinstance(v, int) for v in result))

    def test_tolist_on_empty_storage(self):
        """tolist() on a 0-byte storage returns an empty list."""
        storage = torch.UntypedStorage(0)
        self.assertEqual(storage.tolist(), [])
        self.assertEqual(len(storage), 0)

    def test_tolist_matches_tensor_view(self):
        """tolist() agrees with the uint8 tensor view of the same storage."""
        storage = torch.UntypedStorage([10, 20, 30])
        view = torch.tensor([], dtype=torch.uint8).set_(storage)
        self.assertEqual(storage.tolist(), view.tolist())

    def test_tolist_takes_no_arguments(self):
        """tolist() is a zero-argument method: extra args raise TypeError."""
        storage = torch.UntypedStorage([1, 2, 3])
        with self.assertRaises(TypeError):
            storage.tolist(1)


if __name__ == "__main__":
    run_tests()
