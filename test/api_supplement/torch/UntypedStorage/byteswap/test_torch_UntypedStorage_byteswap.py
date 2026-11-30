# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.UntypedStorage.byteswap 接口功能正确性
API 名称：torch.UntypedStorage.byteswap
API 签名：byteswap(self, dtype) -> None
         （源码 torch/storage.py L428-L434：实例方法，按 dtype 元素尺寸在
          底层缓冲区上原位交换字节；复数 dtype 元素尺寸减半（复数的实部/
          虚部之间不交换）；底层 C 绑定 _byteswap 要求 elem_size ∈ {1,2,4,8}
          且 nbytes 是 elem_size 的倍数（torch/csrc/StorageMethods.cpp
          L614-L635），否则 RuntimeError）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空 storage（0 字节）与非空 storage     | 已覆盖（on_empty_storage 及各      |
|              | 两种形态                               | 非空用例）                         |
| 枚举选项     | elem_size 有效档位 1/2/4/8             | 已覆盖（uint8=1、int16=2、         |
|              |                                        | int32=4、float64=8、cfloat=8/2=4   |
|              |                                        | 各档位用例）                       |
| 参数类型     | 必须传入 torch.dtype；缺参 TypeError   | 已覆盖（requires_dtype_argument）  |
| 传参与不传参 | 不传参必须 TypeError，传 dtype 正常    | 已覆盖（requires_dtype_argument    |
|              |                                        | 与各正常用例）                     |
| 等价类/边界  | 单字节 no-op 边界、字节数非整除异常、  | 已覆盖（single_byte_elements_is_   |
|              | 复数减半边界                           | noop、length_not_multiple_raises、 |
|              |                                        | complex_dtype_swaps_within_number）|
| 正常传参     | 原位交换后字节序翻转关系可逐字节验证   | 已覆盖（swaps_two_byte_elements、  |
|              |                                        | reverses_four_byte_elements 等）   |
| 异常传参     | 非法长度必须 RuntimeError；缺参        | 已覆盖（length_not_multiple_raises、|
|              | 必须 TypeError                         | requires_dtype_argument）          |
| 混合设备类型 | byteswap 在底层用裸指针操作内存，仅    | 未覆盖及原因见下                   |
|              | CPU 缓冲区有稳定字节契约               |                                    |

未覆盖项及原因：
- 未覆盖：加速器 storage 上的 byteswap。C 绑定对底层缓冲区做裸指针字节
  交换，对设备侧内存无稳定文档化契约，无法构造可证伪断言，不做伪对照。

注意：返回值为 None（原位修改），断言对 storage.tolist() 的逐字节结果。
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
class TestUntypedStorageByteswap(TestCase):
    """Test cases for torch.UntypedStorage.byteswap."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_byteswap_swaps_two_byte_elements(self):
        """byteswap(int16) swaps the bytes inside each 2-byte element."""
        storage = torch.UntypedStorage([0x01, 0x02, 0x03, 0x04])
        ret = storage.byteswap(torch.int16)
        self.assertIsNone(ret)
        self.assertEqual(storage.tolist(), [0x02, 0x01, 0x04, 0x03])

    def test_byteswap_reverses_four_byte_elements(self):
        """byteswap(int32) reverses the bytes inside each 4-byte element."""
        storage = torch.UntypedStorage([0x01, 0x02, 0x03, 0x04])
        storage.byteswap(torch.int32)
        self.assertEqual(storage.tolist(), [0x04, 0x03, 0x02, 0x01])

    def test_byteswap_reverses_eight_byte_elements(self):
        """byteswap(float64) reverses the bytes inside each 8-byte element."""
        storage = torch.UntypedStorage(
            [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08])
        storage.byteswap(torch.float64)
        self.assertEqual(storage.tolist(),
                         [0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01])

    def test_byteswap_complex_dtype_swaps_within_each_number(self):
        """byteswap(cfloat) halves the element size: swap inside each complex
        number, never across its real/imaginary boundary."""
        storage = torch.UntypedStorage(
            [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08])
        storage.byteswap(torch.cfloat)
        self.assertEqual(storage.tolist(),
                         [0x04, 0x03, 0x02, 0x01, 0x08, 0x07, 0x06, 0x05])

    def test_byteswap_single_byte_elements_is_noop(self):
        """byteswap(uint8) is a byte-order no-op and still returns None."""
        storage = torch.UntypedStorage([0x01, 0x02])
        ret = storage.byteswap(torch.uint8)
        self.assertIsNone(ret)
        self.assertEqual(storage.tolist(), [0x01, 0x02])

    def test_byteswap_on_empty_storage(self):
        """byteswap on a 0-byte storage is a no-op and returns None."""
        storage = torch.UntypedStorage(0)
        ret = storage.byteswap(torch.int16)
        self.assertIsNone(ret)
        self.assertEqual(storage.tolist(), [])

    def test_byteswap_length_not_multiple_of_element_size_raises(self):
        """byteswap(int32) on 3 bytes raises RuntimeError (length mismatch)."""
        storage = torch.UntypedStorage([0x01, 0x02, 0x03])
        with self.assertRaises(RuntimeError):
            storage.byteswap(torch.int32)

    def test_byteswap_requires_dtype_argument(self):
        """byteswap() without its required dtype argument raises TypeError."""
        storage = torch.UntypedStorage([0x01, 0x02])
        with self.assertRaises(TypeError):
            storage.byteswap()


if __name__ == "__main__":
    run_tests()
