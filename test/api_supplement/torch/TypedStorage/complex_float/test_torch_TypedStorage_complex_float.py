# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.TypedStorage.complex_float 接口功能正确性
API 名称：torch.TypedStorage.complex_float
API 签名：complex_float(self) -> torch.TypedStorage
         （源码 torch/storage.py L1394-L1397：实例方法，非 property/classmethod，
          内部调用 self._to(torch.cfloat)，返回携带目标 dtype 的 TypedStorage）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空 storage 与非空 storage 两种形态     | 已覆盖（on_empty_storage、         |
|              |                                        | values_are_zero_imaginary_complex） |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无显式入参（转换目标固定为 torch.cfloat）| 已覆盖（returns_typed_storage_    |
|              |                                        | with_target_dtype）                |
| 传参与不传参 | 仅无参形态；传入多余参数必须抛 TypeError | 已覆盖（takes_no_arguments）      |
| 等价类/边界  | float 源 / int 源 / 空源三类源 dtype； | 已覆盖（values_are_zero_imaginary_ |
|              | 虚部按数值转换语义为 0                 | complex、from_integer_source_      |
|              |                                        | storage、on_empty_storage）        |
| 正常传参     | 转换后 dtype/长度/字节数/复数值均正确  | 已覆盖（returns_typed_storage_     |
|              |                                        | with_target_dtype、                |
|              |                                        | values_are_zero_imaginary_complex） |
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 见未覆盖项：加速器复数 cast 覆盖度后端相关 | 未覆盖及原因见下               |

未覆盖项及原因：
- 未覆盖：加速器 storage 上的 complex_float 转换。NPU/CUDA 后端对复数
  （cfloat）cast 的覆盖度依后端实现而异，无法构造稳定双端可证伪断言，
  不做伪对照；本文件仅覆盖 CPU 路径。

注意：本接口在 v2.15.0 torch/storage.py 中为 TypedStorage 的实例方法
     （非 property/classmethod）；数值断言统一使用 torch.testing.assert_close。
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
class TestTypedStorageComplexFloat(TestCase):
    """Test cases for torch.TypedStorage.complex_float."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_complex_float_returns_typed_storage_with_target_dtype(self):
        """complex_float() returns a TypedStorage whose dtype is torch.cfloat."""
        src = torch.TypedStorage([1.5, -2.5], dtype=torch.float32)
        dst = src.complex_float()
        self.assertIsInstance(dst, torch.TypedStorage)
        self.assertEqual(dst.dtype, torch.cfloat)
        self.assertEqual(len(dst), 2)
        # 2 cfloat elements x 8 bytes each = 16 bytes.
        self.assertEqual(dst.nbytes(), 16)

    def test_complex_float_values_are_zero_imaginary_complex(self):
        """complex_float() promotes each real value to a zero-imaginary complex."""
        src = torch.TypedStorage([1.5, -2.5], dtype=torch.float32)
        dst = src.complex_float()
        view = torch.empty(0, dtype=torch.cfloat).set_(dst.untyped())
        expected = torch.tensor([1.5, -2.5]).to(torch.cfloat)
        torch.testing.assert_close(view, expected)
        self.assertEqual(dst[1], -2.5 + 0j)

    def test_complex_float_on_empty_storage(self):
        """complex_float() keeps an empty storage empty (0 elements, 0 bytes)."""
        src = torch.TypedStorage([], dtype=torch.float32)
        dst = src.complex_float()
        self.assertEqual(len(dst), 0)
        self.assertEqual(dst.nbytes(), 0)

    def test_complex_float_from_integer_source_storage(self):
        """complex_float() accepts an integer TypedStorage and preserves values."""
        src = torch.TypedStorage([3], dtype=torch.int32)
        dst = src.complex_float()
        self.assertEqual(dst.dtype, torch.cfloat)
        view = torch.empty(0, dtype=torch.cfloat).set_(dst.untyped())
        torch.testing.assert_close(view, torch.tensor([3.0]).to(torch.cfloat))

    def test_complex_float_takes_no_arguments(self):
        """complex_float() is a zero-argument method: extra args raise TypeError."""
        src = torch.TypedStorage([1.0], dtype=torch.float32)
        with self.assertRaises(TypeError):
            src.complex_float(torch.cfloat)


if __name__ == "__main__":
    run_tests()
