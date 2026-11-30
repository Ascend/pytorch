# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.serialization.StorageType 接口功能正确性
API 名称：torch.serialization.StorageType
API 签名：class StorageType: __init__(self, name)；dtype 属性；
         __str__ 返回 f"StorageType(dtype={self.dtype})"
         （源码 torch/serialization.py:1987-1996；__init__ 调用
         _get_dtype_from_pickle_storage_type(name)（torch/storage.py:1561-1568），
         将旧式序列化中的存储类型名（如 "FloatStorage"）映射为 torch.dtype，
         未知名抛 KeyError）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 合法存储类型名可构造实例；非法名构造失败   | 已覆盖（known_storage_names_map_to_dtypes、     |
|              |                                             | unknown_name_raises_key_error）                 |
| 枚举选项     | 旧式 <type>Storage 名称枚举逐一映射 dtype   | 已覆盖（known_storage_names_map_to_dtypes）     |
| 参数类型     | name 为 str；dtype 属性为 torch.dtype      | 已覆盖（dtype_property_is_torch_dtype）         |
| 传参与不传参 | name 必传，缺参触发 TypeError              | 已覆盖（missing_name_raises_type_error）        |
| 等价类/边界  | 逐 dtype 边界对照（float/int/bool/complex）| 已覆盖（known_storage_names_map_to_dtypes、     |
|              |                                             | string_representation）                         |
| 正常传参     | 构造后 str() 输出形如 StorageType(dtype=..)| 已覆盖（string_representation）                 |
| 异常传参     | 未知名 -> KeyError；缺参 -> TypeError      | 已覆盖（unknown_name_raises_key_error、         |
|              |                                             | missing_name_raises_type_error）                |
| 混合设备类型 | 存储类型标记类只编码 dtype，不携带设备信息 | 不适用                                          |

未覆盖项及原因：
- 未覆盖：StorageType 在 _legacy_load 反序列化管线中的端到端使用
  （find_class 返回 StorageType(name)，见 serialization.py:1681-1687）。
  构造旧格式二进制序列化文件超出本单测范围；其行为契约（名称->dtype
  映射、KeyError 兜底）已由本文件直接断言。
- 未覆盖：量化存储名（QInt8Storage 等）的映射，torch.histogram 之外的
  量化 dtype 在此环境构造不可靠，不扩充枚举覆盖面。

注意：本接口为纯 torch 契约，不依赖任何第三方包，无需加速器设备。
"""
import os
import unittest

import torch
from torch.serialization import StorageType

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


KNOWN_STORAGE_NAMES = {
    "DoubleStorage": torch.float64,
    "FloatStorage": torch.float32,
    "HalfStorage": torch.float16,
    "LongStorage": torch.int64,
    "IntStorage": torch.int32,
    "ShortStorage": torch.int16,
    "CharStorage": torch.int8,
    "ByteStorage": torch.uint8,
    "BoolStorage": torch.bool,
    "BFloat16Storage": torch.bfloat16,
    "ComplexDoubleStorage": torch.complex128,
    "ComplexFloatStorage": torch.complex64,
}


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestStorageType(TestCase):
    """Test cases for torch.serialization.StorageType."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_known_storage_names_map_to_dtypes(self):
        """Every legacy <type>Storage name maps to its exact torch dtype."""
        for name, expected_dtype in KNOWN_STORAGE_NAMES.items():
            # torch_npu's TestCase.assertEqual rejects the msg= kwarg, so the
            # per-name context is provided via subTest instead.
            with self.subTest(name=name):
                storage_type = StorageType(name)
                self.assertEqual(storage_type.dtype, expected_dtype)

    def test_dtype_property_is_torch_dtype(self):
        """The dtype attribute is a torch.dtype instance."""
        storage_type = StorageType("FloatStorage")
        self.assertIsInstance(storage_type.dtype, torch.dtype)

    def test_string_representation(self):
        """__str__ reports the dtype it was constructed with."""
        storage_type = StorageType("FloatStorage")
        self.assertEqual(str(storage_type), "StorageType(dtype=torch.float32)")
        self.assertEqual(
            str(StorageType("BoolStorage")), "StorageType(dtype=torch.bool)"
        )

    def test_unknown_name_raises_key_error(self):
        """An unrecognized storage name raises KeyError with a clear message."""
        with self.assertRaises(KeyError) as cm:
            StorageType("NotARealStorage")
        self.assertIn("pickle storage type", str(cm.exception))
        self.assertIn("NotARealStorage", str(cm.exception))

    def test_missing_name_raises_type_error(self):
        """The name argument is required by the constructor."""
        with self.assertRaises(TypeError):
            StorageType()

    def test_dtype_identifies_the_underlying_element_size(self):
        """The dtype truly encodes element size, matching a tensor of it."""
        storage_type = StorageType("HalfStorage")
        tensor = torch.zeros(2, dtype=storage_type.dtype)
        self.assertEqual(tensor.element_size(), 2)
        float_storage = StorageType("FloatStorage")
        self.assertNotEqual(
            storage_type.dtype, float_storage.dtype
        )


if __name__ == "__main__":
    run_tests()
