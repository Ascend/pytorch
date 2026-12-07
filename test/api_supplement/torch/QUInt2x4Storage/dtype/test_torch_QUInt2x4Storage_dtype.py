# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.QUInt2x4Storage.dtype 接口功能正确性
API 名称：torch.QUInt2x4Storage.dtype
API 签名：QUInt2x4Storage.dtype -> torch.dtype（类属性，无入参）

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 类属性，无输入参数 | 未覆盖（属性无入参） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 属性值类型为 torch.dtype | 已覆盖：test_dtype_is_torch_dtype_instance |
| 传参与不传参 | 无参数 | 未覆盖（无参数） |
| 正常传参场景 | 类属性值等于并恒等于 torch.quint2x4 | 已覆盖：test_class_dtype_value, test_class_dtype_identity |
| 等价类/边界值 | 默认/size/list 构造实例 dtype | 已覆盖：test_default_constructed_instance_dtype |
|  |  | test_size_constructed_instance_dtype, test_list_constructed_instance_dtype |
| 等价类/边界值 | size=0 零长度实例、element_size 与 itemsize 一致 | 已覆盖：test_zero_length_instance_dtype |
|  |  | test_element_size_matches_dtype_itemsize |
| 幂等性 | 重复读取返回同一 dtype 对象 | 已覆盖：test_dtype_access_is_stable |
| 显示形态 | dtype 的 str/repr 稳定 | 已覆盖：test_dtype_str_and_repr |
| 区别性 | 与其他量化/标准 dtype 互异 | 已覆盖：test_dtype_is_distinct_from_other_quantized_dtypes |
|  |  | test_dtype_is_distinct_from_standard_dtypes |
| 结构契约 | 为 TypedStorage 子类；量化张量存储 dtype 一致 | 已覆盖：test_storage_class_is_typed_storage_subclass |
|  |  | test_quantized_tensor_storage_reports_same_dtype |
| 异常传参场景 | 属性访问无入参，无稳定异常路径 | 未覆盖（见下） |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- QUInt2x4Storage.dtype 为类属性（纯框架状态，A 类），无入参与设备执行路径，不做 CPU/NPU 数值对照。
- 异常传参/混合设备：属性访问无入参、不接收 Tensor，相关维度不适用。
- 量化 dtype（torch.quint2x4）不支持普通 strided 张量构造，实例侧通过 TypedStorage 构造与量化张量存储验证。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestQUInt2x4Storagedtype(TestCase):
    """Test cases for torch.QUInt2x4Storage.dtype (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.storage_cls = torch.QUInt2x4Storage

    def test_class_dtype_value(self):
        """The storage class exposes its documented dtype."""
        self.assertEqual(self.storage_cls.dtype, torch.quint2x4)

    def test_class_dtype_identity(self):
        """The dtype attribute is the very same object as torch.quint2x4."""
        self.assertIs(self.storage_cls.dtype, torch.quint2x4)

    def test_dtype_is_torch_dtype_instance(self):
        """The attribute is a torch.dtype instance and nothing else."""
        self.assertIsInstance(self.storage_cls.dtype, torch.dtype)
        self.assertIs(type(self.storage_cls.dtype), torch.dtype)

    def test_dtype_str_and_repr(self):
        """The string/repr form is stable and matches torch.quint2x4."""
        self.assertEqual(str(self.storage_cls.dtype), 'torch.quint2x4')
        self.assertEqual(repr(self.storage_cls.dtype), 'torch.quint2x4')

    def test_dtype_access_is_stable(self):
        """Repeated attribute reads return the identical dtype object."""
        self.assertIs(self.storage_cls.dtype, self.storage_cls.dtype)

    def test_default_constructed_instance_dtype(self):
        """A default-constructed storage reports the class dtype."""
        instance = self.storage_cls()
        self.assertEqual(instance.dtype, torch.quint2x4)
        self.assertIs(instance.dtype, self.storage_cls.dtype)

    def test_size_constructed_instance_dtype(self):
        """A size-constructed storage reports the class dtype."""
        instance = self.storage_cls(4)
        self.assertEqual(instance.dtype, torch.quint2x4)
        self.assertEqual(instance.size(), 4)

    def test_list_constructed_instance_dtype(self):
        """A list-initialised storage reports the class dtype."""
        instance = self.storage_cls([0, 1, 2])
        self.assertEqual(instance.dtype, torch.quint2x4)
        self.assertEqual(instance.size(), 3)

    def test_zero_length_instance_dtype(self):
        """A zero-length storage still reports the class dtype."""
        instance = self.storage_cls(0)
        self.assertEqual(instance.dtype, torch.quint2x4)
        self.assertEqual(instance.size(), 0)

    def test_element_size_matches_dtype_itemsize(self):
        """The instance element size equals the dtype itemsize (1 byte)."""
        self.assertEqual(self.storage_cls.dtype.itemsize, 1)
        self.assertEqual(self.storage_cls(1).element_size(), self.storage_cls.dtype.itemsize)

    def test_dtype_is_distinct_from_other_quantized_dtypes(self):
        """The quint2x4 storage dtype is distinct from the other quantized dtypes."""
        for other in (torch.qint8, torch.quint8, torch.qint32, torch.quint4x2):
            self.assertNotEqual(self.storage_cls.dtype, other)
            self.assertIsNot(self.storage_cls.dtype, other)

    def test_dtype_is_distinct_from_standard_dtypes(self):
        """The quint2x4 storage dtype is distinct from standard tensor dtypes."""
        for other in (torch.float32, torch.float16, torch.bfloat16, torch.int8,
                      torch.int32, torch.int64, torch.uint8, torch.bool):
            self.assertNotEqual(self.storage_cls.dtype, other)

    def test_storage_class_is_typed_storage_subclass(self):
        """The legacy storage class is a TypedStorage subclass."""
        self.assertTrue(issubclass(self.storage_cls, torch.storage.TypedStorage))

    def test_quantized_tensor_storage_reports_same_dtype(self):
        """A quint2x4 quantized tensor's storage carries the same dtype."""
        quantized = torch.quantize_per_tensor(
            torch.tensor([-1.0, 0.0, 1.0]), 0.1, 5, torch.quint2x4)
        self.assertEqual(quantized.dtype, torch.quint2x4)
        self.assertEqual(quantized.storage().dtype, self.storage_cls.dtype)


if __name__ == "__main__":
    run_tests()
