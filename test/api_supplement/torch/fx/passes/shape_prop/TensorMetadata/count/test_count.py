# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.shape_prop.TensorMetadata.count 接口功能正确性
API 名称：torch.fx.passes.shape_prop.TensorMetadata.count
API 签名：TensorMetadata.count(self, value, /)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景的空形状、空步长或空量化字典 |
| 枚举选项 | 已覆盖：相关场景中的 float32/int64 或连续/通道后置/未指定内存格式 |
| 参数类型 | 已覆盖：torch.Size、dtype、布尔值、stride 元组和量化参数字典 |
| 传参与不传参 | value 为必传参数 |
| 等价类/边界值 | 已覆盖：不存在的值和空形状记录；相同形状与步长的重复值；可变字典值；位置参数调用协议 |
| 正常传参场景 | 已覆盖：重复布尔字段和唯一 dtype 的出现次数 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.passes.shape_prop import TensorMetadata


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_repeated_equal_fields_are_all_counted(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False, (3, 1), None, False, {})
        self.assertEqual(record.count(False), 2)

    def test_none_matches_only_the_optional_field(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False, (3, 1), None, False, {})
        self.assertEqual(record.count(None), 1)

    def test_stored_dtype_has_one_match(self):
        record = TensorMetadata(torch.Size([]), torch.int64, True, (), None, False, {})
        self.assertEqual(record.count(torch.int64), 1)

    def test_absent_dtype_has_zero_matches(self):
        record = TensorMetadata(torch.Size([]), torch.int64, True, (), None, False, {})
        self.assertEqual(record.count(torch.float32), 0)

    def test_equal_shape_and_stride_values_are_both_counted(self):
        from torch.fx.passes.shape_prop import TensorMetadata
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, True, (2, 3), None, False, {})
        self.assertEqual(record.count((2, 3)), 2)
        self.assertEqual(record.count(torch.Size([2, 3])), 2)

    def test_mapping_field_is_counted_by_equality_without_hashing(self):
        from torch.fx.passes.shape_prop import TensorMetadata
        record = TensorMetadata(torch.Size([2]), torch.float32, True, (1,), None, False, {"scale": 0.5})
        self.assertEqual(record.count({"scale": 0.5}), 1)
        self.assertEqual(record.count({"scale": 1.0}), 0)

    def test_rejects_an_omitted_search_value(self):
        from torch.fx.passes.shape_prop import TensorMetadata
        record = TensorMetadata(torch.Size([]), torch.int64, False, (), None, False, {})
        with self.assertRaises(TypeError):
            record.count()


if __name__ == "__main__":
    run_tests()
