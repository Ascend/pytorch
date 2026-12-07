# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.shape_prop.TensorMetadata.stride 接口功能正确性
API 名称：torch.fx.passes.shape_prop.TensorMetadata.stride
API 签名：TensorMetadata.stride: tuple[int, ...]（只读字段）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 只读属性，读取时无调用参数 |
| 等价类/边界值 | 已覆盖：字段只读和其他字段保持；真实元数据生产者；转置布局、channels-last和整数标量 |
| 正常传参场景 | 已覆盖：stride 字段读取、元组往返与替换结果 |
| 异常传参场景 | 已覆盖：AttributeError；各异常的触发条件见测试方法 |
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

    def test_replaced_record_round_trips_through_tuple(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False,
                                (3, 1), None, False, {})._replace(stride=(3, 1))
        updated = record._replace(stride=(1, 2))
        self.assertEqual(updated.stride, (1, 2))
        self.assertEqual(record.stride, (3, 1))
        self.assertEqual(TensorMetadata(*tuple(updated)).stride, (1, 2))

    def test_replacing_stride_preserves_other_fields(self):
        record = TensorMetadata(torch.Size([]), torch.float32, False, (), None, False, {})
        before = record._asdict()
        changed = record._replace(stride=())
        self.assertEqual(changed.stride, ())
        for name, value in before.items():
            if name != "stride":
                self.assertEqual(getattr(changed, name), value)

    def test_field_is_read_only(self):
        record = TensorMetadata(torch.Size([]), torch.float32, False, (), None, False, {})
        with self.assertRaises(AttributeError):
            record.stride = ()

    def test_transposed_tensor_producer_preserves_stride_metadata(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((3, 4), dtype=torch.float64, device="meta", requires_grad=True).transpose(0, 1)
        record = _extract_tensor_metadata(value)

        self.assertEqual(record.stride, (1, 4))
        self.assertEqual(value.shape, torch.Size([4, 3]))
        self.assertEqual(value.dtype, torch.float64)

    def test_channels_last_tensor_producer_preserves_stride_metadata(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((2, 3, 4, 5), dtype=torch.float16, device="meta", memory_format=torch.channels_last)
        record = _extract_tensor_metadata(value)

        self.assertEqual(record.stride, (60, 1, 15, 3))
        self.assertEqual(value.shape, torch.Size([2, 3, 4, 5]))
        self.assertEqual(value.dtype, torch.float16)

    def test_integer_scalar_producer_preserves_stride_metadata(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((), dtype=torch.int64, device="meta")
        record = _extract_tensor_metadata(value)

        self.assertEqual(record.stride, ())
        self.assertEqual(value.shape, torch.Size([]))
        self.assertEqual(value.dtype, torch.int64)


if __name__ == "__main__":
    run_tests()
