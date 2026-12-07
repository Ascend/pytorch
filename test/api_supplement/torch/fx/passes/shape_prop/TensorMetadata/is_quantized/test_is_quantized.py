# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.shape_prop.TensorMetadata.is_quantized 接口功能正确性
API 名称：torch.fx.passes.shape_prop.TensorMetadata.is_quantized
API 签名：TensorMetadata.is_quantized: bool（只读字段）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 只读属性，读取时无调用参数 |
| 等价类/边界值 | 已覆盖：字段只读和其他字段保持；实际量化元数据生产者；逐张量/逐通道量化和非量化对照 |
| 正常传参场景 | 已覆盖：is_quantized 字段读取、元组往返与替换结果 |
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

    def test_field_replacement_does_not_change_the_original(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False,
                                (3, 1), None, False, {})._replace(is_quantized=False)
        self.assertEqual(record.is_quantized, False)
        updated = record._replace(is_quantized=True)
        self.assertEqual(updated.is_quantized, True)
        self.assertEqual(record.is_quantized, False)

    def test_tuple_roundtrip_preserves_field(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False,
                                (3, 1), None, False, {})._replace(is_quantized=False)
        updated = record._replace(is_quantized=True)
        self.assertEqual(TensorMetadata(*tuple(updated)).is_quantized, True)

    def test_field_is_read_only(self):
        record = TensorMetadata(torch.Size([]), torch.float32, False, (), None, False, {})
        with self.assertRaises(AttributeError):
            record.is_quantized = False

    def test_per_tensor_quantization_producer_sets_quantized_flag(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), scale=0.25, zero_point=3, dtype=torch.qint8)
        record = _extract_tensor_metadata(value)
        self.assertIs(record.is_quantized, True)
        self.assertEqual(record.dtype, torch.qint8)
        self.assertEqual(record.qparams["scale"], 0.25)

    def test_per_channel_quantization_producer_sets_quantized_flag(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.quantize_per_channel(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            scales=torch.tensor([0.25, 0.5]), zero_points=torch.tensor([0, 1]), axis=0, dtype=torch.qint8,
        )
        record = _extract_tensor_metadata(value)
        self.assertIs(record.is_quantized, True)
        self.assertEqual(record.qparams["axis"], 0)
        self.assertEqual(record.shape, torch.Size([2, 2]))

    def test_empty_abstract_tensor_producer_has_no_quantization_parameters(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((0, 3), dtype=torch.float32, device="meta")
        record = _extract_tensor_metadata(value)
        self.assertIs(record.is_quantized, False)
        self.assertEqual(record.qparams, {})
        self.assertEqual(record.shape, torch.Size([0, 3]))


if __name__ == "__main__":
    run_tests()
