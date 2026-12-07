# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.shape_prop.TensorMetadata.qparams 接口功能正确性
API 名称：torch.fx.passes.shape_prop.TensorMetadata.qparams
API 签名：TensorMetadata.qparams: dict[str, typing.Any]（只读字段）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 只读属性，读取时无调用参数 |
| 等价类/边界值 | 已覆盖：只读字段绑定与可变字典引用；真实逐张量量化参数；逐通道参数和轴；不同记录的字典隔离 |
| 正常传参场景 | 已覆盖：空字典和 per-tensor 量化参数值 |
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

    def test_empty_and_per_tensor_quantization_parameters(self):
        empty = TensorMetadata(torch.Size([2]), torch.float32, False, (1,), None, False, {})
        self.assertEqual(empty.qparams, {})
        parameters = {"qscheme": torch.per_tensor_affine, "scale": 0.25, "zero_point": 3}
        quantized = empty._replace(dtype=torch.quint8, is_quantized=True, qparams=parameters)
        self.assertEqual(quantized.qparams, parameters)
        self.assertEqual(quantized.qparams["scale"], 0.25)
        self.assertEqual(quantized.qparams["zero_point"], 3)
        self.assertEqual(empty.qparams, {})

    def test_mutations_of_shared_parameter_dictionary_are_visible(self):
        parameters = {"scale": 0.5}
        record = TensorMetadata(torch.Size([1]), torch.quint8, False, (1,), None, True, parameters)
        parameters["zero_point"] = 7
        self.assertEqual(record.qparams, {"scale": 0.5, "zero_point": 7})

    def test_field_cannot_be_reassigned(self):
        parameters = {"scale": 0.5}
        record = TensorMetadata(torch.Size([1]), torch.quint8, False, (1,), None, True, parameters)
        with self.assertRaises(AttributeError):
            record.qparams = {}

    def test_per_tensor_producer_records_scale_zero_point_and_scheme(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.quantize_per_tensor(torch.tensor([-1.0, 2.0]), scale=0.125, zero_point=7, dtype=torch.quint8)
        record = _extract_tensor_metadata(value)
        self.assertEqual(record.qparams, {"qscheme": torch.per_tensor_affine, "scale": 0.125, "zero_point": 7})

    def test_per_channel_producer_records_each_channel_scale_and_axis(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        scales = torch.tensor([0.25, 0.5], dtype=torch.float64)
        zero_points = torch.tensor([0, 3], dtype=torch.int64)
        value = torch.quantize_per_channel(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]), scales, zero_points, axis=0, dtype=torch.qint8,
        )
        record = _extract_tensor_metadata(value)
        self.assertEqual(record.qparams["qscheme"], torch.per_channel_affine)
        self.assertEqual(record.qparams["axis"], 0)
        self.assertEqual(record.qparams["scale"], [0.25, 0.5])
        self.assertEqual(record.qparams["zero_point"], [0, 3])

    def test_unquantized_producer_allocates_independent_parameter_dictionaries(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((2, 3), device="meta")
        left = _extract_tensor_metadata(value)
        right = _extract_tensor_metadata(value)
        self.assertEqual(left.qparams, {})
        self.assertEqual(right.qparams, {})
        self.assertIsNot(left.qparams, right.qparams)
        left.qparams["local_marker"] = 1
        self.assertEqual(right.qparams, {})


if __name__ == "__main__":
    run_tests()
