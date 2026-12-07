# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.shape_prop.TensorMetadata.requires_grad 接口功能正确性
API 名称：torch.fx.passes.shape_prop.TensorMetadata.requires_grad
API 签名：TensorMetadata.requires_grad: bool（只读字段）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 只读属性，读取时无调用参数 |
| 等价类/边界值 | 元组往返与只读字段；非连续梯度张量、detach 和转为整型后的图节点 |
| 正常传参场景 | 已覆盖：requires_grad 字段读取、元组往返与替换结果 |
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
                                (3, 1), None, False, {})._replace(requires_grad=False)
        self.assertEqual(record.requires_grad, False)
        updated = record._replace(requires_grad=True)
        self.assertEqual(updated.requires_grad, True)
        self.assertEqual(record.requires_grad, False)

    def test_tuple_roundtrip_preserves_field(self):
        record = TensorMetadata(torch.Size([2, 3]), torch.float32, False,
                                (3, 1), None, False, {})._replace(requires_grad=False)
        updated = record._replace(requires_grad=True)
        self.assertEqual(TensorMetadata(*tuple(updated)).requires_grad, True)

    def test_field_is_read_only(self):
        record = TensorMetadata(torch.Size([]), torch.float32, False, (), None, False, {})
        with self.assertRaises(AttributeError):
            record.requires_grad = False

    def test_noncontiguous_grad_tensor_sets_metadata_flag(self):
        from torch.fx.passes.shape_prop import _extract_tensor_metadata
        value = torch.empty((3, 4), device="meta", requires_grad=True).T
        self.assertTrue(_extract_tensor_metadata(value).requires_grad)

    def test_shape_propagation_clears_gradient_flag_after_detach(self):
        from torch.fx.passes.shape_prop import ShapeProp
        module = torch.fx.symbolic_trace(lambda value: value.detach())
        ShapeProp(module).propagate(torch.ones(2, device="meta", requires_grad=True))
        source, detached, _ = module.graph.nodes
        self.assertTrue(source.meta["tensor_meta"].requires_grad)
        self.assertFalse(detached.meta["tensor_meta"].requires_grad)

    def test_integer_conversion_produces_nondifferentiable_metadata(self):
        from torch.fx.passes.shape_prop import ShapeProp
        module = torch.fx.symbolic_trace(lambda value: value.to(torch.int64))
        ShapeProp(module).propagate(torch.ones(2, device="meta", requires_grad=True))
        source, converted, _ = module.graph.nodes
        self.assertTrue(source.meta["tensor_meta"].requires_grad)
        self.assertFalse(converted.meta["tensor_meta"].requires_grad)


if __name__ == "__main__":
    run_tests()
