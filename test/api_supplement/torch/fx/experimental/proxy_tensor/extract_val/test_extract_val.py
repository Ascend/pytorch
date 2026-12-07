# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.extract_val 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.extract_val
API 签名：extract_val(val, include_real=False) -> _ExtractValType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | include_real 省略、启用与关闭时检查顶层 FakeTensor 快照 |
| 等价类/边界值 | 已覆盖：真实元数据张量及空容器；真实设备的非连续元数据；符号标量身份；稀疏输入边界 |
| 正常传参场景 | 已覆盖：嵌套容器递归与 fake 张量快照 |
| 异常传参场景 | 未覆盖：无稳定异常契约 |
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

from torch.fx.experimental import proxy_tensor as pt
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_fake_and_scalar_values_keep_structure_and_snapshot(self):
        mode = FakeTensorMode()
        with mode:
            value = torch.empty(2, 3, requires_grad=True)
        result = pt.extract_val({"tensor": value, "other": [True, 3, (2.5, None)]})
        self.assertIsNot(result["tensor"], value)
        self.assertTrue(is_fake(result["tensor"]))
        self.assertEqual(result["tensor"].shape, (2, 3))
        self.assertFalse(result["tensor"].requires_grad)
        self.assertEqual(result["other"], [True, 3, (2.5, None)])

    def test_real_backing_can_be_included_for_a_top_level_fake(self):
        from torch._functorch import config

        real = torch.arange(6, device=self.device, dtype=torch.float32).reshape(2, 3)
        with config.patch(fake_tensor_propagate_real_tensors=True):
            fake = FakeTensorMode().from_tensor(real)
            self.assertIsNotNone(fake.real_tensor)
            result = pt.extract_val(fake, include_real=True)
            self.assertIsNot(result, fake)
            torch.testing.assert_close(result.real_tensor, real)

    def test_real_backing_is_omitted_for_a_top_level_fake(self):
        from torch._functorch import config

        real = torch.arange(6, device=self.device, dtype=torch.float32).reshape(2, 3)
        with config.patch(fake_tensor_propagate_real_tensors=True):
            fake = FakeTensorMode().from_tensor(real)
            self.assertIsNotNone(fake.real_tensor)
            result = pt.extract_val(fake, include_real=False)
            self.assertIsNot(result, fake)
            self.assertIsNone(result.real_tensor)

    def test_strided_meta_tensor_is_converted_to_fake_metadata(self):
        value = torch.empty_strided((2, 3), (1, 2), device="meta", dtype=torch.float16)
        result = pt.extract_val(value)
        self.assertTrue(is_fake(result))
        self.assertEqual(result.shape, value.shape)
        self.assertEqual(result.stride(), value.stride())
        self.assertEqual(result.dtype, value.dtype)

    def test_empty_containers_remain_empty(self):
        self.assertEqual(pt.extract_val(([], {}, None)), ([], {}, None))

    def test_real_device_tensor_is_replaced_by_fake_metadata_on_the_same_device(self):
        value = torch.arange(6, device=self.device, dtype=torch.float32).reshape(2, 3).transpose(0, 1)
        result = pt.extract_val(value)
        self.assertTrue(is_fake(result))
        self.assertEqual(result.device, value.device)
        self.assertEqual(result.shape, (3, 2))
        self.assertEqual(result.stride(), (1, 3))

    def test_symbolic_scalar_is_returned_without_guarding(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        value = env.create_unbacked_symint()
        self.assertIs(pt.extract_val(value), value)
        self.assertEqual(env.guards, [])

    def test_sparse_tensor_has_no_dense_metadata_snapshot(self):
        value = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.int64), [], (2, 3))
        self.assertIsNone(pt.extract_val(value))


if __name__ == "__main__":
    run_tests()
