# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.meta_tracer.torch_nn_relu_override 接口功能正确性
API 名称：torch.fx.experimental.meta_tracer.torch_nn_relu_override
API 签名：torch_nn_relu_override(self, x) -> torch.Tensor

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：零尺寸和非空输入。 |
| 枚举选项 | 不适用：无枚举参数。 |
| 参数类型 | 已覆盖：有效的 meta Tensor。 |
| 传参与不传参 | 已覆盖：使用适用的输入参数。 |
| 等价类/边界值 | 已覆盖：零尺寸、非连续布局和带梯度标记的输入。 |
| 正常传参场景 | 已覆盖：输出形状、dtype、设备及梯度标记与算子一致。 |
| 异常传参场景 | 未覆盖：本文件验证有效分析输入。 |
| 混合设备类型 | 不适用：单个 meta Tensor 输入。 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：参考对应算子在 meta 输入上的输出元数据。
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

from torch.fx.experimental.meta_tracer import torch_nn_relu_override


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _assert_metadata(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, expected.device)
        self.assertEqual(actual.requires_grad, expected.requires_grad)

    def test_dense_floating_point_input_matches_operator_metadata(self):
        value = torch.empty(2, 3, dtype=torch.float16, device="meta")
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))

    def test_zero_size_batch_matches_operator_metadata(self):
        value = torch.empty(0, 3, device="meta")
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))

    def test_transposed_input_matches_operator_metadata(self):
        value = torch.empty(3, 2, device="meta").transpose(0, 1)
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))

    def test_channels_last_input_matches_operator_metadata(self):
        value = torch.empty((2, 3, 4, 5), device="meta", memory_format=torch.channels_last)
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))

    def test_non_leaf_input_requiring_grad_matches_operator_metadata(self):
        value = torch.empty((2, 3, 4), dtype=torch.float64, device="meta", requires_grad=True) + 1
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))

    def test_scalar_input_matches_operator_metadata(self):
        value = torch.empty((), device="meta")
        module = torch.nn.ReLU()
        self._assert_metadata(torch_nn_relu_override(module, value), module(value))


if __name__ == "__main__":
    run_tests()
