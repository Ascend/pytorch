# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.q_per_channel_axis 接口功能正确性
API 名称：torch.q_per_channel_axis
API 签名：torch.q_per_channel_axis(input: Tensor) -> int

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 传入非空逐通道量化 Tensor | 已覆盖：test_axis_zero_for_quint8 |
| 枚举选项 | axis 取值 0/1/2（含 3D） | 已覆盖：test_axis_zero_for_quint8, test_axis_one_for_quint8, test_axis_two_for_3d |
| 参数类型 | Tensor 入参；返回 Python int | 已覆盖：test_returns_python_int |
| 传参与不传参 | input 必填，缺参抛 TypeError | 已覆盖：test_missing_argument_raises_type_error |
| 等价类/边界值 | 逐通道 affine quint8/qint8 | 已覆盖：test_axis_for_signed_qint8 |
| 等价类/边界值 | float qparams 逐通道量化 | 已覆盖：test_axis_for_float_qparams_per_channel |
| 等价类/边界值 | 同一 axis 不同量化 dtype | 已覆盖：test_axis_independent_of_quantized_dtype |
| 正常传参场景 | 返回量化时指定的 axis | 已覆盖：test_axis_zero_for_quint8, test_axis_one_for_quint8, test_axis_two_for_3d |
| 幂等性 | 重复调用返回相同 axis | 已覆盖：test_axis_is_idempotent |
| 元数据独立性 | axis 与 scale 值无关；与逐通道 scale 长度一致 | 已覆盖：test_axis_independent_of_scale_values |
|  |  | test_axis_consistent_with_scales_length |
| 值域边界 | 返回 axis 落在 [0, ndim) | 已覆盖：test_reported_axis_within_tensor_dims |
| 异常传参场景 | 逐张量量化抛 RuntimeError | 已覆盖：test_per_tensor_raises_runtime_error |
| 异常传参场景 | 非量化输入抛 NotImplementedError | 已覆盖：test_non_quantized_raises_not_implemented |
| 异常传参场景 | 非 Tensor/缺参抛 TypeError | 已覆盖：test_non_tensor_input_raises_type_error |
|  |  | test_missing_argument_raises_type_error |
| 混合设备类型 | 量化元数据读取，无混合 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 只读取量化元数据、不接收多设备 Tensor，混合设备维度不适用。
- 量化张量仅在 CPU 上构造，读取 axis 的值语义与设备无关，无 CPU/NPU 数值对照需求。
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
class Testq_per_channel_axis(TestCase):
    """Test cases for torch.q_per_channel_axis (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.base2d = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self.base3d = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        self.per_tensor = torch.quantize_per_tensor(
            torch.tensor([-1.0, 0.0, 1.0, 2.0]), 0.1, 10, torch.quint8)

    def _per_channel(self, base, axis, dtype=torch.quint8):
        """Build a standard affine per-channel quantized tensor along axis."""
        length = base.size(axis)
        scales = (torch.arange(length, dtype=torch.float64) + 1.0) * 0.1
        zero_points = torch.arange(length, dtype=torch.int64) + 1
        return torch.quantize_per_channel(base, scales, zero_points, axis, dtype)

    def test_axis_zero_for_quint8(self):
        """Quantizing along axis 0 reports axis 0."""
        q = self._per_channel(self.base2d, 0)
        self.assertEqual(torch.q_per_channel_axis(q), 0)

    def test_axis_one_for_quint8(self):
        """Quantizing along axis 1 reports axis 1."""
        q = self._per_channel(self.base2d, 1)
        self.assertEqual(torch.q_per_channel_axis(q), 1)

    def test_axis_two_for_3d(self):
        """A 3D tensor quantized along axis 2 reports axis 2."""
        q = self._per_channel(self.base3d, 2)
        self.assertEqual(torch.q_per_channel_axis(q), 2)

    def test_axis_for_signed_qint8(self):
        """A signed qint8 per-channel tensor reports its axis too."""
        q = self._per_channel(self.base2d, 1, dtype=torch.qint8)
        self.assertEqual(torch.q_per_channel_axis(q), 1)

    def test_axis_for_float_qparams_per_channel(self):
        """A float-qparams per-channel tensor reports its axis too."""
        scales = torch.tensor([0.1, 0.2], dtype=torch.float32)
        zero_points = torch.tensor([5.0, 6.0], dtype=torch.float32)
        q = torch.quantize_per_channel(
            self.base2d, scales, zero_points, 0, torch.quint8)
        self.assertEqual(q.qscheme(), torch.per_channel_affine_float_qparams)
        self.assertEqual(torch.q_per_channel_axis(q), 0)

    def test_returns_python_int(self):
        """The axis is returned as a plain Python int."""
        q = self._per_channel(self.base2d, 1)
        axis = torch.q_per_channel_axis(q)
        self.assertIsInstance(axis, int)
        self.assertIs(type(axis), int)

    def test_axis_is_idempotent(self):
        """Repeated calls return the same axis value."""
        q = self._per_channel(self.base3d, 1)
        first = torch.q_per_channel_axis(q)
        for _ in range(3):
            self.assertEqual(torch.q_per_channel_axis(q), first)

    def test_axis_independent_of_scale_values(self):
        """The reported axis does not depend on the stored scale values."""
        zero_points = torch.tensor([1, 2], dtype=torch.int64)
        q_a = torch.quantize_per_channel(
            self.base2d, torch.tensor([0.1, 0.2], dtype=torch.float64), zero_points, 0, torch.quint8)
        q_b = torch.quantize_per_channel(
            self.base2d, torch.tensor([12.5, 42.0], dtype=torch.float64), zero_points, 0, torch.quint8)
        self.assertEqual(
            torch.q_per_channel_axis(q_a), torch.q_per_channel_axis(q_b))

    def test_axis_independent_of_quantized_dtype(self):
        """The same axis is reported for quint8 and qint8 inputs."""
        q_u = self._per_channel(self.base2d, 1, dtype=torch.quint8)
        q_s = self._per_channel(self.base2d, 1, dtype=torch.qint8)
        self.assertEqual(torch.q_per_channel_axis(q_u), torch.q_per_channel_axis(q_s))

    def test_axis_consistent_with_scales_length(self):
        """The per-channel scales length matches the tensor size along the axis."""
        for axis in (0, 1):
            q = self._per_channel(self.base2d, axis)
            reported = torch.q_per_channel_axis(q)
            self.assertEqual(reported, axis)
            self.assertEqual(len(torch.q_per_channel_scales(q)), q.size(reported))

    def test_reported_axis_within_tensor_dims(self):
        """Every valid axis is reported within the tensor's dim range."""
        for axis in range(self.base3d.dim()):
            q = self._per_channel(self.base3d, axis)
            reported = torch.q_per_channel_axis(q)
            self.assertEqual(reported, axis)
            self.assertTrue(0 <= reported < self.base3d.dim())

    def test_per_tensor_raises_runtime_error(self):
        """A per-tensor quantized tensor is rejected with a clear message."""
        with self.assertRaisesRegex(RuntimeError, 'kPerChannelAffine'):
            torch.q_per_channel_axis(self.per_tensor)

    def test_non_quantized_raises_not_implemented(self):
        """A non-quantized tensor has no quantizer and is rejected."""
        with self.assertRaises(NotImplementedError):
            torch.q_per_channel_axis(torch.randn(3))

    def test_non_tensor_input_raises_type_error(self):
        """A non-Tensor argument is rejected by the dispatcher."""
        with self.assertRaises(TypeError):
            torch.q_per_channel_axis(3)

    def test_missing_argument_raises_type_error(self):
        """Calling without the mandatory input raises TypeError."""
        with self.assertRaises(TypeError):
            torch.q_per_channel_axis()


if __name__ == "__main__":
    run_tests()
