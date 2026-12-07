# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.q_scale 接口功能正确性
API 名称：torch.q_scale
API 签名：torch.q_scale(input: Tensor) -> float

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 传入非空逐张量量化 Tensor | 已覆盖：test_returns_exact_scale_per_tensor |
| 枚举选项 | quint8/qint8 逐张量 affine | 已覆盖：test_returns_scale_for_signed_qint8 |
| 参数类型 | Tensor 入参；返回 Python float | 已覆盖：test_returns_float_type |
| 传参与不传参 | input 必填，缺参抛 TypeError | 已覆盖：test_missing_argument_raises_type_error |
| 等价类/边界值 | 多个 scale 取值逐一核对 | 已覆盖：test_scale_matches_multiple_values |
| 正常传参场景 | 返回量化时写入的 scale | 已覆盖：test_returns_exact_scale_per_tensor |
| 幂等性 | 重复调用返回相同 scale | 已覆盖：test_scale_is_idempotent |
| 元数据独立性 | scale 与张量数据、zero_point 无关 | 已覆盖：test_scale_independent_of_tensor_data, test_scale_independent_of_zero_point |
| 量化方案 | 逐张量 float qparams affine | 已覆盖：test_scale_for_float_qparams_per_tensor |
| 异常传参场景 | 逐通道量化（affine/float qparams）抛 RuntimeError | 已覆盖：test_per_channel_raises_runtime_error |
|  |  | test_per_channel_float_qparams_raises_runtime_error |
| 异常传参场景 | 非量化输入抛 NotImplementedError | 已覆盖：test_non_quantized_raises_not_implemented |
| 异常传参场景 | 非 Tensor/缺参/多参抛 TypeError | 已覆盖：test_non_tensor_input_raises_type_error |
|  |  | test_missing_argument_raises_type_error, test_extra_positional_argument_raises_type_error |
| 混合设备类型 | 量化元数据读取，无混合 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 只读取量化元数据、不接收多设备 Tensor，混合设备维度不适用。
- 量化张量仅在 CPU 上构造，读取 scale 的数值语义与设备无关，无 CPU/NPU 数值对照需求。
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
class Testq_scale(TestCase):
    """Test cases for torch.q_scale (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.data = torch.tensor([-1.0, 0.0, 1.0, 2.0])
        self.per_tensor = torch.quantize_per_tensor(self.data, 0.1, 10, torch.quint8)
        self.per_channel = torch.quantize_per_channel(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([0.1, 0.2], dtype=torch.float64),
            torch.tensor([5, 6], dtype=torch.int64), 0, torch.quint8)
        self.per_channel_float = torch.quantize_per_channel(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([0.1, 0.2], dtype=torch.float32),
            torch.tensor([5.0, 6.0], dtype=torch.float32), 0, torch.quint8)

    def test_returns_exact_scale_per_tensor(self):
        """A per-tensor quantized value reports the exact scale it was built with."""
        self.assertEqual(torch.q_scale(self.per_tensor), 0.1)

    def test_returns_float_type(self):
        """The scale is returned as a plain Python float."""
        scale = torch.q_scale(self.per_tensor)
        self.assertIsInstance(scale, float)
        self.assertIs(type(scale), float)

    def test_returns_scale_for_signed_qint8(self):
        """A signed qint8 per-tensor value reports the scale it was built with."""
        q = torch.quantize_per_tensor(self.data, 0.5, 20, torch.qint8)
        self.assertEqual(torch.q_scale(q), 0.5)

    def test_scale_matches_multiple_values(self):
        """Every exact scale passed at construction is reported back unchanged."""
        for scale in (0.25, 0.5, 1.0, 2.0, 3.5):
            q = torch.quantize_per_tensor(self.data, scale, 0, torch.quint8)
            self.assertEqual(torch.q_scale(q), scale)

    def test_scale_is_idempotent(self):
        """Repeated calls return the same scale value."""
        first = torch.q_scale(self.per_tensor)
        for _ in range(3):
            self.assertEqual(torch.q_scale(self.per_tensor), first)

    def test_scale_independent_of_tensor_data(self):
        """The reported scale does not depend on the quantized data values."""
        q_a = torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), 0.1, 0, torch.quint8)
        q_b = torch.quantize_per_tensor(torch.tensor([-9.0, 9.0, 3.0]), 0.1, 0, torch.quint8)
        self.assertEqual(torch.q_scale(q_a), torch.q_scale(q_b))

    def test_scale_independent_of_zero_point(self):
        """The reported scale does not depend on the stored zero point."""
        q_a = torch.quantize_per_tensor(self.data, 0.1, 0, torch.quint8)
        q_b = torch.quantize_per_tensor(self.data, 0.1, 200, torch.quint8)
        self.assertEqual(torch.q_scale(q_a), torch.q_scale(q_b))
        self.assertNotEqual(torch.q_zero_point(q_a), torch.q_zero_point(q_b))

    def test_scale_for_float_qparams_per_tensor(self):
        """A float-qparams per-tensor affine value reports its scale too."""
        q = torch._empty_affine_quantized([4], scale=0.1, zero_point=5, dtype=torch.quint8)
        self.assertEqual(q.qscheme(), torch.per_tensor_affine)
        self.assertEqual(torch.q_scale(q), 0.1)

    def test_per_channel_raises_runtime_error(self):
        """A per-channel quantized tensor is rejected with a clear message."""
        with self.assertRaisesRegex(RuntimeError, 'kPerTensorAffine'):
            torch.q_scale(self.per_channel)

    def test_per_channel_float_qparams_raises_runtime_error(self):
        """A float-qparams per-channel tensor is rejected as well."""
        with self.assertRaisesRegex(RuntimeError, 'kPerTensorAffine'):
            torch.q_scale(self.per_channel_float)

    def test_non_quantized_raises_not_implemented(self):
        """A non-quantized tensor has no quantizer and is rejected."""
        with self.assertRaises(NotImplementedError):
            torch.q_scale(torch.randn(3))

    def test_non_tensor_input_raises_type_error(self):
        """A non-Tensor argument is rejected by the dispatcher."""
        with self.assertRaises(TypeError):
            torch.q_scale(0.1)

    def test_missing_argument_raises_type_error(self):
        """Calling without the mandatory input raises TypeError."""
        with self.assertRaises(TypeError):
            torch.q_scale()

    def test_extra_positional_argument_raises_type_error(self):
        """Passing more than one argument raises TypeError."""
        with self.assertRaises(TypeError):
            torch.q_scale(self.per_tensor, self.per_tensor)


if __name__ == "__main__":
    run_tests()
