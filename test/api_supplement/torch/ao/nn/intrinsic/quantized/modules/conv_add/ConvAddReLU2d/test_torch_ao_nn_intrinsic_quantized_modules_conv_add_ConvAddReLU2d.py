# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d
API 签名：ConvAddReLU2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True,
    padding_mode="zeros", device=None, dtype=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 构造融合模块并校验类型/名称 | 已覆盖：test_construct_returns_expected_type |
| 名称与类型绑定 | 浮点模块类型绑定 | 已覆盖：test_float_module_attribute_is_intrinsic |
| 正常传参场景 | 构造属性、直接构造前向冒烟 | 已覆盖：test_construct_stores_in_out_channels、test_forward_output_is_quantized_quint8 |
| 参数类型 | 构造参数（int/tuple/bool/str/device） | 已覆盖：test_construct_normalizes_kernel_stride_padding |
|  |  | test_construct_accepts_tuple_hyperparameters |
| 参数类型 | bias=False 与 device=str | 已覆盖：test_construct_bias_disabled_yields_none、test_construct_device_kwarg_cpu |
| 可选参数 | 省略默认 vs 显式传入 | 已覆盖：test_construct_sets_default_groups_padding_mode_dilation |
| 等价类/边界值 | 多输入 shape、非法维度 | 已覆盖：test_forward_accepts_multiple_batched_shapes |
|  |  | test_forward_invalid_input_ndim_raises_value_error |
| 枚举选项 | padding_mode 取值 | 已覆盖：test_construct_padding_mode_reflect_accepted |
|  |  | test_construct_rejects_unsupported_padding_mode |
| 参数枚举 | groups 取值 | 已覆盖：test_construct_stores_groups |
| 输出 shape/dtype/device | 前向输出形状/类型/设备 | 已覆盖：test_forward_output_is_quantized_quint8、test_forward_output_device_is_cpu |
| 激活语义 | 融合 ReLU 使输出非负 | 已覆盖：test_forward_fuses_relu_non_negative |
| 异常传参场景 | 错误维度/非量化输入 | 已覆盖：test_forward_invalid_input_ndim_raises_value_error |
|  |  | test_forward_rejects_non_quantized_input |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在空间维度上无法与 kernel 匹配，无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：量化融合模块只在 CPU 量化后端执行，无 NPU/CUDA 数值对照路径，
     故本用例不做 CPU/NPU Golden 对照，仅验证量化后端上的功能语义。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement suite actually runs. On the default
# CI collection path the class-level skipUnless fires first, so no torch_npu
# import or device initialization happens here.
DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

import torch.ao.nn.intrinsic
import torch.ao.nn.intrinsic.quantized
import torch.ao.nn.quantized
import torch.ao.nn.quantized.reference
import torch.ao.quantization
import torch.nn
from torch.ao.nn.intrinsic.quantized.modules.conv_add import ConvAddReLU2d

_ENGINE_CANDIDATES = ("onednn", "fbgemm", "qnnpack")


def _use_quantized_engine(probe=None):
    """Select a CPU quantized engine able to run the target op.

    The quantized intrinsic modules only provide kernels on the CPU quantized
    backend, so there is no NPU/CUDA execution path to compare against.
    """
    supported = torch.backends.quantized.supported_engines
    for name in _ENGINE_CANDIDATES:
        if name not in supported:
            continue
        torch.backends.quantized.engine = name
        if probe is None:
            return name
        try:
            probe()
        except RuntimeError:
            # This engine has no kernel for the target op; try the next one.
            continue
        return name
    raise unittest.SkipTest("No CPU quantized engine can run the target op on this platform")


def _quantize(x, scale=0.05, zero_point=0):
    return torch.quantize_per_tensor(x, scale, zero_point, torch.quint8)


_BAD_SHAPE = (1, 3, 8)
_FORWARD_SHAPES = [(1, 3, 8, 8), (2, 3, 10, 10), (3, 3, 6, 6)]


def _extra_for(shape, out_channels=4, kernel_size=3):
    """Extra tensor shape matching the fused conv output for the given input."""
    side = kernel_size - 1
    return (shape[0], out_channels, shape[2] - side, shape[3] - side)


def _probe():
    return ConvAddReLU2d(3, 4, 3)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestConvaddConvAddReLU2dUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(None)

    def test_construct_returns_expected_type(self):
        module = ConvAddReLU2d(3, 4, 3)
        self.assertIsInstance(module, ConvAddReLU2d)
        self.assertIsInstance(module, torch.ao.nn.quantized.Conv2d)
        self.assertEqual(module._get_name(), "QuantizedConvAddReLU2d")

    def test_float_module_attribute_is_intrinsic(self):
        self.assertIs(ConvAddReLU2d._FLOAT_MODULE, torch.ao.nn.intrinsic.ConvAddReLU2d)

    def test_forward_invalid_input_ndim_raises_value_error(self):
        module = ConvAddReLU2d(3, 4, 3)
        extra = _quantize(torch.randn(1, 4, 6, 6))
        with self.assertRaises(ValueError):
            module(_quantize(torch.randn(*_BAD_SHAPE)), extra)

    def test_construct_stores_in_out_channels(self):
        """Constructor keeps the requested in/out channel counts."""
        module = ConvAddReLU2d(5, 7, 3)
        self.assertEqual(module.in_channels, 5)
        self.assertEqual(module.out_channels, 7)

    def test_construct_normalizes_kernel_stride_padding(self):
        """Scalar kernel/stride/padding are normalized to 2D tuples."""
        module = ConvAddReLU2d(3, 4, 3, stride=2, padding=1)
        self.assertEqual(module.kernel_size, (3, 3))
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))

    def test_construct_sets_default_groups_padding_mode_dilation(self):
        """Omitted groups/padding_mode/dilation fall back to documented defaults."""
        module = ConvAddReLU2d(3, 4, 3)
        self.assertEqual(module.groups, 1)
        self.assertEqual(module.padding_mode, "zeros")
        self.assertEqual(module.dilation, (1, 1))

    def test_construct_accepts_tuple_hyperparameters(self):
        """Per-dimension tuples are stored verbatim without re-shaping."""
        module = ConvAddReLU2d(3, 4, (3, 3), stride=(2, 2), padding=(1, 1), dilation=(2, 2))
        self.assertEqual(module.kernel_size, (3, 3))
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))
        self.assertEqual(module.dilation, (2, 2))

    def test_construct_bias_disabled_yields_none(self):
        """Passing bias=False leaves the fused module without a bias tensor."""
        module = ConvAddReLU2d(3, 4, 3, bias=False)
        self.assertIsNone(module.bias())

    def test_construct_device_kwarg_cpu(self):
        """The device kwarg places the packed bias on the given device."""
        module = ConvAddReLU2d(3, 4, 3, device="cpu")
        self.assertEqual(module.bias().device.type, "cpu")

    def test_construct_padding_mode_reflect_accepted(self):
        """A non-zero padding_mode is accepted and stored on the module."""
        module = ConvAddReLU2d(3, 4, 3, padding=1, padding_mode="reflect")
        self.assertEqual(module.padding_mode, "reflect")

    def test_construct_rejects_unsupported_padding_mode(self):
        """Replicate/circular padding have no quantized kernel and must fail."""
        with self.assertRaises(ValueError):
            ConvAddReLU2d(3, 4, 3, padding=1, padding_mode="replicate")

    def test_construct_stores_groups(self):
        """A grouped fused convolution keeps the requested groups count."""
        module = ConvAddReLU2d(4, 4, 3, groups=2)
        self.assertEqual(module.groups, 2)

    def test_forward_output_is_quantized_quint8(self):
        """A directly constructed module runs forward and emits quint8 output."""
        module = ConvAddReLU2d(3, 4, 3)
        out = module(_quantize(torch.randn(1, 3, 8, 8)), _quantize(torch.randn(1, 4, 6, 6)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertTrue(out.is_quantized)

    def test_forward_output_device_is_cpu(self):
        """Quantized kernels run on CPU, so the output device is cpu."""
        module = ConvAddReLU2d(3, 4, 3)
        out = module(_quantize(torch.randn(1, 3, 8, 8)), _quantize(torch.randn(1, 4, 6, 6)))
        self.assertEqual(out.device.type, "cpu")

    def test_forward_accepts_multiple_batched_shapes(self):
        """Forward preserves each batched/odd input shape (kernel 3, no padding)."""
        module = ConvAddReLU2d(3, 4, 3)
        for shape in list(_FORWARD_SHAPES):
            out = module(_quantize(torch.randn(*shape)), _quantize(torch.randn(*_extra_for(shape))))
            self.assertEqual(tuple(out.shape), _extra_for(shape), f"shape mismatch for {shape}")

    def test_forward_fuses_relu_non_negative(self):
        """The fused ReLU clamps the dequantized output to the non-negative range."""
        module = ConvAddReLU2d(3, 4, 3)
        out = module(_quantize(torch.randn(1, 3, 8, 8)), _quantize(torch.randn(1, 4, 6, 6))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_forward_rejects_non_quantized_input(self):
        """A float (non-quantized) input has no matching kernel and must fail."""
        module = ConvAddReLU2d(3, 4, 3)
        with self.assertRaises((RuntimeError, NotImplementedError)):
            module(torch.randn(1, 3, 8, 8), _quantize(torch.randn(1, 4, 6, 6)))


if __name__ == "__main__":
    run_tests()
