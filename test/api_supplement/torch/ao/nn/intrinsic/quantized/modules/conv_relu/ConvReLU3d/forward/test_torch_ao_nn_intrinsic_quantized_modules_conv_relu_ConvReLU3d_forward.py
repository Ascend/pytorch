# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.conv_relu.ConvReLU3d.forward 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.conv_relu.ConvReLU3d.forward
API 签名：ConvReLU3d.forward(self, input)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 融合 Conv+ReLU 前向，输出量化张量 | 已覆盖：test_forward_output_shape_and_dtype |
| 正常传参场景 | 量化张量输入，形状/dtype/device 正确 | 已覆盖：test_forward_output_shape_and_dtype、test_forward_output_device_is_cpu |
| 多输入 shape | batched/odd spatial（含最小与较大尺寸） | 已覆盖：test_forward_accepts_varied_spatial_input |
|  |  | test_forward_preserves_batched_and_odd_shapes |
| 卷积参数 | stride/padding/dilation 影响输出形状 | 已覆盖：test_forward_applies_stride_and_padding、test_forward_applies_dilation |
| 数值契约 | 与浮点 Conv+ReLU 参考路径逐元素一致 | 已覆盖：test_forward_matches_float_conv_relu_golden |
| 融合 ReLU 契约 | 负值被截断到 zero_point | 已覆盖：test_forward_fuses_relu_non_negative |
| 量化参数 | 输出 scale/zero_point 取自模块缓冲 | 已覆盖：test_forward_output_uses_module_scale_and_zero_point |
| 异常传参场景 | 维度不足 / 非量化输入 | 已覆盖：test_forward_invalid_ndim_raises_value_error、test_forward_rejects_non_quantized_input |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在空间维度上无法与 kernel 匹配，无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：量化融合模块只在 CPU 量化后端执行，无 NPU/CUDA 数值对照路径，
     故本用例不做 CPU/NPU Golden 对照；数值契约以同设备上的浮点 Conv+ReLU 参考路径为基准。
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
import torch.nn.functional
from torch.ao.nn.intrinsic.quantized.modules.conv_relu import ConvReLU3d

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


_SHAPE = (1, 3, 4, 4, 4)
_EXPECTED_OUT = (1, 4, 2, 2, 2)
_BAD_SHAPE = (1, 3, 4, 4)
_ALT_SHAPES = [(2, 3, 5, 5, 5), (1, 3, 6, 6, 6), (1, 3, 7, 7, 7)]


def _build_quantized(in_channels=3, out_channels=4, kernel_size=3, shape=_SHAPE, **conv_kwargs):
    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(in_channels, out_channels, kernel_size, **conv_kwargs)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            return self.relu(self.conv(x))

    net = _Net().eval()
    net.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    torch.ao.quantization.fuse_modules(net, [["conv", "relu"]], inplace=True)
    prepared = torch.ao.quantization.prepare(net)
    prepared(torch.randn(*shape))
    converted = torch.ao.quantization.convert(prepared)
    return converted.conv


def _float_conv3d_relu_golden(module, q_input):
    """Reference fused result: float Conv3d+ReLU on the dequantized input, requantized."""
    x = q_input.dequantize()
    weight, bias = module._weight_bias()
    y = torch.nn.functional.conv3d(
        x,
        weight.dequantize(),
        bias,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
    )
    y = torch.nn.functional.relu(y)
    return torch.quantize_per_tensor(y, float(module.scale), int(module.zero_point), torch.quint8)


def _probe():
    module = _build_quantized()
    module(_quantize(torch.randn(*_SHAPE)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestConvreluConvReLU3dForwardUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.conv_relu.ConvReLU3d.forward."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_forward_output_shape_and_dtype(self):
        module = _build_quantized()
        self.assertIsInstance(module, ConvReLU3d)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertEqual(tuple(out.shape), _EXPECTED_OUT)

    def test_forward_fuses_relu_non_negative(self):
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_forward_invalid_ndim_raises_value_error(self):
        module = _build_quantized()
        with self.assertRaises(ValueError):
            module(_quantize(torch.randn(*_BAD_SHAPE)))

    def test_forward_output_is_quantized_tensor(self):
        """Fused forward returns a per-tensor affine quantized tensor."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertTrue(out.is_quantized)
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_forward_accepts_varied_spatial_input(self):
        """Fused conv infers the output shape for a different spatial size."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(1, 3, 5, 5, 5)))
        self.assertEqual(tuple(out.shape), (1, 4, 3, 3, 3))

    def test_forward_output_device_is_cpu(self):
        """Quantized kernels run on CPU, so the output device is cpu."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(out.device.type, "cpu")

    def test_forward_preserves_batched_and_odd_shapes(self):
        """Fused conv (kernel 3, stride 1, no padding) shrinks each side by 2."""
        module = _build_quantized()
        for shape in list(_ALT_SHAPES):
            out = module(_quantize(torch.randn(*shape)))
            expected = (shape[0], 4, shape[2] - 2, shape[3] - 2, shape[4] - 2)
            self.assertEqual(tuple(out.shape), expected, f"shape mismatch for {shape}")

    def test_forward_output_uses_module_scale_and_zero_point(self):
        """The output tensor carries the module scale/zero_point buffers."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertAlmostEqual(out.q_scale(), float(module.scale), places=6)
        self.assertEqual(out.q_zero_point(), int(module.zero_point))

    def test_forward_applies_stride_and_padding(self):
        """stride/padding are reflected in the module and the output size."""
        module = _build_quantized(shape=(1, 3, 4, 4, 4), stride=2, padding=1)
        self.assertEqual(module.stride, (2, 2, 2))
        self.assertEqual(module.padding, (1, 1, 1))
        out = module(_quantize(torch.randn(1, 3, 4, 4, 4)))
        self.assertEqual(tuple(out.shape), (1, 4, 2, 2, 2))

    def test_forward_applies_dilation(self):
        """A dilated conv keeps the output size for the compensated padding."""
        module = _build_quantized(shape=(1, 3, 4, 4, 4), dilation=2, padding=2)
        self.assertEqual(module.dilation, (2, 2, 2))
        out = module(_quantize(torch.randn(1, 3, 4, 4, 4)))
        self.assertEqual(tuple(out.shape), (1, 4, 4, 4, 4))

    def test_forward_rejects_non_quantized_input(self):
        """A float (non-quantized) input has no matching kernel and must fail."""
        module = _build_quantized()
        with self.assertRaises((RuntimeError, NotImplementedError)):
            module(torch.randn(*_SHAPE))

    def test_forward_matches_float_conv_relu_golden(self):
        """Fused forward equals Conv+ReLU on the dequantized input, requantized."""
        module = _build_quantized()
        q_input = _quantize(torch.randn(*_SHAPE))
        out = module(q_input)
        golden = _float_conv3d_relu_golden(module, q_input)
        self.assertTrue(torch.equal(out.int_repr(), golden.int_repr()))


if __name__ == "__main__":
    run_tests()
