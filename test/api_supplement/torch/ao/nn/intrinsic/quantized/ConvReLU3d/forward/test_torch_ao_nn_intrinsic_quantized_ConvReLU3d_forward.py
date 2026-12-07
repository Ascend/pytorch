# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.ConvReLU3d.forward 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.ConvReLU3d.forward
API 签名：ConvReLU3d.forward(self, input)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 融合 Conv+ReLU 前向，输出量化张量 | 已覆盖：test_forward_output_shape_and_dtype, test_forward_output_is_quantized_tensor |
| 正常传参场景 | 量化张量输入，输出形状/dtype 正确 | 已覆盖：test_forward_output_shape_and_dtype, test_forward_accepts_varied_spatial_input |
| 参数枚举 | stride/padding/dilation/groups 变体、padding_mode 限制 | 已覆盖：test_forward_stride_and_padding_output_shape |
|  |  | test_forward_dilation_output_shape, test_forward_groups_output_shape |
|  |  | test_construct_conv3d_reflect_padding_rejected |
| 等价类/边界值 | 融合 ReLU 输出非负、dequantize 保持形状 | 已覆盖：test_forward_fuses_relu_non_negative |
|  |  | test_forward_dequantize_preserves_shape |
| 异常传参场景 | 维度非法/通道不匹配/浮点输入触发异常 | 已覆盖：test_forward_invalid_ndim_raises_value_error, test_forward_wrong_channels_raises |
|  |  | test_forward_float_input_raises |
| 参数类型 | 该接口仅接受量化 Tensor | 已覆盖：test_forward_float_input_raises |
| 传参与不传参 | 该接口无可选参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。
- 说明：Conv3d 不支持 reflection padding，reflect 分支以构造期 AssertionError 暴露，见 test_construct_conv3d_reflect_padding_rejected。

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
from torch.ao.nn.intrinsic.quantized import ConvReLU3d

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


def _build_quantized(in_channels=3, out_channels=4, kernel_size=3, input_shape=_SHAPE, conv_kwargs=None):
    """Build a fused quantized ConvReLU3d, optionally with non-default conv args."""
    conv_kwargs = dict(conv_kwargs or {})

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
    prepared(torch.randn(*input_shape))
    converted = torch.ao.quantization.convert(prepared)
    return converted.conv


def _probe():
    module = _build_quantized()
    module(_quantize(torch.randn(*_SHAPE)))



@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestQuantizedConvReLU3dForwardUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.ConvReLU3d.forward."""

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
        """Forward returns a quantized tensor instance."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertTrue(out.is_quantized)
        self.assertIsInstance(out, torch.Tensor)

    def test_forward_dequantize_preserves_shape(self):
        """Dequantizing the output yields float32 with the expected shape."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE))).dequantize()
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), _EXPECTED_OUT)

    def test_forward_accepts_varied_spatial_input(self):
        """The fused conv infers the output shape for a different spatial size."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(1, 3, 6, 6, 6)))
        self.assertEqual(tuple(out.shape), (1, 4, 4, 4, 4))

    def test_forward_stride_and_padding_output_shape(self):
        """stride=2, padding=1 shrinks each spatial dim to ceil(L / 2)."""
        module = _build_quantized(input_shape=(1, 3, 6, 6, 6), conv_kwargs={"stride": 2, "padding": 1})
        out = module(_quantize(torch.randn(1, 3, 6, 6, 6)))
        self.assertEqual(tuple(out.shape), (1, 4, 3, 3, 3))

    def test_forward_dilation_output_shape(self):
        """dilation=2 enlarges the receptive field, shrinking the output."""
        module = _build_quantized(input_shape=(1, 3, 6, 6, 6), conv_kwargs={"dilation": 2})
        out = module(_quantize(torch.randn(1, 3, 6, 6, 6)))
        self.assertEqual(tuple(out.shape), (1, 4, 2, 2, 2))

    def test_forward_groups_output_shape(self):
        """A grouped conv preserves the channel count of the fused output."""
        module = _build_quantized(
            in_channels=4, out_channels=4, input_shape=(1, 4, 4, 4, 4), conv_kwargs={"groups": 2}
        )
        out = module(_quantize(torch.randn(1, 4, 4, 4, 4)))
        self.assertEqual(module.groups, 2)
        self.assertEqual(tuple(out.shape), (1, 4, 2, 2, 2))

    def test_construct_conv3d_reflect_padding_rejected(self):
        """Conv3d rejects reflection padding at construction time."""
        with self.assertRaises(AssertionError):
            ConvReLU3d(3, 4, 3, padding_mode="reflect")

    def test_forward_output_device_and_qscheme(self):
        """Output lives on CPU and uses the per-tensor affine scheme."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_forward_float_input_raises(self):
        """A non-quantized float input is rejected (no CPU kernel)."""
        module = _build_quantized()
        with self.assertRaises(RuntimeError):
            module(torch.randn(*_SHAPE))

    def test_forward_wrong_channels_raises(self):
        """An input with the wrong number of channels is rejected."""
        module = _build_quantized()
        with self.assertRaises(RuntimeError):
            module(_quantize(torch.randn(1, 5, 4, 4, 4)))


if __name__ == "__main__":
    run_tests()
