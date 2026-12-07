# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.forward 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.forward
API 签名：ConvAddReLU2d.forward(self, input, extra_input)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 融合 Conv+Add+ReLU 前向，输出量化张量 | 已覆盖：test_forward_output_shape_and_dtype、test_forward_output_is_quantized_tensor |
| 正常传参场景 | 两个量化张量输入，形状/dtype/device 正确 | 已覆盖：test_forward_output_shape_and_dtype、test_forward_output_device_is_cpu |
| 多输入 shape | batched/odd spatial（含最小与较大边长） | 已覆盖：test_forward_accepts_alternate_batch_size |
|  |  | test_forward_preserves_batched_and_odd_shapes |
| 卷积参数 | stride/padding/dilation 影响输出形状 | 已覆盖：test_forward_applies_stride_and_padding、test_forward_applies_dilation |
| 数值契约 | 与浮点 Conv+Add+ReLU 参考路径逐元素一致 | 已覆盖：test_forward_matches_float_conv_add_relu_golden |
| 加法契约 | extra_input 数值参与融合加法 | 已覆盖：test_forward_extra_input_changes_result |
| 激活语义 | 融合 ReLU 使输出非负 | 已覆盖：test_forward_fuses_relu_non_negative |
| 量化参数 | 输出 scale/zero_point 取自模块缓冲 | 已覆盖：test_forward_output_uses_module_scale_and_zero_point |
| 异常传参场景 | 维度不足 / 非量化输入 | 已覆盖：test_forward_invalid_input_ndim_raises_value_error |
|  |  | test_forward_rejects_non_quantized_input |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在空间维度上无法与 kernel 匹配，无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：量化融合模块只在 CPU 量化后端执行，无 NPU/CUDA 数值对照路径，
     故本用例不做 CPU/NPU Golden 对照；数值契约以同设备上的浮点 Conv+Add+ReLU 参考路径为基准。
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


_SHAPE = (1, 3, 8, 8)
_EXTRA = (1, 4, 6, 6)
_EXPECTED_OUT = (1, 4, 6, 6)
_BAD_SHAPE = (1, 3, 8)
_ALT_SHAPES = [(1, 3, 8, 8), (2, 3, 10, 10), (3, 3, 6, 6)]


def _extra_for(shape, out_channels=4, kernel_size=3):
    """Extra tensor shape matching the fused conv output for the given input."""
    side = kernel_size - 1
    return (shape[0], out_channels, shape[2] - side, shape[3] - side)


def _build_quantized(in_channels=3, out_channels=4, kernel_size=3, extra=_EXTRA, **conv_kwargs):
    """Build a ConvAddReLU2d via from_float with an observer calibrated on ``extra``."""
    conv = torch.nn.Conv2d(in_channels, out_channels, kernel_size, **conv_kwargs)
    float_mod = torch.ao.nn.intrinsic.ConvAddReLU2d(
        conv, torch.ao.nn.quantized.FloatFunctional(), torch.nn.ReLU()
    )
    float_mod.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    float_mod[0].qconfig = float_mod.qconfig
    observer = float_mod.qconfig.activation()
    with torch.no_grad():
        observer(torch.randn(*extra))
    float_mod.activation_post_process = observer
    return ConvAddReLU2d.from_float(float_mod)


def _float_conv_add_relu_golden(module, q_input, q_extra):
    """Reference fused result: float Conv2d + add + ReLU on dequantized inputs, requantized."""
    x = q_input.dequantize()
    extra = q_extra.dequantize()
    weight, bias = module._weight_bias()
    y = torch.nn.functional.conv2d(
        x,
        weight.dequantize(),
        bias,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
    )
    y = torch.relu(y + extra)
    return torch.quantize_per_tensor(y, float(module.scale), int(module.zero_point), torch.quint8)


def _probe():
    module = _build_quantized()
    module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestConvaddConvAddReLU2dForwardUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.forward."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_forward_output_shape_and_dtype(self):
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertEqual(tuple(out.shape), _EXPECTED_OUT)

    def test_forward_extra_input_changes_result(self):
        module = _build_quantized()
        x = _quantize(torch.randn(*_SHAPE))
        zero_extra = _quantize(torch.zeros(*_EXTRA))
        ones_extra = _quantize(torch.ones(*_EXTRA) * 0.5)
        out_zero = module(x, zero_extra).dequantize()
        out_ones = module(x, ones_extra).dequantize()
        self.assertFalse(torch.allclose(out_zero, out_ones))

    def test_forward_invalid_input_ndim_raises_value_error(self):
        module = _build_quantized()
        extra = _quantize(torch.randn(*_EXTRA))
        with self.assertRaises(ValueError):
            module(_quantize(torch.randn(*_BAD_SHAPE)), extra)

    def test_forward_fuses_relu_non_negative(self):
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_forward_output_is_quantized_tensor(self):
        """Forward returns a per-tensor quantized quint8 tensor."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertTrue(out.is_quantized)
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_forward_output_device_is_cpu(self):
        """Quantized kernels run on CPU, so the output device is cpu."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertEqual(out.device.type, "cpu")

    def test_forward_output_uses_module_scale_and_zero_point(self):
        """The output tensor carries the module scale/zero_point buffers."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertAlmostEqual(out.q_scale(), float(module.scale), places=6)
        self.assertEqual(out.q_zero_point(), int(module.zero_point))

    def test_forward_accepts_alternate_batch_size(self):
        """Forward scales to an alternative batch size without shape errors."""
        module = _build_quantized()
        out = module(_quantize(torch.randn(2, 3, 8, 8)), _quantize(torch.randn(2, 4, 6, 6)))
        self.assertEqual(tuple(out.shape), (2, 4, 6, 6))

    def test_forward_preserves_batched_and_odd_shapes(self):
        """Fused conv (kernel 3, stride 1, no padding) shrinks each side by 2."""
        module = _build_quantized()
        for shape in list(_ALT_SHAPES):
            extra = _extra_for(shape)
            out = module(_quantize(torch.randn(*shape)), _quantize(torch.randn(*extra)))
            self.assertEqual(tuple(out.shape), extra, f"shape mismatch for {shape}")

    def test_forward_applies_stride_and_padding(self):
        """stride/padding are reflected in the module and the output side length."""
        module = _build_quantized(extra=(2, 4, 5, 5), stride=2, padding=1)
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))
        out = module(_quantize(torch.randn(2, 3, 10, 10)), _quantize(torch.randn(2, 4, 5, 5)))
        self.assertEqual(tuple(out.shape), (2, 4, 5, 5))

    def test_forward_applies_dilation(self):
        """A dilated conv keeps the output side length for the compensated padding."""
        module = _build_quantized(extra=(2, 4, 10, 10), dilation=2, padding=2)
        self.assertEqual(module.dilation, (2, 2))
        out = module(_quantize(torch.randn(2, 3, 10, 10)), _quantize(torch.randn(2, 4, 10, 10)))
        self.assertEqual(tuple(out.shape), (2, 4, 10, 10))

    def test_forward_matches_float_conv_add_relu_golden(self):
        """Fused forward equals Conv+add+ReLU on the dequantized inputs, requantized."""
        module = _build_quantized()
        q_input = _quantize(torch.randn(*_SHAPE))
        q_extra = _quantize(torch.randn(*_EXTRA))
        out = module(q_input, q_extra)
        golden = _float_conv_add_relu_golden(module, q_input, q_extra)
        self.assertTrue(torch.equal(out.int_repr(), golden.int_repr()))

    def test_forward_rejects_non_quantized_input(self):
        """A float (non-quantized) input has no matching kernel and must fail."""
        module = _build_quantized()
        with self.assertRaises((RuntimeError, NotImplementedError)):
            module(torch.randn(*_SHAPE), _quantize(torch.randn(*_EXTRA)))


if __name__ == "__main__":
    run_tests()
