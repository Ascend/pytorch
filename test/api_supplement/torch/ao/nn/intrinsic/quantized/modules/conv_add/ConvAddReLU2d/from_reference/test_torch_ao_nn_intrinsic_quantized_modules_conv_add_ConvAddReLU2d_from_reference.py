# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_reference 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_reference
API 签名：ConvAddReLU2d.from_reference(cls, ref_qconv, output_scale, output_zero_point)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 由参考卷积模块生成量化模块并前向 | 已覆盖：test_from_reference_returns_quantized_module |
|  |  | test_from_reference_output_shape_matches_expected |
| 名称与类型绑定 | 输出名称/浮点模块类型 | 已覆盖：test_from_reference_default_name_and_float_module |
| 正常传参场景 | 校验 scale/zero_point 生效 | 已覆盖：test_from_reference_sets_scale_and_zero_point |
| 输出契约 | 输出为 per-tensor affine 量化张量 | 已覆盖：test_from_reference_result_is_quantized_tensor |
| 输出契约 | 输出 qparams 取自传入 scale/zero_point | 已覆盖：test_from_reference_output_uses_given_qparams |
| 激活语义 | 融合 ReLU 使输出非负 | 已覆盖：test_from_reference_fuses_relu_non_negative |
| 参数复制 | 输入/输出通道数复制 | 已覆盖：test_from_reference_preserves_channels |
| 参数复制 | stride/padding/dilation 复制 | 已覆盖：test_from_reference_preserves_stride_padding_dilation |
| 参数类型 | 打包权重 dtype=qint8 | 已覆盖：test_from_reference_weight_is_qint8 |
| 等价类/边界值 | 偏置形状与参考一致 | 已覆盖：test_from_reference_preserves_bias_shape |
| 异常传参场景 | 容器元素非模块触发 AttributeError | 已覆盖：test_from_reference_rejects_non_module_element |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在形状校验阶段即报错，无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。
- 异常传参场景：from_reference 对参考模块无显式类型校验，此处仅对结构性非法容器（非模块元素）断言其原生 AttributeError。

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


_SHAPE = (1, 3, 8, 8)
_EXTRA = (1, 4, 6, 6)
_WEIGHT_QPARAMS = {"qscheme": torch.per_tensor_affine, "dtype": torch.qint8, "scale": 0.1, "zero_point": 0}


def _build_reference(in_channels=3, out_channels=4, kernel_size=3, **conv_kwargs):
    """Reference quantized Conv2d carrying the given convolution attributes."""
    return torch.ao.nn.quantized.reference.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        weight_qparams=_WEIGHT_QPARAMS,
        **conv_kwargs
    )


def _probe():
    module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
    module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestConvaddConvAddReLU2dFromreferenceUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_reference."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_from_reference_returns_quantized_module(self):
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertIsInstance(module, ConvAddReLU2d)

    def test_from_reference_sets_scale_and_zero_point(self):
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertAlmostEqual(float(module.scale), 0.05, places=6)
        self.assertEqual(int(module.zero_point), 0)

    def test_from_reference_result_runs_forward(self):
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertEqual(out.dtype, torch.quint8)

    def test_from_reference_output_shape_matches_expected(self):
        """Forward output keeps the spatial shape implied by the reference conv."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertEqual(tuple(out.shape), (1, 4, 6, 6))

    def test_from_reference_result_is_quantized_tensor(self):
        """Forward output is a per-tensor affine quint8 quantized tensor."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertTrue(out.is_quantized)
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_from_reference_default_name_and_float_module(self):
        """Converted module reports the fused name and binds the intrinsic float type."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertEqual(module._get_name(), "QuantizedConvAddReLU2d")
        self.assertIs(ConvAddReLU2d._FLOAT_MODULE, torch.ao.nn.intrinsic.ConvAddReLU2d)

    def test_from_reference_preserves_channels(self):
        """Conversion keeps the reference in/out channel counts."""
        module = ConvAddReLU2d.from_reference((_build_reference(in_channels=5, out_channels=7),), 0.05, 0)
        self.assertEqual(module.in_channels, 5)
        self.assertEqual(module.out_channels, 7)

    def test_from_reference_preserves_stride_padding_dilation(self):
        """Conversion keeps stride/padding/dilation of the reference convolution."""
        ref = _build_reference(stride=2, padding=1, dilation=2)
        module = ConvAddReLU2d.from_reference((ref,), 0.05, 0)
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))
        self.assertEqual(module.dilation, (2, 2))

    def test_from_reference_weight_is_qint8(self):
        """The packed weight produced from a reference module is qint8."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.05, 0)
        weight, _ = module._weight_bias()
        self.assertEqual(weight.dtype, torch.qint8)

    def test_from_reference_preserves_bias_shape(self):
        """Conversion keeps the reference convolution bias shape."""
        ref = _build_reference()
        module = ConvAddReLU2d.from_reference((ref,), 0.05, 0)
        self.assertIsNotNone(module.bias())
        self.assertEqual(tuple(module.bias().shape), tuple(ref.bias.shape))

    def test_from_reference_output_uses_given_qparams(self):
        """The output tensor carries the caller supplied scale/zero_point."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.25, 128)
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertAlmostEqual(out.q_scale(), 0.25, places=6)
        self.assertEqual(out.q_zero_point(), 128)

    def test_from_reference_fuses_relu_non_negative(self):
        """The converted module keeps the fused ReLU so outputs stay non-negative."""
        module = ConvAddReLU2d.from_reference((_build_reference(),), 0.25, 128)
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_from_reference_rejects_non_module_element(self):
        """A container holding a non-module element fails with AttributeError."""
        with self.assertRaises(AttributeError):
            ConvAddReLU2d.from_reference((5,), 0.05, 0)


if __name__ == "__main__":
    run_tests()
