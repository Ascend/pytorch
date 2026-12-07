# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.ConvReLU2d.from_reference 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.ConvReLU2d.from_reference
API 签名：ConvReLU2d.from_reference(cls, ref_qconv, output_scale, output_zero_point)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 由参考卷积生成量化模块并校验类型/名称 | 已覆盖：test_from_reference_returns_quantized_module |
| 正常传参场景 | scale/zero_point 生效（含非零 zero_point） | 已覆盖：test_from_reference_sets_scale_and_zero_point |
|  |  | test_from_reference_applies_nonzero_zero_point |
| 输出 shape/dtype/device | 输出形状、量化 dtype 与设备 | 已覆盖：test_from_reference_output_shape_matches_kernel |
|  |  | test_from_reference_result_runs_forward, test_from_reference_output_device_is_cpu |
| 量化张量/量化参数 | per-tensor affine quint8 与输出 qparams | 已覆盖：test_from_reference_output_is_quantized_tensor |
|  |  | test_from_reference_output_uses_qparams |
| 等价类/边界值 | 输出码值落在 quint8 范围 | 已覆盖：test_from_reference_output_within_quint8_range |
| 状态复制 | 卷积属性与权重/偏置形状 | 已覆盖：test_from_reference_copies_conv_attributes、test_from_reference_copies_weight_and_bias |
| 融合 ReLU 契约 | 负值被截断为非负 | 已覆盖：test_from_reference_forward_fuses_relu_non_negative |
| 卷积参数 | stride/padding/dilation 经转换生效 | 已覆盖：test_from_reference_reflects_stride_and_padding |
|  |  | test_from_reference_reflects_dilation |
| 参数容器形态 | list 容器同样有效 | 已覆盖：test_from_reference_accepts_list_container |
| 异常传参场景 | 空元组 / 非下标对象 / 未融合 BN 融合模块 | 已覆盖：test_from_reference_rejects_empty_module_tuple |
|  |  | test_from_reference_rejects_non_subscriptable, test_from_reference_rejects_float_bn_relu_intrinsic |
| 异常输入维度 | 前向输入维度不足 | 已覆盖：test_from_reference_forward_invalid_ndim_raises_value_error |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在形状校验阶段即报错，无独立可断言语义，故不单列。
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
from torch.ao.nn.intrinsic.quantized import ConvReLU2d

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


_SHAPE = (2, 3, 8, 8)
_BAD_SHAPE = (2, 3, 8)
_WEIGHT_QPARAMS = {"qscheme": torch.per_tensor_affine, "dtype": torch.qint8, "scale": 0.1, "zero_point": 0}


def _build_reference(**kwargs):
    return torch.ao.nn.quantized.reference.Conv2d(3, 4, 3, weight_qparams=_WEIGHT_QPARAMS, **kwargs)


def _probe():
    module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
    module(_quantize(torch.randn(*_SHAPE)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestQuantizedConvReLU2dFromreferenceUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.ConvReLU2d.from_reference."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_from_reference_returns_quantized_module(self):
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertIsInstance(module, ConvReLU2d)
        self.assertIsInstance(module, torch.ao.nn.quantized.Conv2d)
        self.assertEqual(module._get_name(), "QuantizedConvReLU2d")

    def test_from_reference_sets_scale_and_zero_point(self):
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertAlmostEqual(float(module.scale), 0.05, places=6)
        self.assertEqual(int(module.zero_point), 0)

    def test_from_reference_applies_nonzero_zero_point(self):
        """A non-zero output zero_point is stored verbatim on the quantized module."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 8)
        self.assertEqual(int(module.zero_point), 8)

    def test_from_reference_output_uses_qparams(self):
        """Forward output carries the requested output scale/zero_point."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 3)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertAlmostEqual(out.q_scale(), 0.05, places=6)
        self.assertEqual(out.q_zero_point(), 3)

    def test_from_reference_result_runs_forward(self):
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(out.dtype, torch.quint8)

    def test_from_reference_output_is_quantized_tensor(self):
        """Forward output is a per-tensor affine quint8 quantized tensor."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertTrue(out.is_quantized)
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_from_reference_output_shape_matches_kernel(self):
        """Forward output keeps the spatial size implied by the reference conv."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(tuple(out.shape), (2, 4, 6, 6))

    def test_from_reference_output_within_quint8_range(self):
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertGreaterEqual(int(out.int_repr().min()), 0)
        self.assertLessEqual(int(out.int_repr().max()), 255)

    def test_from_reference_output_device_is_cpu(self):
        """The fused kernel runs on the CPU quantized backend, so output is on cpu."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(out.device.type, "cpu")

    def test_from_reference_copies_conv_attributes(self):
        """Channel counts and convolution hyperparameters are carried over."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        self.assertEqual(module.in_channels, 3)
        self.assertEqual(module.out_channels, 4)
        self.assertEqual(module.kernel_size, (3, 3))
        self.assertEqual(module.stride, (1, 1))
        self.assertEqual(module.padding, (0, 0))
        self.assertEqual(module.dilation, (1, 1))
        self.assertEqual(module.groups, 1)

    def test_from_reference_copies_weight_and_bias(self):
        """Converted module exposes the reference weight and bias shapes."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        weight, bias = module._weight_bias()
        self.assertEqual(tuple(weight.shape), (4, 3, 3, 3))
        self.assertEqual(tuple(bias.shape), (4,))

    def test_from_reference_forward_fuses_relu_non_negative(self):
        """The fused ReLU clamps any negative activation to non-negative output."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        out = module(_quantize(torch.randn(*_SHAPE))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_from_reference_reflects_stride_and_padding(self):
        """stride/padding copied from the reference conv change the output size."""
        reference = _build_reference(stride=2, padding=1)
        module = ConvReLU2d.from_reference((reference,), 0.05, 0)
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(tuple(out.shape), (2, 4, 4, 4))

    def test_from_reference_reflects_dilation(self):
        """dilation copied from the reference conv expands the kernel footprint."""
        reference = _build_reference(dilation=2)
        module = ConvReLU2d.from_reference((reference,), 0.05, 0)
        self.assertEqual(module.dilation, (2, 2))
        out = module(_quantize(torch.randn(*_SHAPE)))
        self.assertEqual(tuple(out.shape), (2, 4, 4, 4))

    def test_from_reference_accepts_list_container(self):
        """A one-element list (not just a tuple) is a valid reference container."""
        module = ConvReLU2d.from_reference([_build_reference()], 0.05, 0)
        self.assertIsInstance(module, ConvReLU2d)

    def test_from_reference_rejects_empty_module_tuple(self):
        """An empty module tuple raises IndexError during conversion."""
        with self.assertRaises(IndexError):
            ConvReLU2d.from_reference((), 0.05, 0)

    def test_from_reference_rejects_non_subscriptable(self):
        """Passing the reference conv directly (not wrapped) raises TypeError."""
        with self.assertRaises(TypeError):
            ConvReLU2d.from_reference(_build_reference(), 0.05, 0)

    def test_from_reference_rejects_float_bn_relu_intrinsic(self):
        """The float fused ConvBnReLU2d must be fused before from_reference."""
        intrinsic = torch.ao.nn.intrinsic.ConvBnReLU2d(
            torch.nn.Conv2d(3, 4, 3),
            torch.nn.BatchNorm2d(4),
            torch.nn.ReLU(),
        )
        with self.assertRaises(AssertionError):
            ConvReLU2d.from_reference(intrinsic, 0.05, 0)

    def test_from_reference_forward_invalid_ndim_raises_value_error(self):
        """A forward input without the (N, C, H, W) rank raises ValueError."""
        module = ConvReLU2d.from_reference((_build_reference(),), 0.05, 0)
        with self.assertRaises(ValueError):
            module(_quantize(torch.randn(*_BAD_SHAPE)))


if __name__ == "__main__":
    run_tests()
