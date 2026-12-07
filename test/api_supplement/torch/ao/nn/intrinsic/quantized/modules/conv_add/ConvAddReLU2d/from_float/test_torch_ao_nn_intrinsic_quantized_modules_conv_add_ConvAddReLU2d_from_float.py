# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_float 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_float
API 签名：ConvAddReLU2d.from_float(cls, mod, use_precomputed_fake_quant=False)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 由浮点融合模块生成量化模块 | 已覆盖：test_from_float_returns_quantized_module |
| 名称与类型绑定 | 输出名称/浮点模块类型 | 已覆盖：test_from_float_default_name_and_float_module |
| 正常传参场景 | 转换后可运行前向 | 已覆盖：test_from_float_result_runs_forward |
| 激活语义 | 融合 ReLU 使输出非负 | 已覆盖：test_from_float_fuses_relu_non_negative |
| 参数复制 | 输入/输出通道数复制 | 已覆盖：test_from_float_preserves_channels |
| 参数复制 | kernel_size 复制 | 已覆盖：test_from_float_preserves_kernel_size |
| 参数复制 | stride/padding/dilation 复制 | 已覆盖：test_from_float_preserves_stride_padding_dilation |
| 参数复制 | groups 复制 | 已覆盖：test_from_float_preserves_groups |
| 参数类型 | 打包权重 dtype=qint8 | 已覆盖：test_from_float_weight_is_qint8 |
| 等价类/边界值 | 权重/偏置形状一致 | 已覆盖：test_from_float_copies_weight_shape、test_from_float_preserves_bias_shape |
| 可选参数 | bias 关闭 | 已覆盖：test_from_float_no_bias_yields_none |
| 可选参数 | use_precomputed_fake_quant 显式传入 | 已覆盖：test_from_float_accepts_precomputed_fake_quant |
| 量化参数 | scale 为正、zero_point 在 quint8 范围 | 已覆盖：test_from_float_scale_zero_point_valid |
| 异常传参场景 | 非融合浮点模块 | 已覆盖：test_from_float_rejects_float_module |
| 异常传参场景 | 浮点模块缺 qconfig | 已覆盖：test_from_float_rejects_missing_qconfig |
| 异常传参场景 | 错误融合类型（ConvAdd2d） | 已覆盖：test_from_float_rejects_wrong_fused_type |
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


def _build_float(in_channels=3, out_channels=4, kernel_size=3, **conv_kwargs):
    """Float intrinsic ConvAddReLU2d carrying a qconfig on itself and on its conv."""
    float_mod = torch.ao.nn.intrinsic.ConvAddReLU2d(
        torch.nn.Conv2d(in_channels, out_channels, kernel_size, **conv_kwargs),
        torch.ao.nn.quantized.FloatFunctional(),
        torch.nn.ReLU(),
    )
    float_mod.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    float_mod[0].qconfig = float_mod.qconfig
    return float_mod


def _probe():
    module = ConvAddReLU2d.from_float(_build_float())
    module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestConvaddConvAddReLU2dFromfloatUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.conv_add.ConvAddReLU2d.from_float."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_from_float_returns_quantized_module(self):
        module = ConvAddReLU2d.from_float(_build_float())
        self.assertIsInstance(module, ConvAddReLU2d)

    def test_from_float_copies_weight_shape(self):
        float_mod = _build_float()
        module = ConvAddReLU2d.from_float(float_mod)
        weight, _ = module._weight_bias()
        self.assertEqual(tuple(weight.shape), tuple(float_mod[0].weight.shape))

    def test_from_float_result_runs_forward(self):
        module = ConvAddReLU2d.from_float(_build_float())
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA)))
        self.assertEqual(out.dtype, torch.quint8)

    def test_from_float_rejects_float_module(self):
        with self.assertRaises(AssertionError):
            ConvAddReLU2d.from_float(torch.nn.Conv2d(3, 4, 3))

    def test_from_float_preserves_bias_shape(self):
        """Converted module keeps the float convolution bias shape."""
        float_mod = _build_float()
        module = ConvAddReLU2d.from_float(float_mod)
        _, bias = module._weight_bias()
        self.assertIsNotNone(bias)
        self.assertEqual(tuple(bias.shape), tuple(float_mod[0].bias.shape))

    def test_from_float_default_name_and_float_module(self):
        """Converted module reports the fused name and binds the intrinsic float type."""
        module = ConvAddReLU2d.from_float(_build_float())
        self.assertEqual(module._get_name(), "QuantizedConvAddReLU2d")
        self.assertIs(ConvAddReLU2d._FLOAT_MODULE, torch.ao.nn.intrinsic.ConvAddReLU2d)

    def test_from_float_preserves_channels(self):
        """Conversion keeps the requested in/out channel counts."""
        module = ConvAddReLU2d.from_float(_build_float(in_channels=5, out_channels=7))
        self.assertEqual(module.in_channels, 5)
        self.assertEqual(module.out_channels, 7)

    def test_from_float_preserves_kernel_size(self):
        """Conversion keeps a non-square kernel size verbatim."""
        module = ConvAddReLU2d.from_float(_build_float(kernel_size=(3, 5)))
        self.assertEqual(module.kernel_size, (3, 5))

    def test_from_float_preserves_stride_padding_dilation(self):
        """Conversion keeps stride/padding/dilation of the float convolution."""
        module = ConvAddReLU2d.from_float(_build_float(stride=2, padding=1, dilation=2))
        self.assertEqual(module.stride, (2, 2))
        self.assertEqual(module.padding, (1, 1))
        self.assertEqual(module.dilation, (2, 2))

    def test_from_float_preserves_groups(self):
        """Conversion keeps the grouped-convolution groups attribute."""
        module = ConvAddReLU2d.from_float(_build_float(in_channels=4, out_channels=4, groups=2))
        self.assertEqual(module.groups, 2)

    def test_from_float_weight_is_qint8(self):
        """The packed weight produced from a float module is qint8."""
        module = ConvAddReLU2d.from_float(_build_float())
        weight, _ = module._weight_bias()
        self.assertEqual(weight.dtype, torch.qint8)

    def test_from_float_no_bias_yields_none(self):
        """A float module without bias converts to a module without a bias tensor."""
        module = ConvAddReLU2d.from_float(_build_float(bias=False))
        self.assertIsNone(module.bias())

    def test_from_float_accepts_precomputed_fake_quant(self):
        """use_precomputed_fake_quant=True follows the same conversion path."""
        module = ConvAddReLU2d.from_float(_build_float(), use_precomputed_fake_quant=True)
        self.assertIsInstance(module, ConvAddReLU2d)

    def test_from_float_scale_zero_point_valid(self):
        """The output scale is positive and the zero_point fits the quint8 range."""
        module = ConvAddReLU2d.from_float(_build_float())
        self.assertGreater(float(module.scale), 0.0)
        self.assertGreaterEqual(int(module.zero_point), 0)
        self.assertLess(int(module.zero_point), 256)

    def test_from_float_fuses_relu_non_negative(self):
        """The converted module keeps the fused ReLU so outputs stay non-negative."""
        module = ConvAddReLU2d.from_float(_build_float())
        out = module(_quantize(torch.randn(*_SHAPE)), _quantize(torch.randn(*_EXTRA))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_from_float_rejects_missing_qconfig(self):
        """A float module without qconfig cannot be converted."""
        float_mod = torch.ao.nn.intrinsic.ConvAddReLU2d(
            torch.nn.Conv2d(3, 4, 3),
            torch.ao.nn.quantized.FloatFunctional(),
            torch.nn.ReLU(),
        )
        with self.assertRaises(AssertionError):
            ConvAddReLU2d.from_float(float_mod)

    def test_from_float_rejects_wrong_fused_type(self):
        """A ConvAdd2d float module is not a valid source for ConvAddReLU2d."""
        add_mod = torch.ao.nn.intrinsic.ConvAdd2d(
            torch.nn.Conv2d(3, 4, 3),
            torch.ao.nn.quantized.FloatFunctional(),
        )
        add_mod.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
        add_mod[0].qconfig = add_mod.qconfig
        with self.assertRaises(AssertionError):
            ConvAddReLU2d.from_float(add_mod)


if __name__ == "__main__":
    run_tests()
