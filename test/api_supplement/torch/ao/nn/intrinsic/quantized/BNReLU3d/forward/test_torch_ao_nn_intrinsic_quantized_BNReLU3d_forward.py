# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.BNReLU3d.forward 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.BNReLU3d.forward
API 签名：BNReLU3d.forward(self, input)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 融合 BatchNorm+ReLU 前向，输出量化张量 | 已覆盖：test_forward_output_shape_and_dtype, test_forward_direct_construct_shape |
| 正常传参场景 | 量化张量输入，输出形状/dtype 正确 | 已覆盖：test_forward_output_shape_and_dtype, test_forward_direct_construct_shape |
| 等价类/边界值 | 输出非负、输出离散范围、批大小/空间尺寸变体、空批 | 已覆盖：test_forward_fuses_relu_non_negative |
|  |  | test_forward_batched_and_odd_spatial_shapes, test_forward_empty_batch_preserves_shape |
|  |  | test_forward_output_int_repr_within_quint8_range |
| 异常传参场景 | 维度非法/浮点输入触发异常 | 已覆盖：test_forward_invalid_ndim_raises_value_error |
|  |  | test_forward_higher_ndim_raises_value_error, test_forward_float_input_raises |
| 参数类型 | 该接口仅接受量化 Tensor | 已覆盖：test_forward_float_input_raises, test_forward_output_is_quantized_tensor |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 传参与不传参 | 该接口无可选参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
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
from torch.ao.nn.intrinsic.quantized import BNReLU3d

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
_BAD_SHAPE = (1, 3, 4, 4)


def _build_quantized():
    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm3d(3)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(x))

    net = _Net().eval()
    net.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    torch.ao.quantization.fuse_modules(net, [["bn", "relu"]], inplace=True)
    prepared = torch.ao.quantization.prepare(net)
    prepared(torch.rand(*_SHAPE))
    converted = torch.ao.quantization.convert(prepared)
    return converted.bn


def _build_direct():
    """Build the fused quantized module directly from its constructor."""
    return BNReLU3d(3)


def _probe():
    module = _build_quantized()
    module(_quantize(torch.rand(*_SHAPE)))



@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestQuantizedBNReLU3dForwardUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.BNReLU3d.forward."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_forward_output_shape_and_dtype(self):
        module = _build_quantized()
        self.assertIsInstance(module, BNReLU3d)
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertEqual(tuple(out.shape), tuple(torch.rand(*_SHAPE).shape))

    def test_forward_direct_construct_shape(self):
        """A module built straight from the constructor still runs forward."""
        module = _build_direct()
        self.assertEqual(module.num_features, 3)
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(tuple(out.shape), _SHAPE)

    def test_forward_fuses_relu_non_negative(self):
        module = _build_quantized()
        out = module(_quantize(torch.rand(*_SHAPE))).dequantize()
        self.assertGreaterEqual(float(out.min()), -1e-6)

    def test_forward_invalid_ndim_raises_value_error(self):
        module = _build_quantized()
        with self.assertRaises(ValueError):
            module(_quantize(torch.rand(*_BAD_SHAPE)))

    def test_forward_higher_ndim_raises_value_error(self):
        """A 6-D input is rejected by the (N, C, D, H, W) shape check."""
        module = _build_quantized()
        with self.assertRaises(ValueError):
            module(_quantize(torch.rand(1, 3, 4, 4, 4, 1)))

    def test_forward_output_is_quantized_tensor(self):
        """Forward returns a quantized tensor instance."""
        module = _build_quantized()
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertTrue(out.is_quantized)
        self.assertIsInstance(out, torch.Tensor)

    def test_forward_dequantize_preserves_shape(self):
        """Dequantizing the output yields float32 with the input spatial shape."""
        module = _build_quantized()
        out = module(_quantize(torch.rand(*_SHAPE))).dequantize()
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), tuple(torch.rand(*_SHAPE).shape))

    def test_forward_batched_and_odd_spatial_shapes(self):
        """The batchnorm+relu pass keeps arbitrary (N, C, D, H, W) shapes."""
        module = _build_quantized()
        for shape in [(2, 3, 3, 5, 5), (1, 3, 1, 1, 1)]:
            out = module(_quantize(torch.rand(*shape)))
            self.assertEqual(tuple(out.shape), shape)

    def test_forward_empty_batch_preserves_shape(self):
        """An empty batch produces an empty result of the same shape."""
        module = _build_quantized()
        out = module(_quantize(torch.rand(0, 3, 4, 4, 4)))
        self.assertEqual(tuple(out.shape), (0, 3, 4, 4, 4))
        self.assertEqual(out.dtype, torch.quint8)

    def test_forward_output_device_and_qscheme(self):
        """Output lives on CPU and uses the per-tensor affine scheme."""
        module = _build_quantized()
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)

    def test_forward_output_int_repr_within_quint8_range(self):
        """The quint8 integer representation stays within [0, 255]."""
        module = _build_quantized()
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertGreaterEqual(int(out.int_repr().min()), 0)
        self.assertLessEqual(int(out.int_repr().max()), 255)

    def test_forward_float_input_raises(self):
        """A non-quantized float input is rejected (no CPU kernel)."""
        module = _build_quantized()
        with self.assertRaises(RuntimeError):
            module(torch.rand(*_SHAPE))


if __name__ == "__main__":
    run_tests()
