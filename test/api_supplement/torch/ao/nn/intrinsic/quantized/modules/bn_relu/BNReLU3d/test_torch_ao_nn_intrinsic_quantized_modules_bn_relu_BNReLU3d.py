# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d
API 签名：BNReLU3d.__init__(self, num_features, eps=1e-5, momentum=0.1, device=None, dtype=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 构造融合模块并校验类型/名称 | 已覆盖：test_construct_returns_expected_type |
| 正常传参场景 | 构造参数、默认缓冲、前向冒烟 | 已覆盖：test_construct_sets_num_features_and_eps、test_forward_output_is_quantized_quint8 |
| 参数类型 | 构造参数（int/float/device） | 已覆盖：test_construct_device_kwarg_cpu、test_construct_default_buffers |
| 可选参数 | 省略默认 vs 显式传入 | 已覆盖：test_construct_default_hyperparameters、test_construct_custom_hyperparameters |
| 等价类/边界值 | 负 num_features、多输入 shape | 已覆盖：test_construct_rejects_negative_num_features |
|  |  | test_forward_accepts_multiple_batched_shapes |
| 正常/异常传参场景 | 维度不足与非量化输入 | 已覆盖：test_forward_invalid_ndim_raises_value_error、test_forward_rejects_non_quantized_input |
| 输出 shape/dtype/device | 前向输出的形状/类型/设备 | 已覆盖：test_forward_output_is_quantized_quint8 |
|  |  | test_forward_output_device_is_cpu |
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
from torch.ao.nn.intrinsic.quantized.modules.bn_relu import BNReLU3d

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


_BAD_SHAPE = (1, 3, 4, 4)
_FORWARD_SHAPES = [(1, 4, 1, 1, 1), (2, 4, 3, 5, 7), (1, 4, 4, 4, 4)]


def _probe():
    return BNReLU3d(4)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestBnreluBNReLU3dUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(None)

    def test_construct_returns_expected_type(self):
        module = BNReLU3d(4)
        self.assertIsInstance(module, BNReLU3d)
        self.assertIsInstance(module, torch.ao.nn.quantized.BatchNorm3d)
        self.assertEqual(module._get_name(), "QuantizedBNReLU3d")

    def test_float_module_attribute_is_intrinsic(self):
        self.assertIs(BNReLU3d._FLOAT_MODULE, torch.ao.nn.intrinsic.BNReLU3d)

    def test_forward_invalid_ndim_raises_value_error(self):
        module = BNReLU3d(4)
        with self.assertRaises(ValueError):
            module(_quantize(torch.rand(*_BAD_SHAPE)))

    def test_construct_sets_num_features_and_eps(self):
        """Constructor stores the requested eps value on the module."""
        module = BNReLU3d(4, eps=1e-3)
        self.assertEqual(module.eps, 1e-3)
        self.assertEqual(tuple(module.weight.shape), (4,))

    def test_forward_output_is_quantized_quint8(self):
        """A directly constructed module runs forward and emits quint8 output."""
        module = BNReLU3d(4)
        out = module(_quantize(torch.rand(1, 4, 4, 4, 4)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertTrue(out.is_quantized)
        self.assertEqual(tuple(out.shape), (1, 4, 4, 4, 4))

    def test_construct_default_hyperparameters(self):
        """Omitted eps/momentum fall back to the documented defaults."""
        module = BNReLU3d(4)
        self.assertEqual(module.eps, 1e-5)
        self.assertEqual(module.momentum, 0.1)

    def test_construct_custom_hyperparameters(self):
        """Explicit eps/momentum are stored on the module."""
        module = BNReLU3d(4, eps=1e-2, momentum=0.0)
        self.assertEqual(module.eps, 1e-2)
        self.assertEqual(module.momentum, 0.0)

    def test_construct_default_buffers(self):
        """Freshly built module holds the documented neutral buffers."""
        module = BNReLU3d(4)
        self.assertEqual(float(module.scale), 1.0)
        self.assertEqual(int(module.zero_point), 0)
        self.assertTrue(torch.equal(module.weight, torch.ones(4)))
        self.assertTrue(torch.equal(module.bias, torch.zeros(4)))
        self.assertTrue(torch.equal(module.running_mean, torch.zeros(4)))
        self.assertTrue(torch.equal(module.running_var, torch.ones(4)))

    def test_construct_device_kwarg_cpu(self):
        """The device kwarg places parameters and buffers on the given device."""
        module = BNReLU3d(4, device="cpu")
        self.assertEqual(module.weight.device.type, "cpu")
        self.assertEqual(module.running_mean.device.type, "cpu")
        self.assertEqual(module.scale.device.type, "cpu")

    def test_construct_rejects_negative_num_features(self):
        """A negative num_features raises when the weight buffer is allocated."""
        with self.assertRaises(RuntimeError):
            BNReLU3d(-1)

    def test_forward_accepts_multiple_batched_shapes(self):
        """Forward preserves each batched/odd spatial 3D input shape."""
        module = BNReLU3d(4)
        for shape in list(_FORWARD_SHAPES):
            out = module(_quantize(torch.rand(*shape)))
            self.assertEqual(tuple(out.shape), shape, f"shape mismatch for {shape}")
            self.assertEqual(out.dtype, torch.quint8)

    def test_forward_output_device_is_cpu(self):
        """Quantized kernels run on CPU, so the output device is cpu."""
        module = BNReLU3d(4)
        out = module(_quantize(torch.rand(1, 4, 4, 4, 4)))
        self.assertEqual(out.device.type, "cpu")

    def test_forward_rejects_non_quantized_input(self):
        """A float (non-quantized) input has no matching kernel and must fail."""
        module = BNReLU3d(4)
        with self.assertRaises(RuntimeError):
            module(torch.rand(1, 4, 4, 4, 4))


if __name__ == "__main__":
    run_tests()
