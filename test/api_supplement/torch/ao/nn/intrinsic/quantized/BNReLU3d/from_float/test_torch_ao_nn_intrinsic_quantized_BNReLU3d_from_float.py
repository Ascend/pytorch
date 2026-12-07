# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.BNReLU3d.from_float 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.BNReLU3d.from_float
API 签名：BNReLU3d.from_float(cls, mod, use_precomputed_fake_quant=False)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 由浮点融合模块生成量化模块 | 已覆盖：test_from_float_returns_quantized_module, test_from_float_sets_num_features |
| 正常传参场景 | 校验 scale/zero_point 与观测器一致 | 已覆盖：test_from_float_sets_scale_and_zero_point |
|  |  | test_from_float_scale_and_zero_point_match_observer |
| 等价类/边界值 | 转换后可运行前向、保留参数对象与超参 | 已覆盖：test_from_float_result_runs_forward, test_from_float_output_shape_and_qscheme |
|  |  | test_from_float_preserves_parameter_identity, test_from_float_preserves_eps_and_momentum |
| 异常传参场景 | 缺少观测器触发 AttributeError | 已覆盖：test_from_float_rejects_module_without_observer |
| 参数类型 | 该接口仅接受量化 Tensor | 不适用 |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 传参与不传参 | use_precomputed_fake_quant 仅默认路径（无 QAT） | 不适用，原因见下 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 传参与不传参：该实现的 docstring 注明 BNReLU3d 暂无 QAT 支持，use_precomputed_fake_quant 无独立可观测语义，故仅沿默认路径验证。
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


def _build_float():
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
    return prepared.bn


def _probe():
    module = BNReLU3d.from_float(_build_float())
    module(_quantize(torch.rand(*_SHAPE)))



@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestQuantizedBNReLU3dFromfloatUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.BNReLU3d.from_float."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_from_float_returns_quantized_module(self):
        module = BNReLU3d.from_float(_build_float())
        self.assertIsInstance(module, BNReLU3d)

    def test_from_float_sets_scale_and_zero_point(self):
        module = BNReLU3d.from_float(_build_float())
        self.assertGreater(float(module.scale), 0.0)
        self.assertGreaterEqual(int(module.zero_point), 0)
        self.assertLessEqual(int(module.zero_point), 255)

    def test_from_float_scale_and_zero_point_match_observer(self):
        """scale/zero_point equal the activation observer's computed qparams."""
        float_mod = _build_float()
        expected_scale, expected_zp = float_mod.activation_post_process.calculate_qparams()
        module = BNReLU3d.from_float(float_mod)
        self.assertAlmostEqual(float(module.scale), float(expected_scale), places=6)
        self.assertEqual(int(module.zero_point), int(expected_zp))

    def test_from_float_result_runs_forward(self):
        module = BNReLU3d.from_float(_build_float())
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(out.dtype, torch.quint8)

    def test_from_float_rejects_module_without_observer(self):
        with self.assertRaises(AttributeError):
            BNReLU3d.from_float(torch.nn.BatchNorm3d(3))

    def test_from_float_sets_num_features(self):
        """The converted module reports the expected number of features."""
        module = BNReLU3d.from_float(_build_float())
        self.assertEqual(module.num_features, 3)
        self.assertEqual(tuple(module.weight.shape), (3,))

    def test_from_float_preserves_parameter_identity(self):
        """Parameters/running stats are shared with the float module, not copied."""
        float_mod = _build_float()
        inner = float_mod[0]
        module = BNReLU3d.from_float(float_mod)
        self.assertIs(module.weight, inner.weight)
        self.assertIs(module.bias, inner.bias)
        self.assertIs(module.running_mean, inner.running_mean)
        self.assertIs(module.running_var, inner.running_var)

    def test_from_float_preserves_eps_and_momentum(self):
        """The numeric hyper-parameters carry over from the float module."""
        float_mod = _build_float()
        module = BNReLU3d.from_float(float_mod)
        self.assertEqual(module.eps, float_mod[0].eps)
        self.assertEqual(module.momentum, float_mod[0].momentum)

    def test_from_float_output_shape_and_qscheme(self):
        """The fused forward keeps the input shape and per-tensor affine scheme."""
        module = BNReLU3d.from_float(_build_float())
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(tuple(out.shape), _SHAPE)
        self.assertEqual(out.qscheme(), torch.per_tensor_affine)


if __name__ == "__main__":
    run_tests()
