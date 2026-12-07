# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d.from_reference 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d.from_reference
API 签名：BNReLU3d.from_reference(cls, bn_relu, output_scale, output_zero_point)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 由参考 BN 容器生成量化模块 | 已覆盖：test_from_reference_returns_quantized_module |
| 正常传参场景 | 显式 scale/zero_point 生效 | 已覆盖：test_from_reference_sets_scale_and_zero_point |
|  |  | test_from_reference_sets_non_default_scale_zero_point |
| 状态复制 | 复制 affine 权重/偏置与运行统计/超参 | 已覆盖：test_from_reference_copies_reference_buffers |
|  |  | test_from_reference_copies_affine_and_hyperparams |
| 参数容器形态 | tuple 与 list 容器均可下标取首元素 | 已覆盖：test_from_reference_accepts_list_container |
| 等价类/边界值 | 转换后可运行前向并携带 qparams | 已覆盖：test_from_reference_result_runs_forward、test_from_reference_output_uses_qparams |
| 异常传参场景 | 空元组 / 非下标对象 | 已覆盖：test_from_reference_rejects_empty_module_tuple |
|  |  | test_from_reference_rejects_non_subscriptable |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在形状校验阶段即报错，无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。
- 异常传参场景：from_reference 对参考模块无显式类型校验，类型不匹配合成的异常不稳定；此处仅对结构性非法输入（空容器、非下标对象）断言。
  另注意 scale/zero_point 在量化 BN 中为缓冲区，需以 Tensor 形式传入。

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


_SHAPE = (1, 3, 4, 4, 4)


def _build_reference():
    return torch.nn.BatchNorm3d(3).eval()


def _probe():
    module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.05), torch.tensor(0))
    module(_quantize(torch.rand(*_SHAPE)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestBnreluBNReLU3dFromreferenceUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.bn_relu.BNReLU3d.from_reference."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_from_reference_returns_quantized_module(self):
        module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.05), torch.tensor(0))
        self.assertIsInstance(module, BNReLU3d)

    def test_from_reference_sets_scale_and_zero_point(self):
        module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.05), torch.tensor(0))
        self.assertAlmostEqual(float(module.scale), 0.05, places=6)
        self.assertEqual(int(module.zero_point), 0)

    def test_from_reference_sets_non_default_scale_zero_point(self):
        """Non-default output scale/zero_point are stored verbatim."""
        module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.1), torch.tensor(3))
        self.assertAlmostEqual(float(module.scale), 0.1, places=6)
        self.assertEqual(int(module.zero_point), 3)

    def test_from_reference_result_runs_forward(self):
        module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.05), torch.tensor(0))
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertEqual(out.dtype, torch.quint8)

    def test_from_reference_copies_reference_buffers(self):
        """Conversion copies running statistics from the reference module."""
        reference = _build_reference()
        module = BNReLU3d.from_reference((reference,), torch.tensor(0.05), torch.tensor(0))
        self.assertTrue(torch.equal(module.running_mean, reference.running_mean))
        self.assertTrue(torch.equal(module.running_var, reference.running_var))

    def test_from_reference_copies_affine_and_hyperparams(self):
        """Affine weight/bias and eps/momentum are carried over from the reference."""
        reference = _build_reference()
        with torch.no_grad():
            reference.weight.copy_(torch.tensor([1.5, 0.5, 2.0]))
            reference.bias.copy_(torch.tensor([0.3, -1.0, 0.8]))
        reference.eps = 1e-4
        reference.momentum = 0.25
        module = BNReLU3d.from_reference((reference,), torch.tensor(0.05), torch.tensor(0))
        self.assertTrue(torch.equal(module.weight, reference.weight))
        self.assertTrue(torch.equal(module.bias, reference.bias))
        self.assertEqual(module.eps, 1e-4)
        self.assertEqual(module.momentum, 0.25)

    def test_from_reference_accepts_list_container(self):
        """A one-element list (not just a tuple) is a valid bn_relu container."""
        module = BNReLU3d.from_reference([_build_reference()], torch.tensor(0.1), torch.tensor(3))
        self.assertIsInstance(module, BNReLU3d)
        self.assertEqual(int(module.zero_point), 3)

    def test_from_reference_output_uses_qparams(self):
        """Forward output carries the requested output scale/zero_point."""
        module = BNReLU3d.from_reference((_build_reference(),), torch.tensor(0.05), torch.tensor(3))
        out = module(_quantize(torch.rand(*_SHAPE)))
        self.assertAlmostEqual(out.q_scale(), 0.05, places=6)
        self.assertEqual(out.q_zero_point(), 3)

    def test_from_reference_rejects_empty_module_tuple(self):
        """An empty module tuple raises IndexError during conversion."""
        with self.assertRaises(IndexError):
            BNReLU3d.from_reference((), torch.tensor(0.05), torch.tensor(0))

    def test_from_reference_rejects_non_subscriptable(self):
        """A non-subscriptable reference raises TypeError at bn_relu[0]."""
        with self.assertRaises(TypeError):
            BNReLU3d.from_reference(_build_reference(), torch.tensor(0.05), torch.tensor(0))


if __name__ == "__main__":
    run_tests()
