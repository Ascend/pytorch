# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.qat.modules.linear_fused.LinearBn1d.train 接口功能正确性
API 名称：torch.ao.nn.intrinsic.qat.modules.linear_fused.LinearBn1d.train
API 签名：LinearBn1d.train(self, mode=True)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | train(mode) 设置 training 标志并返回自身 | 已覆盖：test_train_false_sets_training_false |
|  |  | test_train_default_argument_enables_training |
| 正常传参场景 | train(True)/train(False) 状态切换 | 已覆盖：test_train_true_sets_training_true |
|  |  | test_train_propagates_mode_to_bn_and_fake_quant |
| 等价类/边界值 | freeze_bn 冻结时不改动子模块；update_bn_stats 后恢复传播 | 已覆盖：test_train_frozen_bn_keeps_bn_frozen |
|  |  | test_train_with_freeze_bn_true_keeps_bn_frozen, test_update_bn_stats_reenables_child_propagation |
| 异常传参场景 | 缺少 qconfig 构造报错 | 已覆盖：test_init_without_qconfig_raises |
| 参数类型 | mode 为 bool，仅控制 training 开关 | 不适用 |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 传参与不传参 | train() 省略 mode 时采用默认值 True | 已覆盖：test_train_default_argument_enables_training |
| 空/非空 | 该融合模块要求 qconfig 且张量非空，无空输入语义 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上
  不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求量化输入且空间维度非空，空张量在形状校验阶段即报错，无独立可断言
  语义，故不单列。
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
from torch.ao.nn.intrinsic.qat.modules.linear_fused import LinearBn1d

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


def _make_module(**kwargs):
    qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    return LinearBn1d(4, 3, qconfig=qconfig, **kwargs)


def _probe():
    return _make_module()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLinearfusedLinearBn1dTrainUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.qat.modules.linear_fused.LinearBn1d.train."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(None)

    def test_train_false_sets_training_false(self):
        module = _make_module()
        returned = module.train(False)
        self.assertIs(returned, module)
        self.assertFalse(module.training)
        self.assertFalse(module.bn.training)

    def test_train_true_sets_training_true(self):
        module = _make_module()
        module.train(False)
        module.train(True)
        self.assertTrue(module.training)
        self.assertTrue(module.bn.training)

    def test_train_propagates_mode_to_bn_and_fake_quant(self):
        """train(mode) propagates to every child when BN is not frozen."""
        module = _make_module()
        self.assertFalse(module.freeze_bn, "a fresh module must have BN unfrozen")
        module.train(False)
        # Both children (BatchNorm and the weight FakeQuant) must follow mode.
        self.assertFalse(module.bn.training)
        self.assertFalse(module.weight_fake_quant.training)
        module.train(True)
        self.assertTrue(module.bn.training)
        self.assertTrue(module.weight_fake_quant.training)

    def test_train_frozen_bn_keeps_bn_frozen(self):
        module = _make_module()
        module.freeze_bn_stats()
        self.assertTrue(module.freeze_bn)
        self.assertFalse(module.bn.training)
        module.train(True)
        self.assertTrue(module.training)
        self.assertFalse(module.bn.training)

    def test_train_with_freeze_bn_true_keeps_bn_frozen(self):
        """A module built with freeze_bn=True never unfreezes BN via train()."""
        module = _make_module(freeze_bn=True)
        self.assertTrue(module.freeze_bn)
        self.assertFalse(module.bn.training)
        returned = module.train(True)
        self.assertIs(returned, module)
        # The module flag flips, but the frozen BN stays in eval mode.
        self.assertTrue(module.training)
        self.assertFalse(module.bn.training)

    def test_update_bn_stats_reenables_child_propagation(self):
        """After update_bn_stats, train() propagates to children again."""
        module = _make_module()
        module.freeze_bn_stats()
        module.train(True)
        self.assertFalse(module.bn.training, "frozen BN must not follow train(True)")
        # Unfreezing must restore the propagation contract.
        module.update_bn_stats()
        self.assertFalse(module.freeze_bn)
        self.assertTrue(module.bn.training)
        module.train(False)
        self.assertFalse(module.training)
        self.assertFalse(module.bn.training,
                         "unfrozen BN must follow train(False) again")

    def test_init_without_qconfig_raises(self):
        with self.assertRaises(AssertionError):
            LinearBn1d(4, 3)

    def test_train_default_argument_enables_training(self):
        """train() with no argument defaults to mode=True and enables training."""
        module = _make_module()
        module.train(False)
        returned = module.train()
        self.assertIs(returned, module)
        self.assertTrue(module.training)
        self.assertTrue(module.bn.training)


if __name__ == "__main__":
    run_tests()
