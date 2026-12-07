# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.dynamic.modules.linear_relu.LinearReLU 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.dynamic.modules.linear_relu.LinearReLU
API 签名：LinearReLU(in_features, out_features, bias=True, dtype=torch.qint8)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 构造动态量化融合线性模块并校验类型/名称 | 已覆盖：test_construct_returns_expected_type |
| 正常传参场景 | 融合浮点模块绑定、前向形状/dtype | 已覆盖：test_float_module_attribute_is_intrinsic、test_forward_float_input_shape_and_dtype |
| 构造不变量 | in/out features、权重/偏置形状与权重 dtype | 已覆盖：test_in_out_features_attributes |
|  |  | test_construct_weight_and_bias_shapes, test_construct_weight_is_qint8_per_tensor_affine |
| 可选参数 | bias=True vs bias=False | 已覆盖：test_construct_weight_and_bias_shapes、test_construct_without_bias_has_none_bias |
| 等价类/边界值 | 多输入 shape（2D/3D） | 已覆盖：test_forward_accepts_batched_and_multi_dim_shapes |
| 输出 shape/dtype | 输出形状与输入 dtype 透传 | 已覆盖：test_forward_float_input_shape_and_dtype |
| from_float | 转换产生正确类并可前向 | 已覆盖：test_from_float_returns_linear_relu、test_from_float_result_runs_forward |
| from_reference | 由参考模块转换并可前向 | 已覆盖：test_from_reference_returns_linear_relu、test_from_reference_result_runs_forward |
| 参数容器形态 | list 容器同样有效 | 已覆盖：test_from_reference_accepts_list_container |
| 异常传参场景 | 非法 dtype / 非法输入维度或类型 / 缺 qconfig / 错类型 / 空或非下标容器 | 已覆盖：test_construct_rejects_unsupported_dtype |
|  |  | test_forward_invalid_ndim_raises, test_forward_rejects_non_float_dtype |
|  |  | test_from_float_rejects_module_without_qconfig, test_from_float_rejects_wrong_module_type |
|  |  | test_from_reference_rejects_empty_module_tuple, test_from_reference_rejects_non_subscriptable |
| 枚举选项 | dtype 枚举 qint8 / float16 | qint8 已覆盖；float16 未覆盖，原因见下 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（qnnpack/onednn/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- dtype 枚举 float16：当前可用的 CPU 量化引擎（qnnpack/onednn）均未提供 linear_prepack_fp16 内核，构造即报错，无法在本平台执行该分支，故仅覆盖 qint8 分支。
- 空/非空：动态量化模块要求输入最后一维与 in_features 对应，空张量无独立可断言语义，故不单列。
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
from torch.ao.nn.intrinsic.quantized.dynamic.modules.linear_relu import LinearReLU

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


_FORWARD_SHAPES = [(2, 4), (5, 4), (2, 3, 4), (1, 7, 4)]
_WEIGHT_QPARAMS = {"qscheme": torch.per_tensor_affine, "dtype": torch.qint8, "scale": 0.1, "zero_point": 0}


def _build_float_linear_relu():
    linear = torch.nn.Linear(4, 3)
    linear.qconfig = torch.ao.quantization.default_dynamic_qconfig
    fused = torch.ao.nn.intrinsic.LinearReLU(linear, torch.nn.ReLU())
    fused.qconfig = torch.ao.quantization.default_dynamic_qconfig
    return fused


def _build_reference():
    return torch.ao.nn.quantized.reference.Linear(4, 3, weight_qparams=_WEIGHT_QPARAMS)


def _probe():
    return LinearReLU(4, 3)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLinearreluLinearReLUUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.dynamic.modules.linear_relu.LinearReLU."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(None)

    def test_construct_returns_expected_type(self):
        module = LinearReLU(4, 3)
        self.assertIsInstance(module, LinearReLU)
        self.assertIsInstance(module, torch.ao.nn.quantized.dynamic.Linear)
        self.assertEqual(module._get_name(), "DynamicQuantizedLinearReLU")

    def test_float_module_attribute_is_intrinsic(self):
        self.assertIs(LinearReLU._FLOAT_MODULE, torch.ao.nn.intrinsic.LinearReLU)

    def test_in_out_features_attributes(self):
        """The constructed module exposes the requested in/out features."""
        module = LinearReLU(4, 3)
        self.assertEqual(module.in_features, 4)
        self.assertEqual(module.out_features, 3)

    def test_construct_weight_and_bias_shapes(self):
        """Default construction exposes weight (out, in) and bias (out,)."""
        module = LinearReLU(4, 3)
        self.assertEqual(tuple(module.weight().shape), (3, 4))
        self.assertEqual(tuple(module.bias().shape), (3,))

    def test_construct_weight_is_qint8_per_tensor_affine(self):
        """Dynamic weights are per-tensor affine qint8 by default."""
        module = LinearReLU(4, 3)
        self.assertEqual(module.weight().dtype, torch.qint8)
        self.assertEqual(module.weight().qscheme(), torch.per_tensor_affine)

    def test_construct_without_bias_has_none_bias(self):
        """bias=False builds a module whose bias() is None."""
        module = LinearReLU(4, 3, bias=False)
        self.assertIsNone(module.bias())

    def test_construct_rejects_unsupported_dtype(self):
        """A dtype outside {qint8, float16} is rejected at construction."""
        with self.assertRaises(RuntimeError):
            LinearReLU(4, 3, dtype=torch.float32)

    def test_forward_float_input_shape_and_dtype(self):
        """Dynamic quantized LinearReLU accepts float input and returns float32."""
        module = LinearReLU(4, 3)
        out = module(torch.randn(2, 4))
        self.assertEqual(tuple(out.shape), (2, 3))
        self.assertEqual(out.dtype, torch.float32)

    def test_forward_accepts_batched_and_multi_dim_shapes(self):
        """Forward maps the leading dims and in_features onto out_features."""
        module = LinearReLU(4, 3)
        for shape in list(_FORWARD_SHAPES):
            out = module(torch.randn(*shape))
            self.assertEqual(tuple(out.shape), (shape[:-1] + (3,)), f"shape mismatch for {shape}")

    def test_forward_invalid_ndim_raises(self):
        """A 1-D input has fewer than the required 2 dims and must fail."""
        module = LinearReLU(4, 3)
        with self.assertRaises(RuntimeError):
            module(torch.randn(4))

    def test_forward_rejects_non_float_dtype(self):
        """A non-float32 input dtype is rejected by the dynamic kernel."""
        module = LinearReLU(4, 3)
        with self.assertRaises(RuntimeError):
            module(torch.randn(2, 4, dtype=torch.float64))

    def test_from_float_returns_linear_relu(self):
        """from_float on a fused LinearReLU yields a LinearReLU module."""
        module = LinearReLU.from_float(_build_float_linear_relu())
        self.assertIsInstance(module, LinearReLU)
        self.assertEqual(tuple(module.weight().shape), (3, 4))

    def test_from_float_result_runs_forward(self):
        module = LinearReLU.from_float(_build_float_linear_relu())
        out = module(torch.randn(2, 4))
        self.assertEqual(tuple(out.shape), (2, 3))
        self.assertEqual(out.dtype, torch.float32)

    def test_from_float_rejects_module_without_qconfig(self):
        """A float module without a qconfig cannot be converted."""
        with self.assertRaises(AssertionError):
            LinearReLU.from_float(torch.nn.Linear(4, 3))

    def test_from_float_rejects_wrong_module_type(self):
        """A non-linear float module is rejected by the type assertion."""
        with self.assertRaises(AssertionError):
            LinearReLU.from_float(torch.nn.ReLU())

    def test_from_reference_returns_linear_relu(self):
        """from_reference on a reference linear (qint8) yields a LinearReLU."""
        module = LinearReLU.from_reference((_build_reference(),))
        self.assertIsInstance(module, LinearReLU)
        self.assertEqual(tuple(module.weight().shape), (3, 4))

    def test_from_reference_result_runs_forward(self):
        module = LinearReLU.from_reference((_build_reference(),))
        out = module(torch.randn(2, 4))
        self.assertEqual(tuple(out.shape), (2, 3))
        self.assertEqual(out.dtype, torch.float32)

    def test_from_reference_accepts_list_container(self):
        """A one-element list (not just a tuple) is a valid reference container."""
        module = LinearReLU.from_reference([_build_reference()])
        self.assertIsInstance(module, LinearReLU)

    def test_from_reference_rejects_empty_module_tuple(self):
        """An empty module tuple raises IndexError during conversion."""
        with self.assertRaises(IndexError):
            LinearReLU.from_reference(())

    def test_from_reference_rejects_non_subscriptable(self):
        """Passing the reference linear directly (not wrapped) raises TypeError."""
        with self.assertRaises(TypeError):
            LinearReLU.from_reference(_build_reference())


if __name__ == "__main__":
    run_tests()
