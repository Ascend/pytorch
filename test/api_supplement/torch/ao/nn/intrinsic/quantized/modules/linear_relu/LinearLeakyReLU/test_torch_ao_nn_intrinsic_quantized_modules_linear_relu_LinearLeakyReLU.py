# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.nn.intrinsic.quantized.modules.linear_relu.LinearLeakyReLU 接口功能正确性
API 名称：torch.ao.nn.intrinsic.quantized.modules.linear_relu.LinearLeakyReLU
API 签名：LinearLeakyReLU(in_features, out_features, negative_slope, bias=True, dtype=torch.qint8)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 基础调用 | 构造融合线性模块并校验类型/名称 | 已覆盖：test_construct_returns_expected_type |
| 正常传参场景 | 融合浮点模块绑定、前向形状/dtype/device | 已覆盖：test_float_module_attribute_is_intrinsic |
|  |  | test_forward_output_shape_and_dtype, test_forward_output_device_is_cpu |
| 构造不变量 | in/out features、negative_slope、权重/偏置形状与权重 dtype | 已覆盖：test_construct_stores_in_out_features |
|  |  | test_construct_stores_negative_slope, test_construct_weight_and_bias_shapes |
|  |  | test_construct_weight_is_qint8_per_tensor_affine |
| 可选参数 | bias=True vs bias=False、默认 scale/zero_point | 已覆盖：test_construct_bias_disabled_yields_none |
|  |  | test_construct_default_scale_and_zero_point |
| 等价类/边界值 | 多输入 shape（1D/2D/3D）、in_features 不匹配 | 已覆盖：test_forward_accepts_batched_and_multi_dim_shapes |
|  |  | test_forward_rejects_mismatched_in_features |
| 量化参数 | 输出 scale/zero_point 取自模块缓冲 | 已覆盖：test_forward_output_uses_module_scale_and_zero_point |
| 激活契约 | LeakyReLU 负值截断、与浮点 LeakyReLU 参考逐元素一致 | 已覆盖：test_forward_clamps_negatives_to_lower_bound |
|  |  | test_forward_matches_leaky_relu_golden |
| from_float | 转换产生正确类、读取 negative_slope、可前向 | 已覆盖：test_from_float_returns_linear_leaky_relu |
|  |  | test_from_float_picks_up_negative_slope, test_from_float_result_runs_forward |
| from_reference | 由参考模块转换、读取 negative_slope、可前向、list 容器 | 已覆盖：test_from_reference_returns_linear_leaky_relu |
|  |  | test_from_reference_sets_scale_and_zero_point, test_from_reference_picks_up_negative_slope |
|  |  | test_from_reference_result_runs_forward, test_from_reference_accepts_list_container |
| 异常传参场景 | 非量化输入 / 错类型 / 空或非下标容器 / 缺 negative_slope 激活 | 已覆盖：test_forward_rejects_non_quantized_input |
|  |  | test_from_float_rejects_non_fused_module, test_from_reference_rejects_empty_module_tuple |
|  |  | test_from_reference_rejects_non_subscriptable, test_from_reference_rejects_activation_without_negative_slope |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 混合设备类型 | 多 Tensor 异构设备输入 | 未覆盖，原因见下 |

未覆盖项及原因：
- 混合设备类型：量化融合模块仅由 CPU 量化后端（onednn/qnnpack/fbgemm）提供内核，NPU/CUDA 上不存在对应执行路径，无法构造异构设备输入。
- 空/非空：该融合模块要求输入最后一维与 in_features 对应，空张量无独立可断言语义，故不单列。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：量化融合模块只在 CPU 量化后端执行，无 NPU/CUDA 数值对照路径，
     故本用例不做 CPU/NPU Golden 对照；数值契约以同设备上的浮点 Linear+LeakyReLU 参考路径为基准。
     另注：linear_leaky_relu / linear_tanh 仅由 onednn 引擎提供内核，本用例通过 probe 探测可选引擎。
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
from torch.ao.nn.intrinsic.quantized.modules.linear_relu import LinearLeakyReLU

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


_FORWARD_SHAPES = [(4,), (2, 4), (2, 2, 4)]
_WEIGHT_QPARAMS = {"qscheme": torch.per_tensor_affine, "dtype": torch.qint8, "scale": 0.1, "zero_point": 0}
_LEAKY_WEIGHT = [[0.5, -0.3, 0.2, 0.1], [0.4, 0.6, -0.7, 0.2], [-0.1, 0.2, 0.3, -0.4]]
_LEAKY_BIAS = [0.05, -0.1, 0.2]


def _build_reference(weight=None, bias=None):
    reference = torch.ao.nn.quantized.reference.Linear(4, 3, weight_qparams=_WEIGHT_QPARAMS)
    if weight is not None:
        with torch.no_grad():
            reference.weight.copy_(torch.tensor(weight, dtype=torch.float32))
    if bias is not None:
        with torch.no_grad():
            reference.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    return reference


def _build_float_fused(negative_slope=0.01):
    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.ao.nn.intrinsic.LinearLeakyReLU(
                torch.nn.Linear(4, 3), torch.nn.LeakyReLU(negative_slope)
            )

        def forward(self, x):
            return self.fc(x)

    net = _Net().eval()
    net.qconfig = torch.ao.quantization.get_default_qconfig(torch.backends.quantized.engine)
    prepared = torch.ao.quantization.prepare(net)
    prepared(torch.randn(2, 4))
    return prepared.fc


def _leaky_relu_golden(module, reference, q_input):
    """Reference fused result: float Linear+LeakyReLU on the dequantized input, requantized."""
    x = q_input.dequantize()
    weight = reference.get_quantized_weight().dequantize()
    y = torch.nn.functional.leaky_relu(
        torch.nn.functional.linear(x, weight, reference.bias), float(module.negative_slope)
    )
    return torch.quantize_per_tensor(y, float(module.scale), int(module.zero_point), torch.quint8)


def _probe():
    module = LinearLeakyReLU(4, 3, 0.01)
    module(_quantize(torch.randn(2, 4)))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLinearreluLinearLeakyReLUUt(TestCase):
    """Functional tests for torch.ao.nn.intrinsic.quantized.modules.linear_relu.LinearLeakyReLU."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        _use_quantized_engine(_probe)

    def test_construct_returns_expected_type(self):
        module = LinearLeakyReLU(4, 3, 0.01)
        self.assertIsInstance(module, LinearLeakyReLU)
        self.assertIsInstance(module, torch.ao.nn.quantized.Linear)
        self.assertEqual(module._get_name(), "QuantizedLinearLeakyReLU")

    def test_float_module_attribute_is_intrinsic(self):
        self.assertIs(LinearLeakyReLU._FLOAT_MODULE, torch.ao.nn.intrinsic.LinearLeakyReLU)

    def test_construct_stores_in_out_features(self):
        """Constructor keeps the requested in/out feature counts."""
        module = LinearLeakyReLU(8, 5, 0.1)
        self.assertEqual(module.in_features, 8)
        self.assertEqual(module.out_features, 5)

    def test_construct_stores_negative_slope(self):
        """The fused activation slope is stored verbatim on the module."""
        self.assertEqual(LinearLeakyReLU(4, 3, 0.25).negative_slope, 0.25)

    def test_construct_weight_and_bias_shapes(self):
        """Default construction exposes weight (out, in) and bias (out,)."""
        module = LinearLeakyReLU(4, 3, 0.1)
        self.assertEqual(tuple(module.weight().shape), (3, 4))
        self.assertEqual(tuple(module.bias().shape), (3,))

    def test_construct_weight_is_qint8_per_tensor_affine(self):
        """Weight used by the quantized kernel is per-tensor affine qint8."""
        module = LinearLeakyReLU(4, 3, 0.1)
        self.assertEqual(module.weight().dtype, torch.qint8)
        self.assertEqual(module.weight().qscheme(), torch.per_tensor_affine)

    def test_construct_bias_disabled_yields_none(self):
        """Passing bias=False leaves the fused module without a bias tensor."""
        module = LinearLeakyReLU(4, 3, 0.1, bias=False)
        self.assertIsNone(module.bias())

    def test_construct_default_scale_and_zero_point(self):
        """A directly constructed module defaults to scale 1.0 / zero_point 0."""
        module = LinearLeakyReLU(4, 3, 0.1)
        self.assertAlmostEqual(float(module.scale), 1.0, places=6)
        self.assertEqual(int(module.zero_point), 0)

    def test_forward_output_shape_and_dtype(self):
        """Direct forward emits a quint8 tensor with (batch, out_features)."""
        module = LinearLeakyReLU(4, 3, 0.01)
        out = module(_quantize(torch.randn(2, 4)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertTrue(out.is_quantized)
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_forward_accepts_batched_and_multi_dim_shapes(self):
        """Forward maps the leading dims and in_features onto out_features."""
        module = LinearLeakyReLU(4, 3, 0.01)
        for shape in list(_FORWARD_SHAPES):
            out = module(_quantize(torch.randn(*shape)))
            self.assertEqual(tuple(out.shape), (shape[:-1] + (3,)), f"shape mismatch for {shape}")

    def test_forward_output_device_is_cpu(self):
        """The quantized kernel executes on CPU, so the output device is cpu."""
        module = LinearLeakyReLU(4, 3, 0.01)
        self.assertEqual(module(_quantize(torch.randn(2, 4))).device.type, "cpu")

    def test_forward_output_uses_module_scale_and_zero_point(self):
        """The output tensor carries the module scale/zero_point buffers."""
        module = LinearLeakyReLU(4, 3, 0.01)
        module.scale = 0.05
        module.zero_point = 3
        out = module(_quantize(torch.randn(2, 4)))
        self.assertAlmostEqual(out.q_scale(), 0.05, places=6)
        self.assertEqual(out.q_zero_point(), 3)

    def test_forward_rejects_non_quantized_input(self):
        """A float (non-quantized) input has no matching kernel and must fail."""
        module = LinearLeakyReLU(4, 3, 0.01)
        with self.assertRaises((RuntimeError, NotImplementedError)):
            module(torch.randn(2, 4))

    def test_forward_rejects_mismatched_in_features(self):
        """An input whose last dim differs from in_features must fail."""
        module = LinearLeakyReLU(4, 3, 0.01)
        with self.assertRaises(RuntimeError):
            module(_quantize(torch.randn(2, 5)))

    def test_forward_clamps_negatives_to_lower_bound(self):
        """All-negative pre-activations quantize to the zero code with zero_point 0."""
        negative_weight = [[-1.0, -1.0, -1.0, -1.0] for _ in range(3)]
        reference = _build_reference(weight=negative_weight, bias=[0.0, 0.0, 0.0])
        module = LinearLeakyReLU.from_reference([reference, torch.nn.LeakyReLU(0.5)], 0.05, 0)
        out = module(_quantize(torch.ones(2, 4), 0.05, 0))
        self.assertTrue(bool((out.int_repr() == 0).all()))

    def test_forward_matches_leaky_relu_golden(self):
        """Fused forward equals LeakyReLU(Linear(x)) on the dequantized input, requantized."""
        reference = _build_reference(weight=_LEAKY_WEIGHT, bias=_LEAKY_BIAS)
        module = LinearLeakyReLU.from_reference([reference, torch.nn.LeakyReLU(0.1)], 0.05, 0)
        q_input = _quantize(torch.randn(2, 4))
        out = module(q_input)
        golden = _leaky_relu_golden(module, reference, q_input)
        self.assertTrue(torch.equal(out.int_repr(), golden.int_repr()))

    def test_from_reference_returns_linear_leaky_relu(self):
        """from_reference on a (reference Linear, LeakyReLU) container yields the module."""
        module = LinearLeakyReLU.from_reference([_build_reference(), torch.nn.LeakyReLU(0.01)], 0.05, 0)
        self.assertIsInstance(module, LinearLeakyReLU)
        self.assertEqual(tuple(module.weight().shape), (3, 4))

    def test_from_reference_sets_scale_and_zero_point(self):
        """Non-default output scale/zero_point are stored verbatim."""
        module = LinearLeakyReLU.from_reference([_build_reference(), torch.nn.LeakyReLU(0.01)], 0.1, 3)
        self.assertAlmostEqual(float(module.scale), 0.1, places=6)
        self.assertEqual(int(module.zero_point), 3)

    def test_from_reference_picks_up_negative_slope(self):
        """The activation slope is read from the reference LeakyReLU module."""
        module = LinearLeakyReLU.from_reference([_build_reference(), torch.nn.LeakyReLU(0.25)], 0.05, 0)
        self.assertAlmostEqual(module.negative_slope, 0.25, places=6)

    def test_from_reference_result_runs_forward(self):
        module = LinearLeakyReLU.from_reference([_build_reference(), torch.nn.LeakyReLU(0.01)], 0.05, 0)
        out = module(_quantize(torch.randn(2, 4)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_from_reference_accepts_list_container(self):
        """A list (not just a tuple) is a valid (Linear, LeakyReLU) container."""
        module = LinearLeakyReLU.from_reference([_build_reference(), torch.nn.LeakyReLU(0.2)], 0.05, 0)
        self.assertIsInstance(module, LinearLeakyReLU)
        self.assertAlmostEqual(module.negative_slope, 0.2, places=6)

    def test_from_reference_rejects_empty_module_tuple(self):
        """An empty module tuple raises IndexError during conversion."""
        with self.assertRaises(IndexError):
            LinearLeakyReLU.from_reference((), 0.05, 0)

    def test_from_reference_rejects_non_subscriptable(self):
        """A non-subscriptable reference raises TypeError at ref_mod[0]."""
        with self.assertRaises(TypeError):
            LinearLeakyReLU.from_reference(_build_reference(), 0.05, 0)

    def test_from_reference_rejects_activation_without_negative_slope(self):
        """An activation lacking negative_slope (e.g. Tanh) raises AttributeError."""
        with self.assertRaises(AttributeError):
            LinearLeakyReLU.from_reference([_build_reference(), torch.nn.Tanh()], 0.05, 0)

    def test_from_float_returns_linear_leaky_relu(self):
        """from_float on a prepared fused LinearLeakyReLU yields the quantized module."""
        module = LinearLeakyReLU.from_float(_build_float_fused())
        self.assertIsInstance(module, LinearLeakyReLU)
        self.assertEqual(tuple(module.weight().shape), (3, 4))

    def test_from_float_picks_up_negative_slope(self):
        """from_float carries the fused activation slope into the quantized module."""
        module = LinearLeakyReLU.from_float(_build_float_fused(negative_slope=0.2))
        self.assertAlmostEqual(module.negative_slope, 0.2, places=6)
        self.assertGreater(float(module.scale), 0.0)

    def test_from_float_result_runs_forward(self):
        module = LinearLeakyReLU.from_float(_build_float_fused())
        out = module(_quantize(torch.randn(2, 4)))
        self.assertEqual(out.dtype, torch.quint8)
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_from_float_rejects_non_fused_module(self):
        """A plain float module is rejected by the fused type assertion."""
        with self.assertRaises(AssertionError):
            LinearLeakyReLU.from_float(torch.nn.Linear(4, 3))


if __name__ == "__main__":
    run_tests()
