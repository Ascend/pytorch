# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.gradcheck.get_numerical_jacobian_wrt_specific_input 接口功能正确性
API 名称：torch.autograd.gradcheck.get_numerical_jacobian_wrt_specific_input
API 签名：get_numerical_jacobian_wrt_specific_input(fn, input_idx, inputs, outputs, eps,
          input=None, is_forward_ad=False) -> tuple[torch.Tensor, ...]

源码契约（torch v2.15.0 torch/autograd/gradcheck.py:481-505、68-81、425-436）：
- 对指定输入 input_idx（或显式 input）逐元素做中心差分扰动，返回 N 个雅可比
  （N 为可微输出个数），每个雅可比形状为 (input.numel(), output.numel())，
  其中第 k 行是扰动第 k 个输入元素时输出的方向导数（JVP）；
- fn 以 (*inputs) 形式被调用，outputs 为预计算的输出元组（仅用于分配形状）；
- input.requires_grad 必须为 True，否则 AssertionError。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（雅可比张量按输出个数生成） | 已覆盖（multiple_outputs 返回      |
|              |                                        | 长度=输出数，逐个非空）            |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | input 无 requires_grad 时 AssertionError | 已覆盖（non_grad_input_raises）   |
| 传参与不传参 | input=None（取 inputs[input_idx]）vs   | 已覆盖（explicit_input_override    |
|              | 显式传 input                           | 与默认两种形态对照）               |
| 等价类/边界  | 线性（2x）/逐元素非线性（x^2）/多输出、| 已覆盖（linear、square、multiple、 |
|              | 多输入函数等价类                       | two_inputs_wrt_each）              |
| 正常传参     | 数值雅可比与解析值 assert_close        | 已覆盖（linear 为 2I、square 为    |
|              |                                        | diag(2x) 等精确对照）              |
| 异常传参     | requires_grad 前置条件 AssertionError  | 已覆盖（non_grad_input_raises）    |
| 混合设备类型 | 设备张量计算数值雅可比                 | 已覆盖（linear_on_device，需加速器 |
|              |                                        | 守卫）                             |

未覆盖项及原因：
- 未覆盖：is_forward_ad=True 前向 AD 路径（需构造 dual tensor 输入，语义属于
  forward-AD 契约）；未覆盖：复数输入（C->R Wirtinger 路径）；两者均为独立
  分支，超出本 API 的基础数值雅可比契约。
- 容差说明：linear_on_device 为 float32 数值微分，中心差分把 x±eps 的舍入
  误差放大 ulp(|x|)/(2*eps)（|x|~5、eps=1e-3 时约 5e-4），故该用例对照使用
  rtol=atol=1e-3（数值微分固有精度，非掩盖语义差异：任何导数尺度错误差异
  >= 1.0，远超该容差）；其余用例为 float64，仍用默认容差精确对照。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file compares CPU floating point jacobians only via
    # torch.testing.assert_close, so the fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

from torch.autograd.gradcheck import get_numerical_jacobian_wrt_specific_input


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGetNumericalJacobianWrtSpecificInput(TestCase):
    """Numerical jacobian contracts verified against closed-form values on
    small linear/quadratic functions."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: device-tensor jacobians need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor numerical jacobian requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_linear_two_times_identity(self):
        """y = 2 * x on a (2, 3) input: one jacobian of shape (6, 6) equal to
        2 * I."""
        x = torch.arange(6, dtype=torch.double).reshape(2, 3)
        x.requires_grad_()
        outputs = (2 * x,)
        jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: 2 * t, 0, (x,), outputs, 1e-3)
        self.assertIsInstance(jac, tuple)
        self.assertEqual(len(jac), 1)
        self.assertEqual(tuple(jac[0].shape), (6, 6))
        expected = 2.0 * torch.eye(6, dtype=torch.double)
        torch.testing.assert_close(jac[0], expected)

    def test_elementwise_square_diagonal(self):
        """y = x * x: the jacobian is diag(2 * x) (row k is 2*x_k at column
        k)."""
        x = torch.arange(6, dtype=torch.double).reshape(2, 3)
        x.requires_grad_()
        outputs = (x * x,)
        jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: t * t, 0, (x,), outputs, 1e-3)
        expected = torch.diag(2.0 * x.reshape(-1))
        torch.testing.assert_close(jac[0], expected)

    def test_multiple_outputs_one_jacobian_each(self):
        """fn returning (2x, 3x) yields two jacobians: 2 * I and 3 * I."""
        x = torch.arange(4, dtype=torch.double)
        x.requires_grad_()
        fn = lambda t: (2 * t, 3 * t)  # noqa: E731
        outputs = fn(x)
        jac = get_numerical_jacobian_wrt_specific_input(
            fn, 0, (x,), outputs, 1e-3)
        self.assertIsInstance(jac, tuple)
        self.assertEqual(len(jac), 2)
        torch.testing.assert_close(jac[0], 2.0 * torch.eye(4, dtype=torch.double))
        torch.testing.assert_close(jac[1], 3.0 * torch.eye(4, dtype=torch.double))

    def test_two_inputs_wrt_each(self):
        """fn(a, b) = 2a + 3b: jacobian wrt input 0 is 2 * I and wrt input 1
        is 3 * I (input_idx selects the perturbed input)."""
        a = torch.arange(4, dtype=torch.double)
        b = torch.arange(4, dtype=torch.double)
        a.requires_grad_()
        b.requires_grad_()
        fn = lambda p, q: 2 * p + 3 * q  # noqa: E731
        # outputs 必须是元组形态（与 API 的其它用例一致）：裸张量会被
        # _combine_jacobian_cols 逐元素迭代成标量槽位而报 expand 错误。
        outputs = (fn(a, b),)
        jac0 = get_numerical_jacobian_wrt_specific_input(
            fn, 0, (a, b), outputs, 1e-3)
        jac1 = get_numerical_jacobian_wrt_specific_input(
            fn, 1, (a, b), outputs, 1e-3)
        torch.testing.assert_close(jac0[0], 2.0 * torch.eye(4, dtype=torch.double))
        torch.testing.assert_close(jac1[0], 3.0 * torch.eye(4, dtype=torch.double))

    def test_explicit_input_override(self):
        """Passing input=... explicitly replaces inputs[input_idx]; with the
        same tensor the result equals the default path."""
        x = torch.arange(6, dtype=torch.double).reshape(2, 3)
        x.requires_grad_()
        outputs = (2 * x,)
        default_jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: 2 * t, 0, (x,), outputs, 1e-3)
        explicit_jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: 2 * t, 0, (x,), outputs, 1e-3, input=x)
        torch.testing.assert_close(explicit_jac[0], default_jac[0])
        torch.testing.assert_close(explicit_jac[0],
                                   2.0 * torch.eye(6, dtype=torch.double))

    def test_different_eps_still_exact_for_linear(self):
        """For a linear function the central difference is exact at any eps
        (eps is a required positional argument)."""
        x = torch.arange(4, dtype=torch.double)
        x.requires_grad_()
        jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: 2 * t, 0, (x,), (2 * x,), 1e-6)
        torch.testing.assert_close(jac[0], 2.0 * torch.eye(4, dtype=torch.double))

    def test_non_grad_input_raises(self):
        """The chosen input must have requires_grad=True, else AssertionError
        with the documented message."""
        x = torch.ones(2, 3, dtype=torch.double)
        outputs = (2 * x,)
        with self.assertRaisesRegex(AssertionError,
                                    "Expected input to have requires_grad=True"):
            get_numerical_jacobian_wrt_specific_input(
                lambda t: 2 * t, 0, (x,), outputs, 1e-3)

    def test_linear_on_device(self):
        """Device tensors: y = 2 * x yields 2 * I within a central-difference
        tolerance. On float32 the rounding of x +/- eps amplifies into the
        derivative estimate as ulp(|x|)/(2*eps) (~5e-4 for |x|~5, eps=1e-3),
        so rtol/atol=1e-3 is used; any semantic error (e.g. a wrong derivative
        scale differs by >= 1.0) still fails far above this tolerance."""
        self._require_accelerator()
        x = torch.arange(6, dtype=torch.float32, device=self.device_name)
        x.requires_grad_()
        outputs = (2 * x,)
        jac = get_numerical_jacobian_wrt_specific_input(
            lambda t: 2 * t, 0, (x,), outputs, 1e-3)
        expected = 2.0 * torch.eye(6, dtype=torch.float32,
                                   device=self.device_name)
        torch.testing.assert_close(jac[0], expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    run_tests()
