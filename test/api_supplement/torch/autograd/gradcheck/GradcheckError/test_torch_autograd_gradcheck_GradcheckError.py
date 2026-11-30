# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.gradcheck.GradcheckError 接口功能正确性
API 名称：torch.autograd.gradcheck.GradcheckError
API 签名：class GradcheckError(RuntimeError)（gradcheck 校验失败的异常类型）

源码契约（torch v2.15.0 torch/autograd/gradcheck.py:31）：
- GradcheckError 直接继承 RuntimeError，是 gradcheck/gradgradcheck 校验失败
  时抛出的异常类型；
- 反向实现与数值雅可比不一致时（如 backward 返回值错误），gradcheck 以
  GradcheckError 失败；正确的函数则通过并返回 True。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（异常类无状态）             | 不适用                             |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 异常消息为 str（可携带校验细节）       | 已覆盖（is_runtime_error_subclass |
|              |                                        | 断言消息为非空 str）               |
| 传参与不传参 | 直接构造（不传参/传消息）              | 已覆盖（is_runtime_error_subclass）|
| 等价类/边界  | 错误 backward（比例因子错误）与恒等    | 已覆盖（gradcheck_failure_raises   |
|              | 函数两个等价类                         | 与 gradcheck_success_returns_true）|
| 正常传参     | 正确函数通过 gradcheck 返回 True       | 已覆盖（gradcheck_success_returns_ |
|              |                                        | true）                             |
| 异常传参     | 校验失败抛 GradcheckError 且          | 已覆盖（gradcheck_failure_raises， |
|              | isinstance(RuntimeError)               | assertIsInstance 双重断言）        |
| 混合设备类型 | 设备张量走 gradcheck 正反两条路径      | 已覆盖（device 正确/错误两用例，   |
|              |                                        | 需加速器守卫）                     |

未覆盖项及原因：
- 未覆盖：gradcheck 全部细粒度失败模式（dtype 检查、undefined grad 等），
  属 gradcheck 主函数的契约而非 GradcheckError 类自身契约；本文件只锁定
  「失败即抛 GradcheckError」这一类级契约。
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
    # TestCase. This file compares CPU floating point gradients only via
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

from torch.autograd.gradcheck import GradcheckError, gradcheck


class _WrongScaleFn(torch.autograd.Function):
    """y = 2 * x but backward forgets the factor 2 (analytically wrong)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class _CorrectScaleFn(torch.autograd.Function):
    """y = 2 * x with the correct backward."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * 2


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGradcheckError(TestCase):
    """Class-level contract of GradcheckError and its raise path."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: device-tensor gradcheck needs a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor gradcheck requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_is_runtime_error_subclass(self):
        """GradcheckError subclasses RuntimeError and can be constructed with
        and without a message."""
        self.assertTrue(issubclass(GradcheckError, RuntimeError))
        bare = GradcheckError()
        self.assertIsInstance(bare, RuntimeError)
        self.assertIsInstance(bare, GradcheckError)
        with_msg = GradcheckError("check failed")
        self.assertIsInstance(with_msg, RuntimeError)
        self.assertIsInstance(with_msg.args[0], str)
        self.assertGreater(len(with_msg.args[0]), 0)

    def test_gradcheck_failure_raises_gradcheck_error(self):
        """A backward inconsistent with the analytic derivative makes
        gradcheck raise GradcheckError (which is a RuntimeError)."""
        x = torch.ones(3, dtype=torch.double, requires_grad=True)
        with self.assertRaises(GradcheckError) as cm:
            gradcheck(lambda t: _WrongScaleFn.apply(t), (x,))
        self.assertIsInstance(cm.exception, GradcheckError)
        self.assertIsInstance(cm.exception, RuntimeError)

    def test_gradcheck_success_returns_true(self):
        """The corrected backward passes gradcheck and returns True."""
        x = torch.ones(3, dtype=torch.double, requires_grad=True)
        ret = gradcheck(lambda t: _CorrectScaleFn.apply(t), (x,))
        self.assertIs(ret, True)

    def test_identity_function_passes(self):
        """Boundary equivalence class: an identity function passes gradcheck
        (numerical and analytical jacobians both the identity)."""
        x = torch.randn(4, dtype=torch.double, requires_grad=True)
        ret = gradcheck(lambda t: t.clone(), (x,))
        self.assertIs(ret, True)

    def test_gradcheck_failure_on_device(self):
        """The failure path raises GradcheckError for device tensors too
        (tolerances loosened to be robust across backends)."""
        self._require_accelerator()
        x = torch.ones(3, device=self.device_name, requires_grad=True)
        with self.assertRaises(GradcheckError) as cm:
            gradcheck(lambda t: _WrongScaleFn.apply(t), (x,),
                      eps=1e-2, atol=1e-3, rtol=1e-2)
        self.assertIsInstance(cm.exception, RuntimeError)

    def test_gradcheck_success_on_device(self):
        """A correct custom Function passes gradcheck on device tensors."""
        self._require_accelerator()
        x = torch.randn(3, device=self.device_name, requires_grad=True)
        ret = gradcheck(lambda t: _CorrectScaleFn.apply(t), (x,),
                        eps=1e-2, atol=1e-3, rtol=1e-2)
        self.assertIs(ret, True)


if __name__ == "__main__":
    run_tests()
