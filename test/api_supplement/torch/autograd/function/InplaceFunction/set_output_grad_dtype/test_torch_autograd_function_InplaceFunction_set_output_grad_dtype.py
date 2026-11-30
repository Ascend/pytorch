# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.InplaceFunction.set_output_grad_dtype 接口功能正确性
API 名称：torch.autograd.function.InplaceFunction.set_output_grad_dtype
API 签名：set_output_grad_dtype(self, *dtypes: torch.dtype | None) -> None（自 FunctionCtx 继承）

源码契约（torch v2.15.0 torch/autograd/function.py:322-360）：
- InplaceFunction 未覆写该接口，直接继承 FunctionCtx 版本（同一函数对象）；
- 声明 torch.dtype 时引擎保证 backward 收到该 dtype 的梯度；None 为非可微
  输出的占位声明；不调用时使用 output 自身 dtype（默认）；
- 只能调用一次，二次调用抛 RuntimeError("set_output_grad_dtype can only be
  called once")。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 不声明（空）即默认 dtype 语义          | 已覆盖（default_uses_output_dtype）|
| 枚举选项     | torch.dtype / None 两种声明形态        | 已覆盖（none_placeholder_for_non_  |
|              |                                        | tensor_output）                    |
| 参数类型     | 继承身份（与 FunctionCtx 同一函数）    | 已覆盖（inherited_from_function_  |
|              |                                        | ctx assertIs）                     |
| 传参与不传参 | 调用声明 vs 不调用                     | 已覆盖（declared vs default 对照） |
| 等价类/边界  | 声明 output 自身 dtype 与默认等价      | 已覆盖（explicit_own_dtype_       |
|              |                                        | equivalent_to_default）            |
| 正常传参     | 声明 float64 后 backward 实收 float64  | 已覆盖（declared_dtype_received，  |
|              | 且 x.grad 数值正确                     | assert_close）                     |
| 异常传参     | 二次调用 RuntimeError                  | 已覆盖（second_call_raises）       |
| 混合设备类型 | 设备张量的 dtype 声明流                | 不适用（本类接口语义与设备无关，   |
|              |                                        | 引擎侧已在 BackwardCFunction 文件  |
|              |                                        | 覆盖设备路径）                     |

未覆盖项及原因：
- 未覆盖：声明个数不匹配 / 对非可微输出声明具体 dtype 的引擎负例——同一
  契约已在 BackwardCFunction.set_output_grad_dtype 文件覆盖（InplaceFunction
  走同一引擎路径），不重复构造。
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

# backward 收到的 grad_output 记录，setUp 清空。
_GRAD_RECORD = []


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInplaceFunctionSetOutputGradDtype(TestCase):
    """set_output_grad_dtype contract exercised on InplaceFunction subclasses."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not hasattr(torch.autograd.function.InplaceFunction,
                       "set_output_grad_dtype"):
            self.skipTest("set_output_grad_dtype requires torch >= 2.14 "
                          "(absent on InplaceFunction in this build)")
        _GRAD_RECORD.clear()

    def test_inherited_from_function_ctx(self):
        """InplaceFunction reuses FunctionCtx.set_output_grad_dtype verbatim."""
        fn = torch.autograd.function
        self.assertIs(fn.InplaceFunction.set_output_grad_dtype,
                      fn.FunctionCtx.set_output_grad_dtype)

    def test_declared_dtype_received_by_backward(self):
        """Declaring torch.float64 makes backward receive a float64 grad for
        a float32 output; the returned input grad stays numerically correct."""
        class CastFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                ctx.set_output_grad_dtype(torch.float64)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                _GRAD_RECORD.append(grad_output)
                (x,) = ctx.saved_tensors
                return (grad_output * torch.cos(x)).to(x.dtype)

        x = torch.randn(4, dtype=torch.float32, requires_grad=True)
        CastFn.apply(x).sum().backward()
        self.assertEqual(len(_GRAD_RECORD), 1)
        self.assertIs(_GRAD_RECORD[0].dtype, torch.float64)
        torch.testing.assert_close(x.grad, torch.cos(x))

    def test_none_placeholder_for_non_tensor_output(self):
        """None marks the gradient of the trailing non-Tensor output; backward
        receives None for it and the tensor grad keeps its dtype."""
        received = []

        class MixedFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                ctx.set_output_grad_dtype(torch.float32, None)
                return x.sin(), "flag"

            @staticmethod
            def backward(ctx, grad_output, grad_flag):
                received.append((grad_output, grad_flag))
                (x,) = ctx.saved_tensors
                return grad_output * torch.cos(x)

        x = torch.randn(4, requires_grad=True)
        out, _flag = MixedFn.apply(x)
        out.sum().backward()
        grad_output, grad_flag = received[0]
        self.assertIsNone(grad_flag)
        self.assertIs(grad_output.dtype, torch.float32)
        torch.testing.assert_close(x.grad, torch.cos(x))

    def test_default_uses_output_dtype(self):
        """Without a declaration backward receives the grad in the output's
        own dtype."""
        class DefaultFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                _GRAD_RECORD.append(grad_output)
                (x,) = ctx.saved_tensors
                return grad_output * torch.cos(x)

        x = torch.randn(4, dtype=torch.float32, requires_grad=True)
        DefaultFn.apply(x).sum().backward()
        self.assertIs(_GRAD_RECORD[0].dtype, torch.float32)
        torch.testing.assert_close(x.grad, torch.cos(x))

    def test_explicit_own_dtype_equivalent_to_default(self):
        """Declaring the output's own dtype explicitly is equivalent to the
        default (no cast happens)."""
        class ExplicitFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                out = x.sin()
                ctx.save_for_backward(x)
                ctx.set_output_grad_dtype(out.dtype)
                return out

            @staticmethod
            def backward(ctx, grad_output):
                _GRAD_RECORD.append(grad_output)
                (x,) = ctx.saved_tensors
                return grad_output * torch.cos(x)

        x = torch.randn(4, dtype=torch.float32, requires_grad=True)
        ExplicitFn.apply(x).sum().backward()
        self.assertIs(_GRAD_RECORD[0].dtype, torch.float32)
        torch.testing.assert_close(x.grad, torch.cos(x))

    def test_second_call_raises(self):
        """A second declaration inside the same Function raises RuntimeError."""
        class TwiceFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.set_output_grad_dtype(torch.float32)
                ctx.set_output_grad_dtype(torch.float64)
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * torch.cos(ctx.saved_tensors[0])

        x = torch.randn(4, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError,
                                    "set_output_grad_dtype can only be called once"):
            TwiceFn.apply(x)


if __name__ == "__main__":
    run_tests()
