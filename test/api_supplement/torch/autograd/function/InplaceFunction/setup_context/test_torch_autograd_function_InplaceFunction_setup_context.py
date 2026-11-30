# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.InplaceFunction.setup_context 接口功能正确性
API 名称：torch.autograd.function.InplaceFunction.setup_context
API 签名：setup_context(ctx, inputs, output) -> Any（staticmethod，自 _SingleLevelFunction 继承）

源码契约（torch v2.15.0 torch/autograd/function.py:542-557、765-766）：
- 基类 setup_context 未实现，直接调用抛 NotImplementedError("setup_context
  is not implemented.")；
- 两种 forward 定义方式互斥：usage-1 在 static forward(ctx, ...) 内自管 ctx
  （基类 setup_context 不会被调用）；usage-2 在 static forward(*args) 之外
  覆写 setup_context(ctx, inputs, output)，引擎在 forward 后以真实入参元组
  与 forward 返回值调用它（_is_setup_context_defined 判定）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | inputs 元组非空（真实 apply 入参）     | 已覆盖（setup_context_receives_   |
|              |                                        | inputs_and_output 记录断言）       |
| 枚举选项     | usage-1 / usage-2 两种定义形态         | 已覆盖（combined_style_skips、    |
|              |                                        | separate_style 两组对照）          |
| 参数类型     | (ctx, inputs: tuple, output) 三参形态  | 已覆盖（separate_style 记录类型）  |
| 传参与不传参 | 覆写 setup_context vs 不覆写           | 已覆盖（基类调用抛错 vs 覆写生效）|
| 等价类/边界  | usage-1 下基类 setup_context 不触发    | 已覆盖（combined_style_skips_     |
|              |                                        | setup_context，成功即证明）        |
| 正常传参     | setup_context 保存的量支撑真实反向，   | 已覆盖（gradient_numeric_*，       |
|              | 梯度数值正确                           | assert_close）                     |
| 异常传参     | 直接调用基类抛 NotImplementedError     | 已覆盖（base_setup_context_raises）|
| 混合设备类型 | 设备张量走 usage-2 全流程              | 已覆盖（setup_context_flow_on_    |
|              |                                        | device，需加速器守卫）             |

未覆盖项及原因：
- 未覆盖：usage-1 与 usage-2 同时定义时的行为（forward 首参形态与引擎判定
  的组合在源码中未定义明确优先级文档，构造该形态属未定义行为，不做用例）。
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
    # TestCase. All tensor comparisons here use torch.testing.assert_close
    # on tensors created from self.device_name, so the fallback is safe:
    # accelerator-only cases are guarded and skip on a CPU-only box.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# setup_context 调用记录：(ctx, inputs, output)，setUp 清空。
_CALL_RECORD = []


class _MulFn(torch.autograd.function.InplaceFunction):
    """usage-2 style Function: ctx-less forward + explicit setup_context."""

    @staticmethod
    def forward(x, y):
        return x * y

    @staticmethod
    def setup_context(ctx, inputs, output):
        _CALL_RECORD.append((ctx, inputs, output))
        ctx.save_for_backward(inputs[0], inputs[1])
        ctx.scale = 1.0

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        return grad_output * y * ctx.scale, grad_output * x * ctx.scale


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInplaceFunctionSetupContext(TestCase):
    """Contracts of the separate setup_context definition style."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        _CALL_RECORD.clear()

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor setup_context flow requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_base_setup_context_raises(self):
        """Calling the inherited base setup_context directly raises
        NotImplementedError with the documented message."""
        fn = torch.autograd.function
        with self.assertRaisesRegex(NotImplementedError,
                                    "setup_context is not implemented"):
            fn.InplaceFunction.setup_context(None, (), None)

    def test_setup_context_receives_inputs_and_output(self):
        """The engine calls the overridden setup_context exactly once with the
        real inputs tuple and forward's return value."""
        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        out = _MulFn.apply(x, y)
        self.assertEqual(len(_CALL_RECORD), 1)
        ctx, inputs, recorded_out = _CALL_RECORD[0]
        self.assertIsInstance(inputs, tuple)
        self.assertEqual(len(inputs), 2)
        self.assertIs(inputs[0], x)
        self.assertIs(inputs[1], y)
        self.assertIs(recorded_out, out)
        self.assertIsInstance(ctx, torch.autograd.function.BackwardCFunction)

    def test_gradient_numeric_separate_style(self):
        """Gradients through the setup_context flow are numerically correct:
        out = x * y -> grad_x = y, grad_y = x."""
        x = torch.full((3,), 2.0, requires_grad=True)
        y = torch.full((3,), 5.0, requires_grad=True)
        out = _MulFn.apply(x, y)
        torch.testing.assert_close(out, torch.full((3,), 10.0))
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full((3,), 5.0))
        torch.testing.assert_close(y.grad, torch.full((3,), 2.0))

    def test_ctx_attribute_visible_in_backward(self):
        """Non-tensor data stored on ctx in setup_context is readable in
        backward (ctx.scale multiplies the returned grads)."""
        class ScaledMul(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(x, y):
                return x * y

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.save_for_backward(inputs[0], inputs[1])
                ctx.scale = 3.0

            @staticmethod
            def backward(ctx, grad_output):
                x, y = ctx.saved_tensors
                return grad_output * y * ctx.scale, grad_output * x * ctx.scale

        x = torch.full((3,), 2.0, requires_grad=True)
        y = torch.full((3,), 5.0, requires_grad=True)
        ScaledMul.apply(x, y).sum().backward()
        torch.testing.assert_close(x.grad, torch.full((3,), 15.0))
        torch.testing.assert_close(y.grad, torch.full((3,), 6.0))

    def test_combined_style_skips_setup_context(self):
        """usage-1: forward(ctx, ...) self-manages the ctx; the (unimplemented)
        base setup_context is never invoked — a successful apply with correct
        gradients proves it."""
        class CombinedFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * torch.full_like(ctx.saved_tensors[0], 2.0)

        x = torch.full((4,), 3.0, requires_grad=True)
        out = CombinedFn.apply(x)
        self.assertEqual(len(_CALL_RECORD), 0)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_setup_context_flow_on_device(self):
        """usage-2 end-to-end flow with device tensors and correct gradients."""
        self._require_accelerator()
        x = torch.full((3,), 2.0, device=self.device_name, requires_grad=True)
        y = torch.full((3,), 5.0, device=self.device_name, requires_grad=True)
        out = _MulFn.apply(x, y)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full((3,), 5.0,
                                                      device=self.device_name))
        torch.testing.assert_close(y.grad, torch.full((3,), 2.0,
                                                      device=self.device_name))


if __name__ == "__main__":
    run_tests()
