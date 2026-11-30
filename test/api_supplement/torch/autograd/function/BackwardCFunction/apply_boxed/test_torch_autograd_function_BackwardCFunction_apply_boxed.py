# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.BackwardCFunction.apply_boxed 接口功能正确性
API 名称：torch.autograd.function.BackwardCFunction.apply_boxed
API 签名：apply_boxed(self, *args) -> Any

源码契约（torch v2.15.0 torch/autograd/function.py:454-460 与
torch/csrc/autograd/python_function.cpp:183-208）：
- apply_boxed 将 args 原样透传给用户 backward（self._get_user_fn()(self, *args)），
  自身不做任何 box/解包；
- 当自定义 Function 设 boxed_grads_call=True 时，C++ 引擎以单个可变 list 参数
  调用 apply_boxed，backward 收到 grads 列表（区别于默认路径的逐个位置参数）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | grads 列表空/非空由引擎保证（2 输出非空）| 已覆盖（engine_backward_receives_  |
|              |                                        | single_list 断言 len==2）          |
| 枚举选项     | boxed_grads_call 仅 True/False 两态    | 已覆盖（default_flag_uses_apply    |
|              |                                        | 对照 boxed 路径）                  |
| 参数类型     | grads 为 list[Tensor]                  | 已覆盖（apply_boxed_forwards_args_ |
|              |                                        | unchanged 断言 list 恒等）         |
| 传参与不传参 | 引擎传参与直接调用 grad_fn.apply_boxed | 已覆盖（apply_boxed_* 两种入口）   |
| 等价类/边界  | 单输出（1 元素列表）vs 多输出（2 元素）| 已覆盖（flat_grads 边界与          |
|              |                                        | engine_single_list 多元素）        |
| 正常传参     | boxed 路径梯度数值正确（x.grad=5）     | 已覆盖（engine_* 数值 assert_close）|
| 异常传参     | apply_boxed 不校验参数形态（透传语义）| 不适用（无定义的异常路径，透传即   |
|              |                                        | 契约，见 apply_boxed_forwards_*)   |
| 混合设备类型 | 设备张量走 boxed 引擎路径              | 已覆盖（engine_boxed_on_device，   |
|              |                                        | 需加速器守卫）                     |

未覆盖项及原因：
- 未覆盖：apply_boxed 与 vjp 双实现冲突路径（_get_user_fn 抛 RuntimeError）。
  该守卫属于 _get_user_fn 而非 apply_boxed 本体，在本 API 文件不重复覆盖。

注意：backward 中返回的梯度形状/dtype 由输入推导（zeros_like 等），禁止硬编码。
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

# backward 收到的梯度记录（staticmethod 无法访问 self，使用模块级记录并在
# setUp 中清空，避免用例间串扰）。
_BOXED_RECORD = []
_PLAIN_RECORD = []


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestBackwardCFunctionApplyBoxed(TestCase):
    """Test cases for BackwardCFunction.apply_boxed (boxed grads contract)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        _BOXED_RECORD.clear()
        _PLAIN_RECORD.clear()

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor boxed backward requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_engine_backward_receives_single_list(self):
        """boxed_grads_call=True: the engine calls apply_boxed, so backward
        receives one mutable list holding one grad per output."""
        class BoxedMultiOut(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, grads):
                _BOXED_RECORD.append(grads)
                (x,) = ctx.saved_tensors
                return grads[0] * 2 + grads[1] * 3

        x = torch.randn(4, requires_grad=True)
        a, b = BoxedMultiOut.apply(x)
        (a.sum() + b.sum()).backward()
        self.assertEqual(len(_BOXED_RECORD), 1)
        self.assertIsInstance(_BOXED_RECORD[0], list)
        self.assertEqual(len(_BOXED_RECORD[0]), 2)
        # d/da = 2, d/db = 3, both grads are ones -> x.grad == 5
        expected = torch.full_like(x, 5.0)
        torch.testing.assert_close(x.grad, expected)

    def test_grad_fn_apply_boxes_grads_into_list(self):
        """grad_fn.apply() with boxed_grads_call=True boxes the grads into a
        list before reaching backward (python-side path of apply)."""
        class BoxedSingle(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grads):
                _BOXED_RECORD.append(grads)
                return grads[0]

        x = torch.randn(4, requires_grad=True)
        out = BoxedSingle.apply(x)
        ret = out.grad_fn.apply(torch.ones(4))
        self.assertEqual(len(_BOXED_RECORD), 1)
        self.assertIsInstance(_BOXED_RECORD[0], list)
        torch.testing.assert_close(ret, torch.ones(4))

    def test_apply_boxed_forwards_args_unchanged(self):
        """apply_boxed passes args through verbatim: the exact list object
        reaches backward (no re-boxing, unlike apply)."""
        class BoxedSingle(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grads):
                _BOXED_RECORD.append(grads)
                return grads[0] * 2

        x = torch.randn(4, requires_grad=True)
        out = BoxedSingle.apply(x)
        passed = [torch.ones(4), torch.ones(4) * 2]
        ret = out.grad_fn.apply_boxed(passed)
        # The very same list object arrives in backward.
        self.assertEqual(len(_BOXED_RECORD), 1)
        self.assertIs(_BOXED_RECORD[0], passed)
        self.assertIs(_BOXED_RECORD[0][0], passed[0])
        # backward returns grads[0] * 2 -> numeric assertion on the return.
        torch.testing.assert_close(ret, torch.full((4,), 2.0))

    def test_apply_boxed_flat_grad_not_wrapped(self):
        """A bare tensor passed to apply_boxed reaches backward unwrapped,
        proving apply_boxed itself never boxes (contrast with apply)."""
        class BoxedSingle(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grads):
                _BOXED_RECORD.append(grads)
                return grads

        x = torch.randn(4, requires_grad=True)
        out = BoxedSingle.apply(x)
        ret = out.grad_fn.apply_boxed(torch.full((4,), 3.0))
        self.assertEqual(len(_BOXED_RECORD), 1)
        self.assertIsInstance(_BOXED_RECORD[0], torch.Tensor)
        torch.testing.assert_close(ret, torch.full((4,), 3.0))

    def test_default_flag_uses_plain_apply_path(self):
        """Default boxed_grads_call=False: the engine calls apply, backward
        receives individual positional grads, not a list."""
        class PlainMultiOut(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, *grads):
                _PLAIN_RECORD.append(grads)
                (x,) = ctx.saved_tensors
                return grads[0] * 2 + grads[1] * 3

        self.assertIs(PlainMultiOut.boxed_grads_call, False)
        x = torch.randn(4, requires_grad=True)
        a, b = PlainMultiOut.apply(x)
        (a.sum() + b.sum()).backward()
        self.assertEqual(len(_PLAIN_RECORD), 1)
        received = _PLAIN_RECORD[0]
        self.assertNotIsInstance(received, list)
        self.assertEqual(len(received), 2)
        torch.testing.assert_close(x.grad, torch.full_like(x, 5.0))

    def test_engine_boxed_on_device(self):
        """The boxed engine path yields correct gradients for device tensors."""
        self._require_accelerator()

        class BoxedMultiOut(torch.autograd.Function):
            boxed_grads_call = True

            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, grads):
                _BOXED_RECORD.append(grads)
                (x,) = ctx.saved_tensors
                return grads[0] * 2 + grads[1] * 3

        x = torch.randn(4, device=self.device_name, requires_grad=True)
        a, b = BoxedMultiOut.apply(x)
        (a.sum() + b.sum()).backward()
        self.assertIsInstance(_BOXED_RECORD[0], list)
        torch.testing.assert_close(x.grad, torch.full_like(x, 5.0))


if __name__ == "__main__":
    run_tests()
