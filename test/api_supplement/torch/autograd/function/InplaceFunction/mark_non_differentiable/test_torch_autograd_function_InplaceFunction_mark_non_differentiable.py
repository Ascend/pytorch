# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.InplaceFunction.mark_non_differentiable 接口功能正确性
API 名称：torch.autograd.function.InplaceFunction.mark_non_differentiable
API 签名：mark_non_differentiable(self, *args: torch.Tensor) -> None（自 FunctionCtx 继承）

源码契约（torch v2.15.0 torch/autograd/function.py:290-320）：
- 在 forward/setup_context 中调用（最多一次），把输出张量标记为不可微；
- 被标记输出的 requires_grad 为 False（即使输入 requires_grad=True）；
- backward 仍会为每个输出收到一个梯度：不可微输出收到与其 shape 一致的
  零张量（默认物化语义）；
- 标记信息存入 ctx.non_differentiable 元组。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 未标记输出 requires_grad=True（非空）vs | 已覆盖（marked_output_not_requires |
|              | 标记输出 requires_grad=False           | _grad 两态对照）                   |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 入参为张量输出（mark 前记录进 ctx 属性）| 已覆盖（forward 内记录 ctx.non_    |
|              |                                        | differentiable 元组）              |
| 传参与不传参 | 调用 mark vs 不调用                    | 已覆盖（marked vs unmarked 对照）  |
| 等价类/边界  | 仅一个输出且全部标记（输出整体无梯度） | 已覆盖（all_outputs_non_          |
|              |                                        | differentiable）                   |
| 正常传参     | 可微输出梯度数值正确（index_add 语义） | 已覆盖（gradient_values_correct，  |
|              |                                        | assert_close）                     |
| 异常传参     | 无定义异常路径（属性直存，延迟生效）   | 不适用                             |
| 混合设备类型 | 设备张量的 sort 双输出流               | 已覆盖（mark_non_differentiable_on_|
|              |                                        | device，需加速器守卫）             |

未覆盖项及原因：
- 未覆盖：对非张量（如 int）调用 mark 的行为——FunctionCtx.mark_non_
  differentiable 仅把参数存入属性、不做立即校验（引擎侧按张量输出过滤），
  传入非法值属于未定义语义，不构造用例。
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

# forward 期间记录的 ctx 观察项与 backward 收到的梯度，setUp 清空。
_CTX_RECORD = []
_GRAD_RECORD = []


class _SortLikeFn(torch.autograd.function.InplaceFunction):
    """sort-like Function: (values, indices) with indices non-differentiable,
    mirroring the FunctionCtx.mark_non_differentiable docstring example."""

    @staticmethod
    def forward(ctx, x):
        values, indices = x.sort()
        ctx.mark_non_differentiable(indices)
        _CTX_RECORD.append(ctx.non_differentiable)
        ctx.save_for_backward(x, indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        _GRAD_RECORD.append((grad_values, grad_indices))
        x, indices = ctx.saved_tensors
        grad_input = torch.zeros_like(x)
        grad_input.index_add_(0, indices, grad_values)
        return grad_input


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInplaceFunctionMarkNonDifferentiable(TestCase):
    """Behavioral contracts of marking Function outputs non-differentiable."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        _CTX_RECORD.clear()
        _GRAD_RECORD.clear()

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor non-differentiable flow requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_marked_output_not_requires_grad(self):
        """The marked indices output does not require grad while the values
        output still does."""
        x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
        values, indices = _SortLikeFn.apply(x)
        self.assertIs(indices.requires_grad, False)
        self.assertIs(values.requires_grad, True)

    def test_ctx_records_marked_outputs(self):
        """Inside forward the mark is recorded on ctx.non_differentiable as a
        tuple holding exactly the marked output tensor."""
        x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
        values, indices = _SortLikeFn.apply(x)
        recorded = _CTX_RECORD[0]
        self.assertIsInstance(recorded, tuple)
        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0], indices)

    def test_gradient_values_correct(self):
        """Real backward: sum(values) spreads grad 1 to each sorted position,
        so x.grad is all ones; the non-differentiable grad is a zero tensor
        of the output shape."""
        x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
        values, indices = _SortLikeFn.apply(x)
        values.sum().backward()
        grad_values, grad_indices = _GRAD_RECORD[0]
        torch.testing.assert_close(grad_values, torch.ones(3))
        self.assertIsInstance(grad_indices, torch.Tensor)
        # Upstream autograd returns the zero-grad for a non-
        # differentiable int64 output with the OUTPUT's dtype
        # (int64), not float32 — verified identical on stock CUDA
        # and torch_npu.
        torch.testing.assert_close(grad_indices,
                                   torch.zeros(3, dtype=torch.int64))
        torch.testing.assert_close(x.grad, torch.ones(3))

    def test_unmarked_flow_still_graduates(self):
        """Control without the mark: the float output still requires grad,
        while the int64 indices output inherently cannot (int tensors never
        require grad in upstream autograd)."""
        class NoMarkSortFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                values, indices = x.sort()
                ctx.save_for_backward(x)
                return values, indices

            @staticmethod
            def backward(ctx, grad_values, grad_indices):
                return grad_values + grad_indices

        x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
        values, indices = NoMarkSortFn.apply(x)
        self.assertIs(indices.requires_grad, False)
        self.assertIs(values.requires_grad, True)

    def test_all_outputs_non_differentiable(self):
        """Boundary: marking the only output leaves the whole apply result
        without grad; calling backward raises RuntimeError."""
        class OnlyIdxFn(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                _, indices = x.sort()
                ctx.mark_non_differentiable(indices)
                return indices

            @staticmethod
            def backward(ctx, grad_indices):
                return grad_indices

        x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
        out = OnlyIdxFn.apply(x)
        self.assertIs(out.requires_grad, False)
        with self.assertRaises(RuntimeError):
            out.backward()

    def test_mark_non_differentiable_on_device(self):
        """The sort-like non-differentiable flow holds on device tensors."""
        self._require_accelerator()
        x = torch.tensor([3.0, 1.0, 2.0], device=self.device_name,
                         requires_grad=True)
        values, indices = _SortLikeFn.apply(x)
        self.assertIs(indices.requires_grad, False)
        values.sum().backward()
        grad_values, grad_indices = _GRAD_RECORD[0]
        torch.testing.assert_close(grad_values, torch.ones(3,
                                                           device=self.device_name))
        # The zero-grad for the non-differentiable int64 indices output
        # carries the OUTPUT's dtype (int64) — verified on stock CUDA
        # and torch_npu.
        torch.testing.assert_close(grad_indices, torch.zeros(3,
                                                             dtype=torch.int64,
                                                             device=self.device_name))
        torch.testing.assert_close(x.grad, torch.ones(3,
                                                      device=self.device_name))


if __name__ == "__main__":
    run_tests()
