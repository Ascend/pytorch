# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.FunctionCtx 类的结构契约与行为契约
API 名称：torch.autograd.function.FunctionCtx
API 签名：class FunctionCtx（Function.forward/backward 中 ctx 的 Python 侧基类）

源码契约（torch v2.15.0 torch/autograd/function.py:38-407）：
- 引擎传给自定义 Function forward/backward 的 ctx 是 BackwardCFunction 实例，
  同时是 FunctionCtx 实例（BackwardCFunction 继承 _C._FunctionBase, FunctionCtx,
  _HookMixin）；
- ctx.needs_input_grad：与 forward 输入一一对应的 bool 元组；
- save_for_backward/saved_tensors：保存与还原张量（可含 None）；
- set_materialize_grads(True)（默认）把未定义梯度物化为零张量，False 时传 None；
- save_for_forward 仅接受张量或 None，否则 AssertionError。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | saved_tensors 保存 None 与张量混合形态 | 已覆盖（save_for_backward_accepts_ |
|              |                                        | none 断言 (x, None)）              |
| 枚举选项     | needs_input_grad 的 True/False 取值    | 已覆盖（needs_input_grad_* 两态）  |
| 参数类型     | save_for_forward 非张量入参 AssertionError | 已覆盖（save_for_forward_rejects_ |
|              |                                        | non_tensor）                       |
| 传参与不传参 | set_materialize_grads 调用 vs 默认     | 已覆盖（materialize 默认/False 两  |
|              |                                        | 用例对照）                         |
| 等价类/边界  | 全部输入都不需要梯度（全 False 元组）  | 已覆盖（needs_input_grad_all_     |
|              |                                        | false_boundary）                   |
| 正常传参     | save_for_backward 往返数值一致、梯度   | 已覆盖（saved_tensors_roundtrip、  |
|              | 数值正确                               | backward_receives_grad_per_output）|
| 异常传参     | 非张量保存报错（定义异常路径）         | 已覆盖（save_for_forward_rejects_  |
|              |                                        | non_tensor）                       |
| 混合设备类型 | 设备张量的 needs_input_grad 与保存往返 | 已覆盖（ctx_contract_on_device，   |
|              |                                        | 需加速器守卫）                     |

未覆盖项及原因：
- 未覆盖：ctx.input_grad_buffers 属性（仅在被占用梯度缓冲的引擎执行序下
  非 None，依赖其他前向使用同一输入的调度顺序，无法构造稳定断言）。
- 未覆盖：save_for_backward 保存的中间量被原地修改后 backward 的
  RuntimeError（引擎按节点输入元数据检查，报错路径与 saved_tensors 访问
  顺序相关，本文件以直接可证伪契约为主，不构造不稳定路径）。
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

# forward/backward 期间的 ctx 观察记录，setUp 清空。
_CTX_RECORD = []


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionCtx(TestCase):
    """Structural and behavioral contracts of the ctx handed to custom
    Function forward/backward."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        _CTX_RECORD.clear()

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor ctx contract requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_ctx_type_contract(self):
        """The ctx passed to forward is both a FunctionCtx and a
        BackwardCFunction instance."""
        class EchoFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                _CTX_RECORD.append(ctx)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        x = torch.randn(3, requires_grad=True)
        EchoFn.apply(x).sum().backward()
        self.assertEqual(len(_CTX_RECORD), 1)
        ctx = _CTX_RECORD[0]
        self.assertIsInstance(ctx, torch.autograd.function.FunctionCtx)
        self.assertIsInstance(ctx, torch.autograd.function.BackwardCFunction)
        # out = x * 2 -> grad wrt x is 2.
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_needs_input_grad_values(self):
        """needs_input_grad is a tuple of bools, one per forward input, in
        order (True only for tensors requiring grad)."""
        class ThreeInFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y, z):
                _CTX_RECORD.append(ctx.needs_input_grad)
                ctx.save_for_backward(x, y)
                ctx.z = z
                return x * y * z

            @staticmethod
            def backward(ctx, grad_output):
                x, y = ctx.saved_tensors
                return grad_output * y * ctx.z, grad_output * x * ctx.z, None

        x = torch.randn(3, requires_grad=True)
        y = torch.full((3,), 1.0)
        ThreeInFn.apply(x, y, 2).sum().backward()
        needs = _CTX_RECORD[0]
        self.assertIsInstance(needs, tuple)
        self.assertEqual(len(needs), 3)
        for flag in needs:
            self.assertIsInstance(flag, bool)
        self.assertEqual(needs, (True, False, False))
        # out = x * 1 * 2 -> grad wrt x is 2.
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_needs_input_grad_all_true(self):
        """Boundary: every tensor input requiring grad yields True."""
        class TwoInFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                _CTX_RECORD.append(ctx.needs_input_grad)
                return x * y

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, grad_output

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        TwoInFn.apply(x, y).sum().backward()
        self.assertEqual(_CTX_RECORD[0], (True, True))

    def test_needs_input_grad_all_false_boundary(self):
        """Boundary: when nothing needs grad, all entries are False and
        backward is not invoked (no grad flows to the output)."""
        class NoGradFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                _CTX_RECORD.append(ctx.needs_input_grad)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                raise AssertionError("backward must not run for no-grad inputs")

        out = NoGradFn.apply(torch.randn(3))
        self.assertEqual(_CTX_RECORD[0], (False,))
        self.assertIs(out.requires_grad, False)

    def test_saved_tensors_roundtrip(self):
        """save_for_backward in forward -> saved_tensors in backward returns
        the saved tensors with matching values."""
        saved_seen = []

        class SaveFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w):
                ctx.save_for_backward(x, w)
                return x * w

            @staticmethod
            def backward(ctx, grad_output):
                saved_seen.append(ctx.saved_tensors)
                x, w = ctx.saved_tensors
                return grad_output * w, grad_output * x

        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        SaveFn.apply(x, w).sum().backward()
        self.assertEqual(len(saved_seen), 1)
        got_x, got_w = saved_seen[0]
        torch.testing.assert_close(got_x, x)
        torch.testing.assert_close(got_w, w)
        torch.testing.assert_close(x.grad, w)
        torch.testing.assert_close(w.grad, x)

    def test_save_for_backward_accepts_none(self):
        """save_for_backward accepts None entries; saved_tensors restores
        them as None (no-op save)."""
        saved_seen = []

        class SaveNoneFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x, None)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                saved_seen.append(ctx.saved_tensors)
                return grad_output * 2

        x = torch.randn(3, requires_grad=True)
        SaveNoneFn.apply(x).sum().backward()
        got = saved_seen[0]
        self.assertEqual(len(got), 2)
        torch.testing.assert_close(got[0], x)
        self.assertIsNone(got[1])

    def test_set_materialize_grads_default_materializes(self):
        """Default materialize_grads=True: undefined grads of unused outputs
        arrive as zero tensors with the output's shape."""
        grads_seen = []

        class TwoOutFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.clone(), x.clone()

            @staticmethod
            def backward(ctx, g1, g2):
                grads_seen.append((g1, g2))
                (x,) = ctx.saved_tensors
                return g1 + g2

        x = torch.randn(3, requires_grad=True)
        out1, _ = TwoOutFn.apply(x)
        out1.sum().backward()
        g1, g2 = grads_seen[0]
        torch.testing.assert_close(g1, torch.ones_like(x))
        self.assertIsInstance(g2, torch.Tensor)
        torch.testing.assert_close(g2, torch.zeros_like(x))

    def test_set_materialize_grads_false_passes_none(self):
        """materialize_grads=False: the undefined grad arrives as None and
        backward must handle it."""
        grads_seen = []

        class TwoOutFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.set_materialize_grads(False)
                ctx.save_for_backward(x)
                return x.clone(), x.clone()

            @staticmethod
            def backward(ctx, g1, g2):
                grads_seen.append((g1, g2))
                (x,) = ctx.saved_tensors
                grad_input = torch.zeros_like(x)
                if g1 is not None:
                    grad_input += g1
                if g2 is not None:
                    grad_input += g2
                return grad_input

        x = torch.randn(3, requires_grad=True)
        out1, _ = TwoOutFn.apply(x)
        out1.sum().backward()
        g1, g2 = grads_seen[0]
        torch.testing.assert_close(g1, torch.ones_like(x))
        self.assertIsNone(g2)
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_save_for_forward_rejects_non_tensor(self):
        """save_for_forward only accepts tensors (or None); a non-tensor
        argument raises AssertionError."""
        class BadSaveFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_forward(1)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(AssertionError,
                                    "expects all arguments to be tensors"):
            BadSaveFn.apply(x)

    def test_save_for_forward_accepts_tensors_and_none(self):
        """save_for_forward accepts tensors and None without affecting the
        backward result."""
        class FwdSaveFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_forward(x, None)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        x = torch.randn(3, requires_grad=True)
        FwdSaveFn.apply(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_backward_receives_grad_per_output(self):
        """backward receives exactly one grad per forward output; combining
        them yields the numerically correct input gradient."""
        class TwoOutFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, g1, g2):
                return g1 * 2 + g2 * 3

        x = torch.ones(4, requires_grad=True)
        a, b = TwoOutFn.apply(x)
        (a.sum() + b.sum()).backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 5.0))

    def test_ctx_contract_on_device(self):
        """needs_input_grad and the saved-tensor roundtrip hold for device
        tensors."""
        self._require_accelerator()
        saved_seen = []

        class SaveFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                _CTX_RECORD.append(ctx.needs_input_grad)
                ctx.save_for_backward(x, y)
                return x * y

            @staticmethod
            def backward(ctx, grad_output):
                saved_seen.append(ctx.saved_tensors)
                x, y = ctx.saved_tensors
                return grad_output * y, grad_output * x

        x = torch.randn(3, device=self.device_name, requires_grad=True)
        y = torch.randn(3, device=self.device_name)
        SaveFn.apply(x, y).sum().backward()
        self.assertEqual(_CTX_RECORD[0], (True, False))
        got_x, got_y = saved_seen[0]
        torch.testing.assert_close(got_x, x)
        torch.testing.assert_close(got_y, y)
        torch.testing.assert_close(x.grad, y)


if __name__ == "__main__":
    run_tests()
