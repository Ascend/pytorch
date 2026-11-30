# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.InplaceFunction.forward 接口功能正确性
API 名称：torch.autograd.function.InplaceFunction.forward
API 签名：forward(*args, **kwargs) -> Any（staticmethod，自 _SingleLevelFunction 继承）

源码契约（torch v2.15.0 torch/autograd/function.py:492-540、820-828）：
- InplaceFunction 仅作向后兼容，是 Function 的子类；__init__(inplace=False)
  记录 self.inplace（实例化触发 DeprecationWarning）；
- forward 为 staticmethod，子类未覆写时抛 NotImplementedError（"You must
  implement the forward function for custom autograd.Function."）；
- 子类以 static forward(ctx, ...) 覆写后经 apply 真实执行，配合 ctx.mark_dirty
  支持原地修改输入（引擎信任 dirty 标记，返回值可与应用前输入同一对象）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 输入张量非空（randn/ones 构造）        | 已覆盖（inplace_forward_with_mark_ |
|              |                                        | dirty 全部用真实张量）             |
| 枚举选项     | inplace=False/True 两态                | 已覆盖（inplace_attribute_records_ |
|              |                                        | flag 两种取值）                    |
| 参数类型     | ctx+张量入参（static forward 形态）    | 已覆盖（各覆写用例）               |
| 传参与不传参 | 未覆写 forward（走基类）vs 覆写 forward| 已覆盖（unoverridden_raises 与     |
|              |                                        | 覆写用例对照）                     |
| 等价类/边界  | 前向返回值与被原地修改的输入同一对象   | 已覆盖（assertIs(q, x) 边界契约）  |
| 正常传参     | apply 触发真实前向+反向，梯度数值正确  | 已覆盖（gradient_numeric、device   |
|              |                                        | 用例，assert_close）               |
| 异常传参     | 未实现 forward 抛 NotImplementedError  | 已覆盖（unoverridden_raises）      |
| 混合设备类型 | 设备张量走原地前向+反向                | 已覆盖（inplace_forward_on_device，|
|              |                                        | 需加速器守卫）                     |

未覆盖项及原因：
- 未覆盖：InplaceFunction.apply 对叶子张量原地修改的 RuntimeError
  （上游 test_autograd.py:3927-3930 覆盖该引擎守卫；本 API 文件聚焦 forward
  本体，不重复引擎侧的叶子/视图守卫）。
"""
import os
import unittest
import warnings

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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInplaceFunctionForward(TestCase):
    """Contracts of InplaceFunction.forward (backward-compat Function base)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor inplace forward requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_forward_is_inherited_from_function(self):
        """InplaceFunction does not define its own forward: it inherits the
        _SingleLevelFunction static forward, and is a Function subclass."""
        fn = torch.autograd.function
        self.assertTrue(issubclass(fn.InplaceFunction, fn.Function))
        self.assertIs(fn.InplaceFunction.forward, fn.Function.forward)

    def test_unoverridden_forward_raises_not_implemented(self):
        """A subclass that does not override forward raises
        NotImplementedError when apply drives it."""
        class NoForward(torch.autograd.function.InplaceFunction):
            pass

        x = torch.zeros(2)
        with self.assertRaisesRegex(NotImplementedError,
                                    "must implement the forward function"):
            NoForward.apply(x)

    def test_inplace_attribute_records_flag(self):
        """Instantiation is deprecated (DeprecationWarning) but records the
        inplace flag: default False, explicit True.

        NB: torch_npu's TestCase overrides assertWarns(call_fn, msg='') and it
        is not a context manager, so the standard warnings API is used here.
        """
        fn = torch.autograd.function
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            f = fn.InplaceFunction()
            g = fn.InplaceFunction(inplace=True)
        deprecations = [w for w in ws
                        if issubclass(w.category, DeprecationWarning)]
        self.assertGreaterEqual(len(deprecations), 2)
        self.assertTrue(any("should not be instantiated" in str(w.message)
                            for w in deprecations))
        self.assertIs(f.inplace, False)
        self.assertIs(g.inplace, True)

    def test_inplace_forward_with_mark_dirty(self):
        """A static forward that modifies its input in place and marks it
        dirty is accepted by the engine; the returned tensor is the input
        object itself and gradients flow correctly (mirrors upstream
        test_return_leaf_inplace)."""
        fn = torch.autograd.function

        class Inplace(fn.InplaceFunction):
            @staticmethod
            def forward(ctx, a, b):
                ctx.mark_dirty(a)
                return a.add_(b), b + 2

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                return grad_a, grad_a + grad_b

        x = torch.full((3,), 2.0)
        y = torch.ones(3, requires_grad=True)
        q, p = Inplace.apply(x, y)
        self.assertIs(q, x)
        self.assertIs(type(q.grad_fn), Inplace._backward_cls)
        self.assertIs(q.requires_grad, True)
        # q = x + y = 3, p = y + 2 = 3; d/dy = p * 1 + q * 1 = 6.
        (q * p).sum().backward()
        torch.testing.assert_close(y.grad, torch.full((3,), 6.0))
        torch.testing.assert_close(x, torch.full((3,), 3.0))

    def test_gradient_numeric_non_inplace_usage(self):
        """An InplaceFunction subclass used without in-place modification
        behaves like a plain Function: y = x * 2 has gradient 2."""
        class Scale(torch.autograd.function.InplaceFunction):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * torch.full_like(x, 2.0)

        x = torch.full((4,), 3.0, requires_grad=True)
        Scale.apply(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_inplace_forward_on_device(self):
        """The mark_dirty in-place forward + backward flow works on device
        tensors with numerically correct gradients."""
        self._require_accelerator()
        fn = torch.autograd.function

        class Inplace(fn.InplaceFunction):
            @staticmethod
            def forward(ctx, a, b):
                ctx.mark_dirty(a)
                return a.add_(b), b + 2

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                return grad_a, grad_a + grad_b

        x = torch.full((3,), 2.0, device=self.device_name)
        y = torch.ones(3, device=self.device_name, requires_grad=True)
        q, p = Inplace.apply(x, y)
        self.assertIs(q, x)
        (q * p).sum().backward()
        torch.testing.assert_close(y.grad, torch.full((3,), 6.0,
                                                      device=self.device_name))
        torch.testing.assert_close(x, torch.full((3,), 3.0,
                                                 device=self.device_name))


if __name__ == "__main__":
    run_tests()
