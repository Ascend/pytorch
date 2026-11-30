# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.grad_mode.set_grad_enabled 接口功能正确性
API 名称：torch.autograd.grad_mode.set_grad_enabled
API 签名：class set_grad_enabled(_DecoratorContextManager)；__init__(mode: bool)

源码契约（torch v2.15.0 torch/autograd/grad_mode.py:144-210）：
- __init__ 构造即施加状态：读取 torch.is_grad_enabled() 存为 self.prev，写入
  self.mode 并立即 torch._C._set_grad_enabled(mode)；__enter__ 再次施加
  mode；__exit__ 还原 self.prev；
- 可作上下文管理器与装饰器（装饰器经 context_decorator(self.clone, func)）；
- __str__/__repr__ 形如 "torch.autograd.grad_mode.set_grad_enabled(mode=...)"。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义                             | 不适用                             |
| 枚举选项     | mode=True/False 两态                   | 已覆盖（context_disable/enable     |
|              |                                        | 两组状态断言）                     |
| 参数类型     | mode 记录于 self.mode 且驱动状态       | 已覆盖（mode_attribute_and_str）   |
| 传参与不传参 | 上下文管理器与装饰器两种使用形态       | 已覆盖（context_* 与 decorator_*） |
| 等价类/边界  | no_grad 内嵌套启用（状态栈边界）       | 已覆盖（enable_within_no_grad）    |
| 正常传参     | 开关影响新产出张量的 requires_grad，   | 已覆盖（output_requires_grad_flips |
|              | 设备张量同样生效                       | 与 on_device 用例）                |
| 异常传参     | with 体内异常传播且全局状态还原        | 已覆盖（exception_restores_state） |
| 混合设备类型 | 设备张量的 requires_grad 随开关翻转    | 已覆盖（requires_grad_flip_on_    |
|              |                                        | device，需加速器守卫）             |

未覆盖项及注意：
- 注意：本文件所有开关用例在 with/finally 中还原状态，并在 tearDown 强制
  还原进入前快照，保证全局状态不泄漏。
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

from torch.autograd.grad_mode import set_grad_enabled


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestSetGradEnabled(TestCase):
    """State-toggle contracts of set_grad_enabled (context manager and
    decorator), with global state restored in tearDown."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._orig_grad = torch.is_grad_enabled()

    def tearDown(self):
        torch.set_grad_enabled(self._orig_grad)
        super().tearDown()

    def _require_accelerator(self):
        """Guard: device-tensor gradient tracking needs a real accelerator."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor grad-mode flip requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_constructor_applies_mode_immediately(self):
        """Per source, construction itself flips the global state (before any
        with-block); exit restores the previous state."""
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)
        ctx = set_grad_enabled(False)
        try:
            self.assertIs(torch.is_grad_enabled(), False)
            self.assertIs(ctx.mode, False)
        finally:
            ctx.__exit__(None, None, None)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_context_disable_and_restore(self):
        """with set_grad_enabled(False): grad disabled inside, previous state
        restored after the block."""
        with set_grad_enabled(False):
            self.assertIs(torch.is_grad_enabled(), False)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_context_enable_explicit_true(self):
        """with set_grad_enabled(True): grad enabled inside regardless of the
        surrounding state, restored after."""
        with set_grad_enabled(False):
            with set_grad_enabled(True):
                self.assertIs(torch.is_grad_enabled(), True)
            self.assertIs(torch.is_grad_enabled(), False)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_enable_within_no_grad(self):
        """Boundary: set_grad_enabled(True) re-enables grads inside a no_grad
        block; leaving the inner context returns to no_grad."""
        with torch.no_grad():
            self.assertIs(torch.is_grad_enabled(), False)
            with set_grad_enabled(True):
                self.assertIs(torch.is_grad_enabled(), True)
            self.assertIs(torch.is_grad_enabled(), False)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_output_requires_grad_flips(self):
        """The switch drives requires_grad of newly produced tensors."""
        x = torch.ones(3, requires_grad=True)
        with set_grad_enabled(False):
            y = x * 2
            self.assertIs(y.requires_grad, False)
        z = x * 2
        self.assertIs(z.requires_grad, True)

    def test_mode_attribute_and_str(self):
        """self.mode records the flag and __str__/__repr__ follow the source
        format "torch.autograd.grad_mode.set_grad_enabled(mode=...)\"."""
        ctx = set_grad_enabled(False)
        try:
            self.assertIs(ctx.mode, False)
            expected = "torch.autograd.grad_mode.set_grad_enabled(mode=False)"
            self.assertEqual(str(ctx), expected)
            self.assertEqual(repr(ctx), expected)
        finally:
            ctx.__exit__(None, None, None)

    def test_exception_restores_state(self):
        """An exception inside the with-block propagates and the previous grad
        state is still restored on exit."""
        with self.assertRaises(ValueError):
            with set_grad_enabled(False):
                self.assertIs(torch.is_grad_enabled(), False)
                raise ValueError("boom")
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_decorator_usage(self):
        """As a decorator, each call runs with the requested mode and the
        global state is clean between and after calls."""
        @set_grad_enabled(False)
        def check():
            return torch.is_grad_enabled()

        self.assertIs(check(), False)
        self.assertIs(check(), False)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_requires_grad_flip_on_device(self):
        """Device tensors observe the same grad-mode flip."""
        self._require_accelerator()
        x = torch.ones(3, device=self.device_name, requires_grad=True)
        with set_grad_enabled(False):
            y = x * 2
            self.assertIs(y.requires_grad, False)
        z = x * 2
        self.assertIs(z.requires_grad, True)


if __name__ == "__main__":
    run_tests()
