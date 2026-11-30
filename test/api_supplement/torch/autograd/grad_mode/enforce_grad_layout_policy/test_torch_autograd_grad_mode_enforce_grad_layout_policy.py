# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.grad_mode.enforce_grad_layout_policy 接口功能正确性
API 名称：torch.autograd.grad_mode.enforce_grad_layout_policy
API 签名：class enforce_grad_layout_policy(_DecoratorContextManager)；__init__(enable: bool = True)

源码契约（torch v2.15.0 torch/autograd/grad_mode.py:356-411）：
- __init__ 立即施加状态：读取 torch._C._is_grad_layout_enforcement_enabled()
  存为 self.prev，并写入 enable；__enter__ 为空操作（构造即生效）；__exit__
  还原 self.prev；
- enable=False 放宽梯度布局契约（引擎不强制 steal 梯度布局匹配参数布局、
  抑制警告）；enable=True 恢复默认强制；clone() 返回同 mode 的独立实例；
- 可作上下文管理器与装饰器（装饰器经 context_decorator(self.clone, func) 每次调用克隆）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；enable 缺省为 True         | 已覆盖（default_constructor_      |
|              |                                        | enables 查询接口断言）             |
| 枚举选项     | enable=True/False 两态                 | 已覆盖（disable_relaxes、enable_   |
|              |                                        | explicit 两组）                    |
| 参数类型     | enable 形参记录于 self.mode            | 已覆盖（mode_attribute_recorded）  |
| 传参与不传参 | 缺省调用 vs 显式传参                   | 已覆盖（default vs explicit 对照） |
| 等价类/边界  | 嵌套上下文（False 内嵌 True）状态栈    | 已覆盖（nested_contexts）          |
| 正常传参     | 放宽策略下 backward 结果数值正确       | 已覆盖（backward_correct_under_   |
|              |                                        | relaxed_enforcement assert_close） |
| 异常传参     | with 体内异常传播且状态还原            | 已覆盖（exception_restores_state） |
| 混合设备类型 | 设备张量在放宽策略下反向传播           | 已覆盖（backward_correct_on_      |
|              |                                        | device，需加速器守卫）             |

未覆盖项及原因：
- 未覆盖：enforce=False 下梯度布局（stride）实际放宽的具体效果（引擎 steal
  与否依赖内部实现路径，构造稳定 stride 断言不可靠）；本文件以状态切换与
  backward 正确性为可证伪契约。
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

from torch.autograd.grad_mode import enforce_grad_layout_policy

_ENFORCEMENT_QUERY = torch._C._is_grad_layout_enforcement_enabled
_ENFORCEMENT_SET = torch._C._set_grad_layout_enforcement_enabled


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEnforceGradLayoutPolicy(TestCase):
    """State-toggle contracts of enforce_grad_layout_policy (context manager
    and decorator), with global state restored in tearDown."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._orig_enforcement = _ENFORCEMENT_QUERY()
        self._orig_grad = torch.is_grad_enabled()

    def tearDown(self):
        _ENFORCEMENT_SET(self._orig_enforcement)
        torch.set_grad_enabled(self._orig_grad)
        super().tearDown()

    def _require_accelerator(self):
        """Guard: device-tensor gradients need a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor relaxed-layout backward requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_default_constructor_enables(self):
        """No-arg construction enables enforcement immediately (default
        enable=True) and exit restores the previous state."""
        _ENFORCEMENT_SET(False)
        ctx = enforce_grad_layout_policy()
        try:
            self.assertIs(_ENFORCEMENT_QUERY(), True)
            self.assertIs(ctx.mode, True)
        finally:
            ctx.__exit__(None, None, None)
        self.assertIs(_ENFORCEMENT_QUERY(), False)

    def test_disable_relaxes_inside_and_restores_after(self):
        """with enable=False: enforcement is off inside and the original state
        is restored on exit."""
        with enforce_grad_layout_policy(False):
            self.assertIs(_ENFORCEMENT_QUERY(), False)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_enable_explicit_true(self):
        """Explicit enable=True keeps enforcement on inside the block."""
        with enforce_grad_layout_policy(True):
            self.assertIs(_ENFORCEMENT_QUERY(), True)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_mode_attribute_recorded(self):
        """The constructor records its argument in self.mode for both states."""
        self.assertIs(enforce_grad_layout_policy(True).mode, True)
        self.assertIs(enforce_grad_layout_policy(False).mode, False)

    def test_nested_contexts(self):
        """Nested contexts behave as a state stack: the inner context wins
        while active, and each exit restores its own snapshot."""
        with enforce_grad_layout_policy(False):
            self.assertIs(_ENFORCEMENT_QUERY(), False)
            with enforce_grad_layout_policy(True):
                self.assertIs(_ENFORCEMENT_QUERY(), True)
            self.assertIs(_ENFORCEMENT_QUERY(), False)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_exception_restores_state(self):
        """An exception inside the with-block propagates and the state is
        still restored on exit."""
        with self.assertRaises(ValueError):
            with enforce_grad_layout_policy(False):
                self.assertIs(_ENFORCEMENT_QUERY(), False)
                raise ValueError("boom")
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_decorator_usage(self):
        """As a decorator, the context applies per call (via clone) and the
        global state is clean between and after calls."""
        @enforce_grad_layout_policy(False)
        def check():
            return _ENFORCEMENT_QUERY()

        self.assertIs(check(), False)
        self.assertIs(check(), False)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_backward_correct_under_relaxed_enforcement(self):
        """Backward still computes numerically correct gradients while the
        layout enforcement is relaxed (permuted param mirrors the docstring
        example)."""
        p = torch.empty(2, 3, 4).permute(2, 0, 1).requires_grad_()
        with enforce_grad_layout_policy(False):
            (p * 2).sum().backward()
        torch.testing.assert_close(p.grad, torch.full_like(p, 2.0))

    def test_backward_correct_on_device(self):
        """Device tensors: backward under relaxed enforcement yields correct
        gradient values."""
        self._require_accelerator()
        p = torch.empty(2, 3, 4, device=self.device_name).permute(2, 0, 1)
        p.requires_grad_()
        with enforce_grad_layout_policy(False):
            (p * 2).sum().backward()
        torch.testing.assert_close(p.grad, torch.full_like(p, 2.0))


if __name__ == "__main__":
    run_tests()
