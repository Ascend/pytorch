# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.grad_mode.set_grad_enabled.clone 接口功能正确性
API 名称：torch.autograd.grad_mode.set_grad_enabled.clone
API 签名：clone(self) -> set_grad_enabled

源码契约（torch v2.15.0 torch/autograd/grad_mode.py:206-210）：
- clone() 返回 self.__class__(self.mode)：同类型新实例、mode 一致；按源码
  语义，新实例构造时立即把 mode 写入全局状态并快照当时的 prev，因此原实例
  与克隆实例的 prev 各自独立、退出互不影响；
- 装饰器路径每次函数调用经 context_decorator(self.clone, func) 使用克隆。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义                             | 不适用                             |
| 枚举选项     | clone(True)/clone(False) 两态均可得    | 已覆盖（clone_preserves_mode）     |
| 参数类型     | 返回类型为 set_grad_enabled            | 已覆盖（clone_returns_same_type）  |
| 传参与不传参 | 无参方法                               | 已覆盖（各用例）                   |
| 等价类/边界  | 原实例退出后克隆实例按自身快照还原    | 已覆盖（independent_prev_         |
|              | （prev 互相独立）                      | snapshots，逐步断言）              |
| 正常传参     | 克隆实例可独立作上下文管理器/装饰器    | 已覆盖（clone_usable_as_context、  |
|              |                                        | decorator_calls_use_clone）        |
| 异常传参     | 无定义异常路径                         | 不适用                             |
| 混合设备类型 | clone 为纯状态对象操作，与设备无关     | 不适用                             |

未覆盖项及原因：
- 未覆盖：clone 实例在线程间的隔离性（源码注明 thread-local，跨线程并发
  断言依赖调度顺序，无法构造稳定对照；仅覆盖单线程契约）。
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
    # TestCase. This file only toggles autograd grad-mode state, so the
    # fallback is safe.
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
class TestSetGradEnabledClone(TestCase):
    """clone() contracts: fresh instance, same mode, independent prev
    snapshots; global grad state restored in tearDown."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._orig_grad = torch.is_grad_enabled()

    def tearDown(self):
        torch.set_grad_enabled(self._orig_grad)
        super().tearDown()

    def test_clone_returns_same_type(self):
        """clone() returns a new set_grad_enabled instance (never the same
        object) carrying the same mode."""
        ctx = set_grad_enabled(False)
        self.assertIs(torch.is_grad_enabled(), False)
        cloned = ctx.clone()
        try:
            self.assertIsInstance(cloned, set_grad_enabled)
            self.assertIsNot(cloned, ctx)
            self.assertIs(cloned.mode, ctx.mode)
            self.assertIs(cloned.mode, False)
        finally:
            cloned.__exit__(None, None, None)
            ctx.__exit__(None, None, None)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_clone_preserves_mode(self):
        """Both mode states survive cloning verbatim, and each clone applies
        its mode at construction (source semantics)."""
        disabled = set_grad_enabled(False)
        self.assertIs(torch.is_grad_enabled(), False)
        cloned_disabled = disabled.clone()
        self.assertIs(cloned_disabled.mode, False)
        self.assertIs(torch.is_grad_enabled(), False)
        cloned_disabled.__exit__(None, None, None)
        disabled.__exit__(None, None, None)

        enabled = set_grad_enabled(True)
        self.assertIs(torch.is_grad_enabled(), True)
        cloned_enabled = enabled.clone()
        self.assertIs(cloned_enabled.mode, True)
        self.assertIs(torch.is_grad_enabled(), True)
        cloned_enabled.__exit__(None, None, None)
        enabled.__exit__(None, None, None)

    def test_independent_prev_snapshots(self):
        """Per source semantics: construction (and thus clone) applies the
        mode immediately and snapshots the then-current state. Exiting the
        original restores its snapshot; exiting the clone restores the state
        at clone time — the two snapshots are independent."""
        torch.set_grad_enabled(True)
        original = set_grad_enabled(False)
        # Construction of the original disabled grads.
        self.assertIs(torch.is_grad_enabled(), False)
        cloned = original.clone()
        # clone() re-applied False and snapshotted False as its prev.
        self.assertIs(torch.is_grad_enabled(), False)
        # Exiting the original restores its snapshot (True).
        original.__exit__(None, None, None)
        self.assertIs(torch.is_grad_enabled(), True)
        # Exiting the clone restores ITS snapshot (False): the two prevs are
        # independent.
        cloned.__exit__(None, None, None)
        self.assertIs(torch.is_grad_enabled(), False)

    def test_clone_usable_as_context(self):
        """A clone works as a context manager on its own: entering the with
        block observes the cloned mode; exit restores the state AT CLONE
        TIME (its own snapshot — see test_independent_prev_snapshots), not
        the original's."""
        torch.set_grad_enabled(True)
        original = set_grad_enabled(False)
        with original.clone():
            self.assertIs(torch.is_grad_enabled(), False)
        # Exiting the clone restores ITS snapshot (False at clone time).
        self.assertIs(torch.is_grad_enabled(), False)
        original.__exit__(None, None, None)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)

    def test_decorator_calls_use_clone(self):
        """Decorating with a set_grad_enabled instance runs each call through
        a fresh clone: the mode applies per call and never leaks."""
        @set_grad_enabled(False)
        def check():
            return torch.is_grad_enabled()

        self.assertIs(check(), False)
        self.assertIs(check(), False)
        self.assertIs(torch.is_grad_enabled(), self._orig_grad)


if __name__ == "__main__":
    run_tests()
