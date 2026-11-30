# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.grad_mode.enforce_grad_layout_policy.clone 接口功能正确性
API 名称：torch.autograd.grad_mode.enforce_grad_layout_policy.clone
API 签名：clone(self) -> enforce_grad_layout_policy

源码契约（torch v2.15.0 torch/autograd/grad_mode.py:407-411）：
- clone() 返回 self.__class__(self.mode)：与原上下文同类型的全新实例，mode
  与原实例一致；构造即按源码语义把该 mode 立即写入全局状态并快照当时的
  prev（因此 clone 后新实例与原实例的 prev 各自独立，退出互不影响）；
- 装饰器路径（context_decorator(self.clone, func)）每次函数调用都经由
  clone() 产生新上下文。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义                             | 不适用                             |
| 枚举选项     | clone(True)/clone(False) 两态均可得    | 已覆盖（clone_preserves_mode）     |
| 参数类型     | 返回类型为 enforce_grad_layout_policy  | 已覆盖（clone_returns_same_type）  |
| 传参与不传参 | 无参方法                               | 已覆盖（各用例）                   |
| 等价类/边界  | 原上下文退出后 clone 的独立快照语义    | 已覆盖（independent_prev_         |
|              | （原/克隆 prev 互不影响）              | snapshots，按源码语义逐步断言）    |
| 正常传参     | clone 实例可独立作上下文管理器使用     | 已覆盖（clone_usable_as_context）  |
| 异常传参     | 无定义异常路径                         | 不适用                             |
| 混合设备类型 | clone 为纯状态对象操作，与设备无关     | 不适用                             |

未覆盖项及原因：
- 未覆盖：clone 实例在线程间的隔离性（源码注明 thread-local，但跨线程并发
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

from torch.autograd.grad_mode import enforce_grad_layout_policy

_ENFORCEMENT_QUERY = torch._C._is_grad_layout_enforcement_enabled
_ENFORCEMENT_SET = torch._C._set_grad_layout_enforcement_enabled


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEnforceGradLayoutPolicyClone(TestCase):
    """clone() contracts: fresh instance, same mode, independent state
    snapshots; global state restored in tearDown."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._orig_enforcement = _ENFORCEMENT_QUERY()

    def tearDown(self):
        _ENFORCEMENT_SET(self._orig_enforcement)
        super().tearDown()

    def test_clone_returns_same_type(self):
        """clone() returns a new instance of the same class (never the same
        object), carrying the same mode."""
        ctx = enforce_grad_layout_policy(False)
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        cloned = ctx.clone()
        try:
            self.assertIsInstance(cloned, enforce_grad_layout_policy)
            self.assertIsNot(cloned, ctx)
            self.assertIs(cloned.mode, ctx.mode)
            self.assertIs(cloned.mode, False)
        finally:
            cloned.__exit__(None, None, None)
            ctx.__exit__(None, None, None)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)

    def test_clone_preserves_mode(self):
        """Both mode states survive cloning verbatim: cloning a True context
        yields mode True (applied immediately), cloning a False context
        yields mode False (applied immediately)."""
        enabled = enforce_grad_layout_policy(True)
        self.assertIs(_ENFORCEMENT_QUERY(), True)
        cloned_enabled = enabled.clone()
        self.assertIs(cloned_enabled.mode, True)
        cloned_enabled.__exit__(None, None, None)
        enabled.__exit__(None, None, None)

        disabled = enforce_grad_layout_policy(False)
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        cloned_disabled = disabled.clone()
        self.assertIs(cloned_disabled.mode, False)
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        cloned_disabled.__exit__(None, None, None)
        disabled.__exit__(None, None, None)

    def test_independent_prev_snapshots(self):
        """Per source semantics: construction (and thus clone) applies the
        mode immediately and snapshots the then-current state. Exiting the
        original restores its snapshot; exiting the clone restores the state
        at clone time — the two snapshots are independent."""
        _ENFORCEMENT_SET(True)
        original = enforce_grad_layout_policy(False)
        # Construction of the original applied False.
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        cloned = original.clone()
        # clone() re-applied False (its own mode) and snapshotted False as
        # its prev.
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        # Exiting the original restores its snapshot (True).
        original.__exit__(None, None, None)
        self.assertIs(_ENFORCEMENT_QUERY(), True)
        # Exiting the clone restores ITS snapshot (False): the two prevs are
        # independent.
        cloned.__exit__(None, None, None)
        self.assertIs(_ENFORCEMENT_QUERY(), False)

    def test_clone_usable_as_context(self):
        """A clone works as a context manager on its own: entering the with
        block observes the cloned mode; exit restores the state AT CLONE
        TIME (its own snapshot — see test_independent_prev_snapshots), not
        the original's."""
        original = enforce_grad_layout_policy(False)
        with original.clone():
            self.assertIs(_ENFORCEMENT_QUERY(), False)
        # Exiting the clone restores ITS snapshot (False at clone time).
        self.assertIs(_ENFORCEMENT_QUERY(), False)
        original.__exit__(None, None, None)

    def test_decorator_calls_go_through_clone(self):
        """Each decorated-function call applies the mode fresh (clone per
        call) and leaves no state behind."""
        @enforce_grad_layout_policy(False)
        def check():
            return _ENFORCEMENT_QUERY()

        self.assertIs(check(), False)
        self.assertIs(check(), False)
        self.assertIs(_ENFORCEMENT_QUERY(), self._orig_enforcement)


if __name__ == "__main__":
    run_tests()
