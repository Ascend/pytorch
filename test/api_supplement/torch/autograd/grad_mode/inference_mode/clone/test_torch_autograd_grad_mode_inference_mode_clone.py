# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.grad_mode.inference_mode.clone 接口功能正确性
API 名称：torch.autograd.grad_mode.inference_mode.clone
API 签名：clone(self) -> inference_mode

源码契约（torch v2.15.0 torch/autograd/grad_mode.py:280-301）：
- clone() 返回 self.__class__(self.mode)：同类型新实例、mode 一致；
- __enter__ 创建 torch._C._InferenceMode(mode) 并进入；推理模式下新建张量为
  推理张量（requires_grad=False，访问 _version 抛 RuntimeError），且
  torch.is_inference_mode_enabled() 为 True、torch.is_grad_enabled() 为 False；
- 原/克隆实例相互独立：各自 __enter__/__exit__ 互不影响。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义                             | 不适用                             |
| 枚举选项     | mode=True/False 两态均可克隆           | 已覆盖（clone_preserves_mode）     |
| 参数类型     | 返回类型为 inference_mode              | 已覆盖（clone_returns_same_type）  |
| 传参与不传参 | 无参方法                               | 已覆盖（各用例）                   |
| 等价类/边界  | 原实例退出后克隆实例仍可独立进入并生效 | 已覆盖（original_exit_does_not_   |
|              | （独立性边界）                         | affect_clone）                     |
| 正常传参     | 克隆(True) 进入后推理张量契约成立，    | 已覆盖（clone_true_produces_      |
|              | is_inference_mode_enabled 状态正确     | inference_tensors）                |
| 异常传参     | 无定义异常路径                         | 不适用                             |
| 混合设备类型 | 推理模式为线程级全局状态，与设备无关； | 不适用（推理张量行为由引擎保证，   |
|              |                                        | 不构造设备分叉断言）               |

未覆盖项及原因：
- 未覆盖：克隆实例在线程间的隔离性（源码注明 thread-local，跨线程并发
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
    # TestCase. This file only toggles inference-mode state, so the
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

from torch.autograd.grad_mode import inference_mode


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInferenceModeClone(TestCase):
    """clone() contracts of inference_mode, with global state restored in
    tearDown."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._orig_grad = torch.is_grad_enabled()
        self._orig_inference = torch.is_inference_mode_enabled()

    def tearDown(self):
        torch.set_grad_enabled(self._orig_grad)
        super().tearDown()

    def test_clone_returns_same_type(self):
        """clone() returns a new inference_mode instance (never the same
        object) carrying the same mode."""
        ctx = inference_mode()
        cloned = ctx.clone()
        self.assertIsInstance(cloned, inference_mode)
        self.assertIsNot(cloned, ctx)
        self.assertIs(cloned.mode, ctx.mode)
        self.assertIs(cloned.mode, True)

    def test_clone_preserves_mode(self):
        """Both mode states survive cloning verbatim."""
        enabled = inference_mode()
        disabled = inference_mode(False)
        self.assertIs(enabled.clone().mode, True)
        self.assertIs(disabled.clone().mode, False)

    def test_clone_true_produces_inference_tensors(self):
        """Entering a clone of inference_mode(True) actually enables inference
        mode: tensors created inside are inference tensors and the enabled
        query reflects the cloned context."""
        x = torch.ones(2, requires_grad=True)
        cloned = inference_mode().clone()
        with cloned:
            self.assertIs(torch.is_inference_mode_enabled(), True)
            self.assertIs(torch.is_grad_enabled(), False)
            y = x * 2
            self.assertIs(y.requires_grad, False)
        self.assertIs(torch.is_inference_mode_enabled(), self._orig_inference)
        # Inference tensors created inside keep their contract after exit.
        with self.assertRaises(RuntimeError):
            y._version

    def test_original_exit_does_not_affect_clone(self):
        """Independence: after the original context exits, its clone can still
        be entered and takes effect."""
        original = inference_mode()
        original.__enter__()
        try:
            self.assertIs(torch.is_inference_mode_enabled(), True)
        finally:
            original.__exit__(None, None, None)
        self.assertIs(torch.is_inference_mode_enabled(), False)

        cloned = original.clone()
        with cloned:
            self.assertIs(torch.is_inference_mode_enabled(), True)
        self.assertIs(torch.is_inference_mode_enabled(), False)

    def test_clone_false_leaves_grad_enabled(self):
        """A clone of inference_mode(False) enables nothing: tensors created
        inside keep normal autograd behavior."""
        cloned = inference_mode(False).clone()
        x = torch.ones(2, requires_grad=True)
        with cloned:
            self.assertIs(torch.is_inference_mode_enabled(), False)
            y = x * 2
            self.assertIs(y.requires_grad, True)
        torch.testing.assert_close(y, torch.full((2,), 2.0))

    def test_nested_clone_independence(self):
        """A disabled clone inside an enabled inference context restores the
        outer inference state on its own exit."""
        with inference_mode():
            self.assertIs(torch.is_inference_mode_enabled(), True)
            with inference_mode(False).clone():
                self.assertIs(torch.is_inference_mode_enabled(), False)
                self.assertIs(torch.is_grad_enabled(), True)
            self.assertIs(torch.is_inference_mode_enabled(), True)
        self.assertIs(torch.is_inference_mode_enabled(), False)


if __name__ == "__main__":
    run_tests()
