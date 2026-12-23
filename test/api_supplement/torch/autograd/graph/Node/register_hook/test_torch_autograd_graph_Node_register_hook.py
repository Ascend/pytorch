# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.Node.register_hook 接口功能正确性
API 名称：torch.autograd.graph.Node.register_hook
API 签名：register_hook(self, fn) -> RemovableHandle
         （v2.15.0 graph.py:105-147；fn 签名
         hook(grad_inputs: Tuple[Tensor], grad_outputs: Tuple[Tensor])
         -> Tuple[Tensor] or None，返回可 remove 的句柄）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | grad_inputs/grad_outputs 均为非空元组  | 已覆盖（hook_receives_grad_args）  |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | fn 可调用对象，返回 RemovableHandle    | 已覆盖（hook_receives_grad_args）  |
| 传参与不传参 | fn 必传；无 remove 前必触发            | 已覆盖（hook_receives_grad_args）  |
| 等价类/边界  | hook 返回 None vs 返回新梯度两种形态   | 已覆盖（can_replace_gradients）    |
| 正常传参 | 反传后梯度被 hook 缩放为 2 倍 | 梯度缩放 2 倍；retain_graph 下每次 backward 恰触发一次 |
| 异常传参     | remove 后不再触发（注销契约）          | 已覆盖（remove_stops_firing）      |
| 混合设备类型 | 反向 hook 语义与设备无关               | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：节点执行中注册 hook 时 grad_outputs 内容不保证（源码 note
  描述的竞态场景）——依赖引擎执行时序，无法构造稳定断言，不做伪对照。

注意：本接口无 prepend 参数（与 torch.Tensor.register_hook 一致）；
多个 hook 的顺序契约取自 docs/source/notes/autograd.md:990-993：
同一节点上按注册顺序执行，后注册者可观察先注册者的修改。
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
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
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
class TestAutogradGraphNodeRegisterHook(TestCase):
    """Test cases for torch.autograd.graph.Node.register_hook."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _build_clone_graph(self):
        a = torch.zeros(3, requires_grad=True)
        b = a.clone()
        return a, b

    def test_hook_receives_grad_args_and_fires_once(self):
        """hook fires exactly once with (grad_inputs, grad_outputs) tuples."""
        from torch.utils.hooks import RemovableHandle

        a, b = self._build_clone_graph()
        calls = []

        def hook(grad_inputs, grad_outputs):
            calls.append((grad_inputs, grad_outputs))
            return None

        handle = b.grad_fn.register_hook(hook)
        self.assertIsInstance(handle, RemovableHandle)
        b.sum().backward()
        self.assertEqual(len(calls), 1)
        grad_inputs, grad_outputs = calls[0]
        self.assertIsInstance(grad_inputs, tuple)
        self.assertIsInstance(grad_outputs, tuple)
        self.assertEqual(len(grad_inputs), 1)
        self.assertEqual(len(grad_outputs), 1)
        torch.testing.assert_close(grad_outputs[0], torch.ones(3))
        torch.testing.assert_close(grad_inputs[0], torch.ones(3))
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_hook_can_replace_gradients(self):
        """A hook returning new grads replaces grad_inputs (docstring example)."""
        a, b = self._build_clone_graph()
        handle = b.grad_fn.register_hook(lambda gI, gO: (gO[0] * 2,))
        b.sum().backward()
        torch.testing.assert_close(a.grad, torch.full((3,), 2.0))

        handle.remove()
        a.grad = None
        b.sum().backward(retain_graph=True)
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_remove_stops_firing(self):
        """After handle.remove() the hook must not fire on later backwards."""
        a, b = self._build_clone_graph()
        counter = [0]

        def hook(gI, gO):
            counter[0] += 1
            return None

        handle = b.grad_fn.register_hook(hook)
        b.sum().backward()
        self.assertEqual(counter[0], 1)
        handle.remove()
        a.grad = None
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 1)
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_multiple_hooks_run_in_registration_order(self):
        """First-registered hook runs first; later hooks observe its change."""
        a, b = self._build_clone_graph()
        order = []

        def hook_one(gI, gO):
            order.append("one")
            return (gI[0] * 2.0,)

        def hook_two(gI, gO):
            order.append("two")
            # Observes the modification made by hook_one.
            torch.testing.assert_close(gI[0], torch.full((3,), 2.0))
            return (gI[0] * 2.0,)

        b.grad_fn.register_hook(hook_one)
        b.grad_fn.register_hook(hook_two)
        b.sum().backward()
        self.assertEqual(order, ["one", "two"])
        torch.testing.assert_close(a.grad, torch.full((3,), 4.0))

    def test_hook_fires_once_per_backward_call(self):
        """With retain_graph the hook fires exactly once per backward call."""
        a, b = self._build_clone_graph()
        counter = [0]

        def hook(gI, gO):
            counter[0] += 1
            return None

        b.grad_fn.register_hook(hook)
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 1)
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 2)


if __name__ == "__main__":
    run_tests()
