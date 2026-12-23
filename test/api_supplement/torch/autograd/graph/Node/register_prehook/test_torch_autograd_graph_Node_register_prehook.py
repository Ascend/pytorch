# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.Node.register_prehook 接口功能正确性
API 名称：torch.autograd.graph.Node.register_prehook
API 签名：register_prehook(self, fn) -> RemovableHandle
         （v2.15.0 graph.py:150-183；fn 签名
         hook(grad_outputs: Tuple[Tensor]) -> Tuple[Tensor] or None，
         返回可 remove 的句柄）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | grad_outputs 为非空元组                | 已覆盖（prehook_receives_grad）    |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | fn 单参可调用对象，返回句柄类型        | 已覆盖（prehook_receives_grad）    |
| 传参与不传参 | fn 必传；注册后反传必触发              | 已覆盖（prehook_receives_grad）    |
| 等价类/边界  | 返回 None（不改梯度）vs 返回新梯度     | 已覆盖（can_replace_grad_outputs） |
| 正常传参 | 新 grad_outputs 传导为 2 倍梯度 | 梯度传导 2 倍；retain_graph 下每次 backward 恰触发一次 |
| 异常传参     | remove 后不再触发（注销契约）          | 已覆盖（remove_stops_firing）      |
| 混合设备类型 | 反向 prehook 语义与设备无关            | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：prehook 与 Tensor hook / 节点执行之间的全局时序（六阶段顺序
  见 docs/source/notes/autograd.md:979-988）——该顺序由引擎实现保证，
  本文件只锁定 prehook 自身契约；跨阶段时序需要组合多个 API 构造，
  属于集成场景，不做伪对照。

注意：本接口无 prepend 参数；同一节点多个 prehook 按注册顺序执行
（上游 test_autograd.py:2212-2219 注释即为此契约）。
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
class TestAutogradGraphNodeRegisterPrehook(TestCase):
    """Test cases for torch.autograd.graph.Node.register_prehook."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _build_clone_graph(self):
        a = torch.zeros(3, requires_grad=True)
        b = a.clone()
        return a, b

    def test_prehook_receives_grad_outputs_and_fires_once(self):
        """prehook fires once with the node's incoming grad_outputs tuple."""
        from torch.utils.hooks import RemovableHandle

        a, b = self._build_clone_graph()
        calls = []

        def prehook(grad_outputs):
            calls.append(grad_outputs)
            return None

        handle = b.grad_fn.register_prehook(prehook)
        self.assertIsInstance(handle, RemovableHandle)
        b.sum().backward()
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0], tuple)
        self.assertEqual(len(calls[0]), 1)
        torch.testing.assert_close(calls[0][0], torch.ones(3))
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_prehook_can_replace_grad_outputs(self):
        """Returning new grads from prehook replaces grad_outputs (doctest)."""
        a, b = self._build_clone_graph()
        handle = b.grad_fn.register_prehook(lambda gO: (gO[0] * 2,))
        b.sum().backward()
        torch.testing.assert_close(a.grad, torch.full((3,), 2.0))

        handle.remove()
        a.grad = None
        b.sum().backward(retain_graph=True)
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_remove_stops_firing(self):
        """After handle.remove() the prehook must not fire again."""
        a, b = self._build_clone_graph()
        counter = [0]

        def prehook(gO):
            counter[0] += 1
            return None

        handle = b.grad_fn.register_prehook(prehook)
        b.sum().backward()
        self.assertEqual(counter[0], 1)
        handle.remove()
        a.grad = None
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 1)
        torch.testing.assert_close(a.grad, torch.ones(3))

    def test_multiple_prehooks_run_in_registration_order(self):
        """First-registered prehook runs first; later one observes its change."""
        a, b = self._build_clone_graph()
        order = []

        def prehook_one(gO):
            order.append("one")
            return (gO[0] * 2.0,)

        def prehook_two(gO):
            order.append("two")
            torch.testing.assert_close(gO[0], torch.full((3,), 2.0))
            return (gO[0] * 2.0,)

        b.grad_fn.register_prehook(prehook_one)
        b.grad_fn.register_prehook(prehook_two)
        b.sum().backward()
        self.assertEqual(order, ["one", "two"])
        torch.testing.assert_close(a.grad, torch.full((3,), 4.0))

    def test_prehook_fires_once_per_backward_call(self):
        """With retain_graph the prehook fires exactly once per backward call."""
        a, b = self._build_clone_graph()
        counter = [0]

        def prehook(gO):
            counter[0] += 1
            return None

        b.grad_fn.register_prehook(prehook)
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 1)
        b.sum().backward(retain_graph=True)
        self.assertEqual(counter[0], 2)


if __name__ == "__main__":
    run_tests()
