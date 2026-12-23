# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.node_creation_hook 接口功能正确性
API 名称：torch.autograd.graph.node_creation_hook
API 签名：node_creation_hook(hook)（上下文管理器类，v2.15.0
         graph.py:499-571；hook(node: Node) -> None，__enter__ 压栈
         _push_node_creation_hook，__exit__ 出栈自动还原）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | hook 回调实参必须为完整 Node 对象      | 已覆盖（hook_receives_node_and_correct_count） |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | hook 为单参可调用对象；非可调用被拒绝  | 已覆盖（hook_receives_node_and_correct_count、non_callable_hook_rejected） |
| 传参与不传参 | hook 必传；上下文内建图才触发          | 已覆盖（hook_not_active_after_exit、hook_not_called_without_grad） |
| 等价类/边界  | 退出后不再触发 / 嵌套两层均触发 / 多算子按建图顺序逐个触发 | 已覆盖（nested_hooks_both_fire、hook_sees_every_node_in_creation_order） |
| 正常传参     | 触发次数与节点身份一一对应             | 已覆盖（hook_receives_node_and_correct_count、hook_sees_every_node_in_creation_order） |
| 异常传参     | 回调异常原样抛出 | 已覆盖（hook_exception_propagates_and_does_not_leak） |
| 异常传参     | 回调必须返回 None；回调内不得建节点 | 已覆盖（hook_must_return_none、hook_cannot_create_nodes） |
| 混合设备类型 | 建图回调，与设备无关               | 不适用（CPU 可完整验证）           |

每种错误实现的失效点：
- hook 只对部分节点触发或顺序错乱 → hook_sees_every_node_in_creation_order 的名字序列 / assertIs 失败；
- 退出后 hook 仍生效 / 回调抛错后 hook 泄漏 → hook_not_active_after_exit / hook_exception_propagates_and_does_not_leak 失败；
- no_grad 下仍然触发 → hook_not_called_without_grad 的计数断言失败。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- autograd 相关入口不在 torch_npu.npu.__all__ 内，transfer_to_npu 未换绑；
  其实现是纯 Python + C++ autograd 图基础设施，与加速器后端无关。
- 实测 torch.autograd.graph.node_creation_hook 是类（type）且无公开成员；
  torch.autograd.function.BackwardCFunction 的公开成员包含 set_output_grad_dtype。

未覆盖项及原因：
- 未覆盖：backward 线程上触发（create_graph=True 或 checkpoint 重算时
  建图仍触发 hook 的线程本地传播）——依赖引擎工作线程时序，单线程
  eager 契约测试无法稳定断言，不做伪对照。

注意：hook 通过 with 语句自动还原，无需手工注销；AccumulateGrad 节点
仅在首次接线进图时触发一次（源码 docstring note，graph.py:553-561）。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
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
class TestAutogradGraphNodeCreationHook(TestCase):
    """Test cases for torch.autograd.graph.node_creation_hook."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_hook_receives_node_and_correct_count(self):
        """hook receives the fresh Node; MulBackward + AccumulateGrad fire."""
        x = torch.randn(3, requires_grad=True)
        nodes = []
        with torch.autograd.graph.node_creation_hook(nodes.append):
            y = x * 2
        self.assertEqual(len(nodes), 2)
        for node in nodes:
            self.assertIsInstance(node, torch.autograd.graph.Node)
        # The op node is handed over fully wired: its backward edge exists.
        self.assertIs(nodes[1], y.grad_fn)
        self.assertEqual(y.grad_fn.name(), "MulBackward0")
        self.assertTrue(
            any(edge is nodes[0] for edge, _ in y.grad_fn.next_functions),
            "AccumulateGrad must be reachable from MulBackward0",
        )
        # torch 2.15 may return the C++ qualified name for AccumulateGrad;
        # compare the last "::" segment so the assertion tracks the op contract.
        self.assertEqual(nodes[0].name().rsplit("::", 1)[-1], "AccumulateGrad")

    def test_hook_not_active_after_exit(self):
        """No node is reported after the context manager exits (auto restore)."""
        x = torch.randn(3, requires_grad=True)
        nodes = []
        with torch.autograd.graph.node_creation_hook(nodes.append):
            y = x * 2
        count_inside = len(nodes)
        self.assertTrue(count_inside > 0)
        z = x * 3
        self.assertEqual(len(nodes), count_inside)
        self.assertNotIn(z.grad_fn, nodes)

    def test_nested_hooks_both_fire(self):
        """Nested context managers: every active hook fires per node, in order."""
        x = torch.randn(3, requires_grad=True)
        outer, inner = [], []
        with torch.autograd.graph.node_creation_hook(outer.append):
            with torch.autograd.graph.node_creation_hook(inner.append):
                y = x * 2
        self.assertEqual(len(outer), 2)
        self.assertEqual(len(inner), 2)
        self.assertIs(outer[1], y.grad_fn)
        self.assertIs(inner[1], y.grad_fn)

    def test_hook_sees_every_node_in_creation_order(self):
        """A three-op graph reports every node once, in creation order.

        Failure it exposes: a hook that fires for only some nodes, or out of
        order, fails the name sequence and the identity checks below.
        """
        x = torch.randn(3, requires_grad=True)
        nodes = []
        with torch.autograd.graph.node_creation_hook(nodes.append):
            y = (x * 2).mul(3).add(1)
        self.assertEqual(
            [node.name().rsplit("::", 1)[-1] for node in nodes],
            ["AccumulateGrad", "MulBackward0", "MulBackward0", "AddBackward0"],
        )
        self.assertIs(nodes[3], y.grad_fn)
        self.assertIs(nodes[2], nodes[3].next_functions[0][0])
        self.assertIs(nodes[1], nodes[2].next_functions[0][0])
        self.assertIs(nodes[0], nodes[1].next_functions[0][0])

    def test_hook_not_called_without_grad(self):
        """Ops that build no autograd graph do not fire the hook; grad ops do.

        Failure it exposes: a hook invoked for no_grad / requires_grad=False
        ops makes the first count non-zero.
        """
        x = torch.randn(3, requires_grad=True)
        nodes = []
        with torch.autograd.graph.node_creation_hook(nodes.append):
            with torch.no_grad():
                x * 2
            torch.randn(3) * 2
            self.assertEqual(len(nodes), 0)
            x * 2
        self.assertEqual(
            [node.name().rsplit("::", 1)[-1] for node in nodes],
            ["AccumulateGrad", "MulBackward0"],
        )

    def test_hook_exception_propagates_and_does_not_leak(self):
        """A raising hook fails the op with its own error and is gone afterwards."""
        x = torch.randn(3, requires_grad=True)

        def raising_hook(node):
            raise KeyError("hook failure")

        with self.assertRaisesRegex(KeyError, "hook failure"):
            with torch.autograd.graph.node_creation_hook(raising_hook):
                x * 2
        # The failed hook must not stay registered: later ops run normally and a
        # fresh hook still receives exactly the nodes created afterwards.
        later = []
        with torch.autograd.graph.node_creation_hook(later.append):
            x * 3
        self.assertEqual(len(later), 2)

    def test_hook_must_return_none(self):
        """A hook returning a non-None value makes the op raise RuntimeError."""
        x = torch.randn(3, requires_grad=True)

        def returning_hook(node):
            return True

        with self.assertRaisesRegex(RuntimeError, "must return None"):
            with torch.autograd.graph.node_creation_hook(returning_hook):
                x * 2

    def test_hook_cannot_create_nodes(self):
        """Creating an autograd node from inside the hook raises RuntimeError."""
        x = torch.randn(3, requires_grad=True)

        def nesting_hook(node):
            torch.ones(2, requires_grad=True) * 2
            return None

        with self.assertRaisesRegex(RuntimeError, "node creation hook"):
            with torch.autograd.graph.node_creation_hook(nesting_hook):
                x * 2

    def test_non_callable_hook_rejected(self):
        """A non-callable hook is rejected with TypeError when entering the context."""
        with self.assertRaises(TypeError):
            torch.autograd.graph.node_creation_hook(42).__enter__()


if __name__ == "__main__":
    run_tests()
