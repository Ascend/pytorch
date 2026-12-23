# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.Node.next_functions 接口功能正确性
API 名称：torch.autograd.graph.Node.next_functions
API 签名：Node.next_functions -> tuple[tuple[Optional[Node], int], ...]
         （v2.15.0 graph.py:75-84 property；每项为 (Node, int) 二元组，
         Node 为 None 表示该输入不需要梯度，int 为对端输出序号）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 非空：至少含一条边；None 边为边界形态  | 已覆盖（none_for_non_grad_input）  |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参 property，返回 tuple            | 已覆盖（structure_for_mul_sum）    |
| 传参与不传参 | property 只读访问，无参形态            | 已覆盖（structure_for_mul_sum）    |
| 等价类 | 单输出/多输出（output_nr）两种形态 | 单输出/多输出（output_nr）；三算子深链拓扑序 |
| 正常传参     | 边指向的 Node 与 int 序号可被指认      | 已覆盖（structure_for_mul_sum）    |
| 异常传参     | property 无 setter，赋值必须抛 AttributeError | 已覆盖（is_read_only）      |
| 混合设备类型 | 图拓扑属性，与设备无关             | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：引擎执行期 next_functions 的动态变化（如 CopySlices 重写边）
  依赖 in-place 视图等特殊前向，且断言依赖引擎内部节点组合顺序，源码
  未给稳定契约，不做伪对照。

注意：next_functions 为图拓扑契约，CPU 上构造计算图即可验证。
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
class TestAutogradGraphNodeNextFunctions(TestCase):
    """Test cases for torch.autograd.graph.Node.next_functions."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_next_functions_structure_for_mul_sum(self):
        """y=(x*w).sum(): SumBackward0 -> MulBackward0 -> two AccumulateGrad."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        sum_node = y.grad_fn
        nfs = sum_node.next_functions
        self.assertIsInstance(nfs, tuple)
        self.assertEqual(len(nfs), 1)
        edge = nfs[0]
        self.assertIsInstance(edge, tuple)
        self.assertEqual(len(edge), 2)
        mul_node, out_idx = edge
        self.assertIsInstance(mul_node, torch.autograd.graph.Node)
        self.assertEqual(mul_node.name(), "MulBackward0")
        self.assertEqual(out_idx, 0)
        mul_edges = mul_node.next_functions
        self.assertEqual(len(mul_edges), 2)
        for acc_node, acc_idx in mul_edges:
            self.assertIsInstance(acc_node, torch.autograd.graph.Node)
            # torch 2.15 may return the C++ qualified name for AccumulateGrad;
            # compare the last "::" segment so the assertion tracks the op contract.
            self.assertEqual(acc_node.name().rsplit("::", 1)[-1], "AccumulateGrad")
            self.assertEqual(acc_idx, 0)

    def test_next_functions_none_for_non_grad_input(self):
        """An input that does not require gradients contributes a None node."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        c = x * w + torch.ones(3)
        nfs = c.grad_fn.next_functions
        self.assertEqual(len(nfs), 2)
        nodes = [n for n, _ in nfs]
        self.assertIsNone(nodes[1])
        self.assertEqual(nfs[0][0].name(), "MulBackward0")
        self.assertEqual(nfs[1][1], 0)

    def test_next_functions_output_index_multi_output(self):
        """The int of an edge is the input function's output index."""
        a = torch.randn(4, requires_grad=True)
        c1, c2 = a.chunk(2)
        self.assertEqual(c2.output_nr, 1)
        y = c1 * c2
        nfs = y.grad_fn.next_functions
        self.assertEqual(len(nfs), 2)
        # Both chunk outputs share the same ChunkBackward node.
        self.assertIs(nfs[0][0], c1.grad_fn)
        self.assertIs(nfs[1][0], c2.grad_fn)
        self.assertIs(nfs[0][0], nfs[1][0])
        self.assertEqual(nfs[0][1], 0)
        self.assertEqual(nfs[1][1], 1)

    def test_next_functions_is_read_only(self):
        """next_functions is a read-only property; assignment must raise."""
        x = torch.randn(3, requires_grad=True)
        y = x.mul(2.0)
        node = y.grad_fn
        with self.assertRaises(AttributeError):
            node.next_functions = ()

    def test_next_functions_deep_chain_order(self):
        """A three-op chain exposes edges in true data-flow order."""
        x = torch.randn(3, requires_grad=True)
        y = x.mul(2.0).add(1.0).exp()
        node = y.grad_fn
        self.assertEqual(node.name(), "ExpBackward0")
        add_node = node.next_functions[0][0]
        self.assertEqual(add_node.name(), "AddBackward0")
        mul_node = add_node.next_functions[0][0]
        self.assertEqual(mul_node.name(), "MulBackward0")
        acc_edges = mul_node.next_functions
        self.assertEqual(
            acc_edges[0][0].name().rsplit("::", 1)[-1], "AccumulateGrad")


if __name__ == "__main__":
    run_tests()
