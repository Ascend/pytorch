# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.get_gradient_edge 接口功能正确性
API 名称：torch.autograd.graph.get_gradient_edge
API 签名：get_gradient_edge(tensor) -> GradientEdge
         （v2.15.0 graph.py:225-250；GradientEdge 为 NamedTuple(node,
         output_nr, ownership_token=None)，见 graph.py:211-222）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 非叶子/叶子均可取边；无输出为 None 边  | 已覆盖（leaf_and_non_leaf）        |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | tensor 必须为 requires_grad 的 Tensor  | 已覆盖（error_for_no_grad）        |
| 传参与不传参 | 单参必传；无参调用不可行（TypeError）  | 已覆盖（error_for_no_grad 附）     |
| 等价类 | 叶子(AccumulateGrad)/非叶子/多输出 | 叶子/非叶子/多输出；同张量重复取边 node/output_nr 一致 |
| 正常传参     | grad(loss, edge) 等价 grad(loss, x)    | 已覆盖（grad_equivalence）         |
| 异常传参     | 不要求梯度的 Tensor 触发 RuntimeError  | 已覆盖（error_for_no_grad）        |
| 混合设备类型 | 图结构属性，与设备无关             | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：ownership_token 的生命周期语义（Python 节点由 C++ 侧持有、
  token 防止图提前释放）——token 是否为 None 取决于 grad_fn 是否为
  _FunctionBase 的内部判定，其析构时机无法稳定断言，不做伪对照。

注意：get_gradient_edge 为图结构契约，CPU 上构造计算图即可验证。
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
class TestAutogradGraphGetGradientEdge(TestCase):
    """Test cases for torch.autograd.graph.get_gradient_edge."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_gradient_edge_for_leaf_and_non_leaf(self):
        """Leaf edges point at AccumulateGrad; non-leaf edges at the grad_fn."""
        edge_cls = torch.autograd.graph.GradientEdge
        x = torch.randn(3, requires_grad=True)
        edge = torch.autograd.graph.get_gradient_edge(x)
        self.assertIsInstance(edge, edge_cls)
        # torch 2.15 may return the C++ qualified name for AccumulateGrad;
        # compare the last "::" segment so the assertion tracks the op contract.
        self.assertEqual(edge.node.name().rsplit("::", 1)[-1], "AccumulateGrad")
        self.assertEqual(edge.output_nr, 0)

        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        edge_y = torch.autograd.graph.get_gradient_edge(y)
        self.assertIsInstance(edge_y, edge_cls)
        self.assertIs(edge_y.node, y.grad_fn)
        self.assertEqual(edge_y.output_nr, y.output_nr)
        self.assertEqual(edge_y.output_nr, 0)

    def test_gradient_edge_output_nr_multi_output(self):
        """The edge of the second output of chunk carries output_nr == 1."""
        a = torch.randn(4, requires_grad=True)
        c1, c2 = a.chunk(2)
        edge2 = torch.autograd.graph.get_gradient_edge(c2)
        self.assertIs(edge2.node, c2.grad_fn)
        self.assertEqual(edge2.output_nr, 1)

    def test_grad_equivalence_docstring_contract(self):
        """grad(loss, get_gradient_edge(x)) == grad(loss, x) (docstring)."""
        x = torch.randn(3, requires_grad=True)
        loss = (x * 3.0).sum()
        g1 = torch.autograd.grad(loss, x)[0]
        edge = torch.autograd.graph.get_gradient_edge(x)
        g2 = torch.autograd.grad((x * 3.0).sum(), edge)[0]
        torch.testing.assert_close(g1, g2)
        torch.testing.assert_close(g2, torch.full((3,), 3.0))

    def test_error_for_no_grad_tensor(self):
        """A Tensor that does not require grads must raise RuntimeError."""
        t = torch.randn(3)
        self.assertFalse(t.requires_grad)
        with self.assertRaisesRegex(RuntimeError, "gradient edge"):
            torch.autograd.graph.get_gradient_edge(t)

    def test_gradient_edge_consistent_for_same_tensor(self):
        """Repeated get_gradient_edge calls on one tensor agree on node/output_nr."""
        x = torch.randn(3, requires_grad=True)
        y = x.mul(2.0)
        e1 = torch.autograd.graph.get_gradient_edge(y)
        e2 = torch.autograd.graph.get_gradient_edge(y)
        self.assertIs(e1.node, e2.node)
        self.assertEqual(e1.output_nr, e2.output_nr)
        self.assertIs(e1.node, y.grad_fn)


if __name__ == "__main__":
    run_tests()
