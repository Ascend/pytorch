# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.Node.name 接口功能正确性
API 名称：torch.autograd.graph.Node.name
API 签名：name(self) -> str（v2.15.0 graph.py:61-73，方法形态，
         返回 autograd 节点名，如 CloneBackward0）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 返回值必须为非空字符串                 | 已覆盖（returns_str_for_graph）    |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参方法，返回 str 类型              | 已覆盖（returns_str_for_graph）    |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类 | 算子节点/叶子 AccumulateGrad/克隆节点 | 算子节点/叶子/克隆节点；不同算子名互异；重复调用稳定 |
| 正常传参     | 节点名与算子后端名一一对应             | 已覆盖（sum_mul_names、clone_*）   |
| 异常传参     | 无异常路径（无入参不触发参数校验）     | 不适用                             |
| 混合设备类型 | 图结构属性，与设备无关             | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：自定义 torch.autograd.Function 子类节点 name() 的拼接规则
  （后缀 Backward 的具体格式属于实现细节且随版本可能变化，源码未给出
  稳定契约），不做伪对照。

注意：name() 是图结构契约，CPU 上构造计算图即可验证，无需加速器。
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
class TestAutogradGraphNodeName(TestCase):
    """Test cases for torch.autograd.graph.Node.name."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_name_returns_str_for_graph_nodes(self):
        """name() returns a non-empty str for nodes of a real graph."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        node = y.grad_fn
        self.assertIsInstance(node, torch.autograd.graph.Node)
        self.assertIsInstance(node.name(), str)
        self.assertTrue(len(node.name()) > 0)
        mul_node = node.next_functions[0][0]
        self.assertIsInstance(mul_node.name(), str)
        self.assertTrue(len(mul_node.name()) > 0)

    def test_name_matches_op_backward_names(self):
        """Names map 1:1 to the ops that created the nodes."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        self.assertEqual(y.grad_fn.name(), "SumBackward0")
        mul_node = y.grad_fn.next_functions[0][0]
        self.assertEqual(mul_node.name(), "MulBackward0")

    def test_name_for_clone_and_accumulate_grad(self):
        """CloneBackward0 for a cloned tensor and AccumulateGrad for a leaf."""
        a = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
        b = a.clone()
        self.assertIsInstance(b.grad_fn, torch.autograd.graph.Node)
        self.assertEqual(b.grad_fn.name(), "CloneBackward0")
        acc = b.grad_fn.next_functions[0][0]
        self.assertEqual(acc.name().rsplit("::", 1)[-1], "AccumulateGrad")

    def test_name_stable_across_repeated_calls(self):
        """Repeated name() calls on the same node return the identical string."""
        x = torch.randn(3, requires_grad=True)
        y = x.exp()
        node = y.grad_fn
        first = node.name()
        self.assertEqual(first, node.name())
        self.assertEqual(first, "ExpBackward0")

    def test_name_distinct_for_distinct_ops(self):
        """Different ops applied to the same input produce distinct node names."""
        x = torch.randn(3, requires_grad=True)
        names = {
            x.mul(2.0).grad_fn.name(),
            x.add(2.0).grad_fn.name(),
            x.exp().grad_fn.name(),
        }
        self.assertEqual(len(names), 3)


if __name__ == "__main__":
    run_tests()
