# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.Node.metadata 接口功能正确性
API 名称：torch.autograd.graph.Node.metadata
API 签名：Node.metadata -> dict（v2.15.0 graph.py:86-89 抽象声明为
         metadata(self) -> dict；THPNode 绑定侧为可读写 property，
         返回节点级 Python dict，上游 test_autograd.py:11042 演示可写入）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 新建节点 metadata 为空 dict（可写入）  | 已覆盖（stash_and_read_back）      |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参 property，返回 dict/Mapping     | 已覆盖（is_mapping_on_graph_node） |
| 传参与不传参 | property 只读访问，无参形态            | 已覆盖（is_mapping_on_graph_node） |
| 等价类/边界  | 中间节点 vs 叶子 AccumulateGrad 节点   | 已覆盖（is_mapping_on_graph_node） |
| 正常传参 | 写入键值后读回一致 | 写入读回一致；backward 后存续；删除后回到原大小 |
| 异常传参     | 无参数校验路径（无参 property）        | 不适用                             |
| 混合设备类型 | 图结构属性，与设备无关             | 不适用（CPU 可完整验证）           |

未覆盖项及原因：
- 未覆盖：torch.compile/FX 场景下 metadata 承载编译器标注（如
  nn_module_stack）的非空内容。需要完整的编译链路才能构造，eager 图
  节点的 metadata 为空，无法在纯 eager 契约测试中伪造，不做伪对照。

注意：metadata 的读写均为 CPU 可验证的图结构契约，无需加速器。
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
class TestAutogradGraphNodeMetadata(TestCase):
    """Test cases for torch.autograd.graph.Node.metadata."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _build_graph(self):
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        return x, w, y

    def test_metadata_is_mapping_on_graph_node(self):
        """metadata is a Mapping on both an eager op node and AccumulateGrad."""
        from collections.abc import Mapping

        x, w, y = self._build_graph()
        node = y.grad_fn
        self.assertIsInstance(node, torch.autograd.graph.Node)
        self.assertIsInstance(node.metadata, Mapping)

        # Leaf-side AccumulateGrad node, reached through the graph edges.
        acc = node.next_functions[0][0].next_functions[0][0]
        # torch 2.15 may return the C++ qualified name for AccumulateGrad;
        # compare the last "::" segment so the assertion tracks the op contract.
        self.assertEqual(acc.name().rsplit("::", 1)[-1], "AccumulateGrad")
        self.assertIsInstance(acc.metadata, Mapping)

    def test_metadata_stash_and_read_back(self):
        """A value stashed on node.metadata must be readable back unchanged."""
        x, w, y = self._build_graph()
        node = y.grad_fn
        probe = {"tag": "ut"}
        node.metadata["ut_probe_key"] = probe
        self.assertIs(node.metadata["ut_probe_key"], probe)
        self.assertEqual(len(node.metadata), 1)

    def test_metadata_isolated_between_nodes(self):
        """metadata dicts of two distinct nodes must not share entries."""
        x, w, y = self._build_graph()
        node_a = y.grad_fn
        y2 = (x * w * 2.0).sum()
        node_b = y2.grad_fn
        self.assertIsNot(node_a, node_b)
        node_a.metadata["ut_only_a"] = 1
        self.assertNotIn("ut_only_a", node_b.metadata)
        self.assertEqual(len(node_b.metadata), 0)

    def test_metadata_survives_backward(self):
        """An entry stashed before backward stays readable after the engine runs."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        y.grad_fn.metadata["ut_stage"] = "pre"
        y.backward()
        self.assertEqual(y.grad_fn.metadata.get("ut_stage"), "pre")

    def test_metadata_delete_roundtrip(self):
        """A deleted entry disappears and the dict returns to its prior size."""
        x = torch.randn(3, requires_grad=True)
        w = torch.randn(3, requires_grad=True)
        y = (x * w).sum()
        node = y.grad_fn
        size_before = len(node.metadata)
        node.metadata["ut_tmp"] = 123
        self.assertIn("ut_tmp", node.metadata)
        del node.metadata["ut_tmp"]
        self.assertNotIn("ut_tmp", node.metadata)
        self.assertEqual(len(node.metadata), size_before)


if __name__ == "__main__":
    run_tests()
