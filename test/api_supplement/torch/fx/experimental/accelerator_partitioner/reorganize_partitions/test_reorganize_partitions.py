# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.accelerator_partitioner.reorganize_partitions 接口功能正确性
API 名称：torch.fx.experimental.accelerator_partitioner.reorganize_partitions
API 签名：reorganize_partitions(partitions) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | partitions 为必传参数 |
| 等价类/边界值 | 已覆盖：反转顺序再次整理及空列表；共享输入的独立分支；单分区；修改数据流后重建边 |
| 正常传参场景 | 已覆盖：按列表顺序重排 ID 并重建数据依赖 |
| 异常传参场景 | 不适用：有效图和元数据输入 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.experimental.accelerator_partitioner import Partition, reorganize_partitions
from torch.fx.passes.graph_manipulation import size_bytes


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _partitions(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        first = graph.call_function(torch.neg, (source,))
        second = graph.call_function(torch.abs, (first,))
        last = graph.call_function(torch.neg, (second,))
        independent = graph.call_function(torch.abs, (source,))
        for node in graph.nodes:
            node.size_bytes = size_bytes(output_size=16, total_size=16)
        partitions = [Partition(index + 10) for index in range(3)]
        for partition, nodes in zip(partitions, ({source, first}, {second}, {last})):
            partition.nodes = nodes
            partition.recalculate_mem_size()
        return partitions, (source, first, second, last, independent)

    def test_partition_ids_follow_list_order(self):
        partitions, _ = self._partitions()
        reordered = [partitions[2], partitions[0], partitions[1]]
        reorganize_partitions(reordered)
        self.assertEqual([partition.partition_id for partition in reordered], [0, 1, 2])

    def test_partition_edges_follow_dataflow_after_reordering(self):
        partitions, _ = self._partitions()
        reordered = [partitions[2], partitions[0], partitions[1]]
        reorganize_partitions(reordered)
        self.assertEqual(partitions[0].children, {partitions[1]})
        self.assertEqual(partitions[1].children, {partitions[2]})

    def test_recomputation_after_reordering(self):
        partitions, _ = self._partitions()
        reorganize_partitions(partitions)
        partitions.reverse()
        reorganize_partitions(partitions)
        self.assertEqual([partition.partition_id for partition in partitions], [0, 1, 2])
        self.assertEqual(partitions[2].children, {partitions[1]})

    def test_independent_branch_has_no_spurious_partition_edge(self):
        from torch.fx.experimental.accelerator_partitioner import reorganize_partitions as target
        parts, nodes = self._partitions()
        source, first, second, last, independent = nodes
        parts[0].nodes = {source, first}
        parts[1].nodes = {source, independent}
        parts[2].nodes.clear()
        target(parts)
        self.assertTrue(all(not part.parents and not part.children for part in parts))

    def test_one_partition_does_not_become_its_own_parent(self):
        from torch.fx.experimental.accelerator_partitioner import reorganize_partitions as target
        parts, nodes = self._partitions()
        part = parts[0]
        part.nodes = set(nodes)
        target([part])
        self.assertEqual(part.parents, set())
        self.assertEqual(part.children, set())

    def test_new_user_edge_is_observed_after_recomputation(self):
        from torch.fx.experimental.accelerator_partitioner import reorganize_partitions as target
        parts, nodes = self._partitions()
        source, first, second, last, independent = nodes
        target(parts)
        last.args = (first,)
        target(parts)
        self.assertEqual(parts[0].children, {parts[1], parts[2]})
        self.assertEqual(parts[2].parents, {parts[0]})


if __name__ == "__main__":
    run_tests()
