# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.graph_annotations.get_kernel_py_stacks 接口功能正确性
API 名称：torch.cuda.graph_annotations.get_kernel_py_stacks
API 签名：get_kernel_py_stacks() -> Mapping[int, str]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 不适用：该函数无形参 |
| 等价类/边界值 | 已覆盖：新增/删除、空视图和不存在的 ID；不同图的相同节点 ID；快照与实时视图；成员查询 |
| 正常传参场景 | 已覆盖：实际记录对象的只读实时视图及 ID 组合 |
| 异常传参场景 | 已覆盖：KeyError、TypeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 图执行方式：仅验证记录视图语义；CUDA 捕获和驱动记录路径需用户在 GPU 验证。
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

from unittest.mock import patch
import torch.cuda._graph_annotations as annotations
from torch.cuda.graph_annotations import get_kernel_py_stacks


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _registry(self):
        isolation = patch.dict(annotations._GRAPH_ANNOTATIONS, {}, clear=True)
        self.addCleanup(isolation.stop)
        isolation.start()
        record = annotations._GraphAnnotations()
        record.py_stacks[7] = "model.py:12:forward\nmodel.py:3:call"
        annotations._GRAPH_ANNOTATIONS[3] = record
        return record, (3 << 32) | 7

    def test_live_view_exposes_new_stacks(self):
        record, _ = self._registry()
        view = get_kernel_py_stacks()
        record.py_stacks[8] = "next.py:2:launch"
        self.assertEqual(view[(3 << 32) | 8], "next.py:2:launch")
        self.assertEqual(len(view), 2)

    def test_stack_view_rejects_writes(self):
        _, key = self._registry()
        view = get_kernel_py_stacks()
        with self.assertRaises(TypeError):
            view[key] = "changed"

    def test_removed_entries_disappear_and_missing_ids_raise(self):
        record, key = self._registry()
        view = get_kernel_py_stacks()
        record.py_stacks.clear()
        self.assertEqual(dict(view), {})
        with self.assertRaises(KeyError):
            _ = view[key]
        annotations._GRAPH_ANNOTATIONS.clear()
        self.assertEqual(len(view), 0)

    def test_same_node_id_in_different_graphs_uses_distinct_composite_keys(self):
        record, key = self._registry()
        second = annotations._GraphAnnotations()
        second.py_stacks[7] = "second.py:1:launch"
        annotations._GRAPH_ANNOTATIONS[4] = second
        view = get_kernel_py_stacks()
        self.assertEqual(view[key], record.py_stacks[7])
        self.assertEqual(view[4 << 32 | 7], "second.py:1:launch")
        self.assertEqual(len(view), 2)

    def test_copied_snapshot_remains_stable_when_live_entries_disappear(self):
        record, key = self._registry()
        view = get_kernel_py_stacks()
        snapshot = dict(view)
        record.py_stacks.clear()
        self.assertIn(key, snapshot)
        self.assertNotIn(key, view)

    def test_membership_does_not_add_missing_graph_entries(self):
        _, key = self._registry()
        view = get_kernel_py_stacks()
        self.assertIn(key, view)
        self.assertNotIn(99 << 32 | 7, view)
        self.assertEqual(set(annotations._GRAPH_ANNOTATIONS), {3})


if __name__ == "__main__":
    run_tests()
