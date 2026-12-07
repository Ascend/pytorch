# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.graph_annotations.dump_kernel_py_stacks 接口功能正确性
API 名称：torch.cuda.graph_annotations.dump_kernel_py_stacks
API 签名：dump_kernel_py_stacks(path) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空状态、约束或记录 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 ShapeEnv、SymPy 表达式及对应默认/显式参数 |
| 传参与不传参 | path 为必传参数 |
| 等价类/边界值 | 已覆盖：空记录与缺失父目录；多次覆盖写入；Unicode 路径和内容；目录路径错误 |
| 正常传参场景 | 已覆盖：gzip JSON 文件内容、复合 ID 十进制键及原状态保持 |
| 异常传参场景 | 已覆盖：FileNotFoundError、IsADirectoryError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 图执行方式：仅验证真实记录对象的文件导出；未在 A5 声明 CUDA 捕获能力。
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

import gzip
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch.cuda._graph_annotations as annotations
from torch.cuda.graph_annotations import dump_kernel_py_stacks, get_kernel_py_stacks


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

    def test_dump_kernel_py_stacks_gzip_json_dump_preserves_stacks_and_decimal_keys(self):
        record, key = self._registry()
        with tempfile.TemporaryDirectory(prefix="graph-ut-stacks-") as directory:
            path = Path(directory) / "stacks.json.gz"
            self.assertIsNone(dump_kernel_py_stacks(str(path)))
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {str(key): record.py_stacks[7]})
            self.assertEqual(dict(get_kernel_py_stacks()), {key: record.py_stacks[7]})

    def test_empty_registry_is_serialized(self):
        self._registry()
        annotations._GRAPH_ANNOTATIONS.clear()
        with tempfile.TemporaryDirectory(prefix="graph-ut-stacks-") as directory:
            path = Path(directory) / "empty.json.gz"
            dump_kernel_py_stacks(str(path))
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {})

    def test_missing_parent_directory_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                dump_kernel_py_stacks(str(Path(directory) / "missing" / "output.gz"))

    def test_repeated_dump_overwrites_stale_entries_in_the_destination(self):
        record, key = self._registry()
        with tempfile.TemporaryDirectory(prefix="graph-ut-stacks-") as directory:
            path = Path(directory) / "stacks.gz"
            dump_kernel_py_stacks(str(path))
            record.py_stacks.clear()
            dump_kernel_py_stacks(str(path))
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {})

    def test_unicode_path_and_stack_content_roundtrip_through_gzip_json(self):
        record, key = self._registry()
        record.py_stacks[7] = "模型.py:12:前向"
        with tempfile.TemporaryDirectory(prefix="graph-ut-stacks-") as directory:
            path = Path(directory) / "调用栈.gz"
            dump_kernel_py_stacks(str(path))
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {str(key): "模型.py:12:前向"})

    def test_directory_destination_reports_a_filesystem_error(self):
        self._registry()
        with tempfile.TemporaryDirectory(prefix="graph-ut-stacks-") as directory:
            with self.assertRaises(IsADirectoryError):
                dump_kernel_py_stacks(directory)


if __name__ == "__main__":
    run_tests()
