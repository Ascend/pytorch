# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveWriter.count_prefix 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveWriter.count_prefix
API 签名：count_prefix(self, prefix: str) -> int

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 空前缀统计全部记录；无匹配前缀返回 0 | 已覆盖（count_prefix_observable、empty_prefix_counts_every_record） |
| 参数类型         | 前缀按字符串前缀匹配，不是子串匹配 | 已覆盖（prefix_is_not_a_substring_match） |
| 传参与不传参     | 不适用：prefix 为必填位置参数 | 未覆盖：无参数 |
| 等价类/边界值    | 目录前缀；每写一条计数加一 | 已覆盖（counts_directory_prefix、tracks_each_write） |
| 正常传参场景     | 上游用它分配不重复的文件序号 | 已覆盖（allocates_sequential_indices） |
| 异常传参场景     | 不适用：任何字符串前缀均合法 | 未覆盖：无异常路径 |
| 混合设备类型     | 纯 CPU 文件 IO，不涉及 | 未覆盖：不涉及设备迁移 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.export.pt2_archive 是纯 Python + zipfile 实现，公开成员为
  PT2ArchiveReader / PT2ArchiveWriter / is_pt2_package，与加速器后端无关，未换绑。
- 因此同一份代码在 NPU 与 CUDA 上执行路径完全一致。

每种错误实现的失效点见各用例 docstring；未列具体失效的断言不作为唯一断言。
未覆盖项及原因：
- 损坏归档/越权路径读取的异常行为未覆盖：上游归档格式内部契约，本文件守护读写契约。
"""
import os
import shutil
import tempfile
import unittest

import torch
import torch.export.pt2_archive  # noqa: F401

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Only probe devices when the supplement suite actually runs; default CI
# collection skips via the class-level skipUnless below.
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
    # No torch_npu (plain CUDA/CPU box): fall back to stdlib TestCase.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestExportPt2ArchiveWriterCountPrefix(TestCase):
    """Test cases for torch.export.pt2_archive.PT2ArchiveWriter.count_prefix."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.tmpdir = tempfile.mkdtemp(prefix="pt2_arch_")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.archive_path = os.path.join(self.tmpdir, "archive")

    def _write_archive(self):
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("a.txt", "hello")
            writer.write_bytes("b.bin", b"\x00\x01\x02")

    def _reader(self):
        return torch.export.pt2_archive.PT2ArchiveReader(self.archive_path)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_count_prefix_observable(self):
        """count_prefix(prefix) counts the written records starting with prefix."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("a.txt", "hello")
            writer.write_bytes("b.bin", b"\x00\x01\x02")
            self.assertEqual(writer.count_prefix("a.txt"), 1)
            self.assertEqual(writer.count_prefix("a"), 1)
            self.assertEqual(writer.count_prefix("b"), 1)
            self.assertEqual(writer.count_prefix(""), 2)
            self.assertEqual(writer.count_prefix("z"), 0)

    def test_prefix_is_not_a_substring_match(self):
        """Only records that *start with* the prefix are counted."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("abc.txt", "1")
            writer.write_string("xabc.txt", "2")
            self.assertEqual(writer.count_prefix("abc"), 1)
            self.assertEqual(writer.count_prefix("txt"), 0)
            self.assertEqual(writer.count_prefix("xabc.txt"), 1)

    def test_counts_directory_prefix(self):
        """A directory prefix counts every record stored below that directory."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("models/a.json", "1")
            writer.write_string("models/b.json", "2")
            writer.write_string("extra/a.txt", "3")
            self.assertEqual(writer.count_prefix("models/"), 2)
            self.assertEqual(writer.count_prefix("extra/"), 1)
            self.assertEqual(writer.count_prefix("models/a.json"), 1)

    def test_tracks_each_write(self):
        """The count increases by one per matching write and ignores other records."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            self.assertEqual(writer.count_prefix("w/"), 0)
            writer.write_bytes("w/one.bin", b"1")
            self.assertEqual(writer.count_prefix("w/"), 1)
            writer.write_bytes("w/two.bin", b"2")
            self.assertEqual(writer.count_prefix("w/"), 2)
            writer.write_bytes("other.bin", b"3")
            self.assertEqual(writer.count_prefix("w/"), 2)
            self.assertEqual(writer.count_prefix("other.bin"), 1)

    def test_allocates_sequential_indices(self):
        """Upstream usage: the count yields the next free index for a name family.

        Failure it exposes: a count that skips or repeats an index makes the
        second write collide (RuntimeError) or leaves a gap in the names.
        """
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            names = []
            for _ in range(3):
                index = writer.count_prefix("weights/weight_")
                name = "weights/weight_%d" % index
                writer.write_bytes(name, bytes([index]))
                names.append(name)
            self.assertEqual(names, ["weights/weight_0", "weights/weight_1", "weights/weight_2"])
        with self._reader() as reader:
            self.assertEqual(
                [reader.read_bytes(name) for name in names], [b"\x00", b"\x01", b"\x02"]
            )

    def test_empty_prefix_counts_every_record(self):
        """An empty prefix matches every record written so far."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("a.txt", "1")
            writer.write_bytes("b.bin", b"2")
            writer.write_string("c.md", "3")
            self.assertEqual(writer.count_prefix(""), 3)


if __name__ == "__main__":
    run_tests()
