# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveWriter 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveWriter
API 签名：PT2ArchiveWriter(archive_path_or_buffer: FileLike)（上下文管理器）

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 空归档（不写任何记录）退出后仍是合法 pt2 包 | 已覆盖（exit_of_empty_archive_is_valid_pt2） |
| 参数类型         | 路径字符串与内存 buffer 两种目标 | 已覆盖（context_writes_and_closes、buffer_target_roundtrip） |
| 传参与不传参     | with 语句进入返回 writer 自身；退出自动收尾 | 已覆盖（context_manager_returns_the_writer） |
| 等价类/边界值    | with 体内抛异常时退出仍收尾 | 已覆盖（exit_finalizes_even_when_body_raises） |
| 等价类/边界值    | 预写 archive_format 时退出不重复写 | 已覆盖（exit_writes_format_and_version_once） |
| 正常传参场景     | 多级目录记录名可写可读 | 已覆盖（nested_record_names_roundtrip） |
| 异常传参场景     | 不适用：构造无校验参数，异常由 write_* / close 单独守护 | 未覆盖：无独立异常路径 |
| 混合设备类型     | 纯 CPU 文件 IO，不涉及 | 未覆盖：不涉及设备迁移 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.export.pt2_archive 是纯 Python + zipfile 实现，公开成员为
  PT2ArchiveReader / PT2ArchiveWriter / is_pt2_package，与加速器后端无关，未换绑。
- 因此同一份代码在 NPU 与 CUDA 上执行路径完全一致。

每种错误实现的失效点见各用例 docstring；未列具体失效的断言不作为唯一断言。
未覆盖项及原因：
- 损坏归档/越权路径读取的异常行为未覆盖：上游归档格式内部契约，本文件守护读写契约。
"""
import io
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
class TestExportPt2ArchiveWriter(TestCase):
    """Test cases for torch.export.pt2_archive.PT2ArchiveWriter."""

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
    def test_writer_context_writes_and_closes(self):
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            self.assertIsInstance(writer, PT2.PT2ArchiveWriter)
            writer.write_string("a.txt", "hello")
        reader = PT2.PT2ArchiveReader(self.archive_path)
        self.assertIn("a.txt", list(reader.get_file_names()))

    def test_context_manager_returns_the_writer(self):
        """Entering the context yields the very writer object being written to.

        Failure it exposes: an __enter__ that returns a different object leaves
        the records written through the yielded object out of the archive.
        """
        PT2 = torch.export.pt2_archive
        writer = PT2.PT2ArchiveWriter(self.archive_path)
        with writer as entered:
            self.assertIs(entered, writer)
            entered.write_string("a.txt", "hello")
        self.assertEqual(self._reader().read_string("a.txt"), "hello")

    def test_exit_finalizes_even_when_body_raises(self):
        """An exception in the body still finalizes the records written before it."""
        PT2 = torch.export.pt2_archive
        with self.assertRaisesRegex(ValueError, "body failure"):
            with PT2.PT2ArchiveWriter(self.archive_path) as writer:
                writer.write_string("a.txt", "hello")
                raise ValueError("body failure")
        with self._reader() as reader:
            self.assertEqual(reader.read_string("a.txt"), "hello")
            self.assertEqual(reader.read_string("archive_format"), "pt2")

    def test_exit_writes_format_and_version_once(self):
        """Exit adds archive_format / archive_version only when they are missing.

        Failure it exposes: an unconditional second write of archive_format
        raises "Tried to serialize file twice" when the context exits.
        """
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("archive_format", "pt2")
        with self._reader() as reader:
            names = list(reader.get_file_names())
            self.assertIn("archive_format", names)
            self.assertIn("archive_version", names)
            self.assertEqual(reader.read_string("archive_format"), "pt2")

    def test_exit_of_empty_archive_is_valid_pt2(self):
        """Exiting without writing any record still yields a readable pt2 archive."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path):
            pass
        with self._reader() as reader:
            self.assertEqual(reader.read_string("archive_format"), "pt2")
            self.assertIsInstance(reader.archive_version(), int)

    def test_buffer_target_roundtrip(self):
        """An in-memory buffer is accepted as the archive target and reads back."""
        PT2 = torch.export.pt2_archive
        buffer = io.BytesIO()
        with PT2.PT2ArchiveWriter(buffer) as writer:
            writer.write_string("k.txt", "value")
        buffer.seek(0)
        with PT2.PT2ArchiveReader(buffer) as reader:
            self.assertEqual(reader.read_string("k.txt"), "value")

    def test_nested_record_names_roundtrip(self):
        """Records stored under nested directories are written and read back."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("models/model.json", "{}")
            writer.write_bytes("extra/foo.bin", b"\x01")
        with self._reader() as reader:
            self.assertIn("models/model.json", list(reader.get_file_names()))
            self.assertIn("extra/foo.bin", list(reader.get_file_names()))
            self.assertEqual(reader.read_string("models/model.json"), "{}")
            self.assertEqual(reader.read_bytes("extra/foo.bin"), b"\x01")


if __name__ == "__main__":
    run_tests()
