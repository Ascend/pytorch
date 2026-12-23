# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveWriter.close 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveWriter.close
API 签名：close(self) -> None

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | close 前归档不可读，close 后可读 | 已覆盖（archive_unreadable_until_close） |
| 参数类型         | 无入参；返回 None | 已覆盖（close_returns_none_and_keeps_records） |
| 传参与不传参     | 不适用：无参数 | 未覆盖：无参数 |
| 等价类/边界值    | 含全部 256 种字节值的记录 close 后原样读回 | 已覆盖（close_persists_all_byte_values） |
| 正常传参场景     | 显式 close 只收尾文件，`archive_format` 需由 with 退出或显式写入 | 已覆盖（close_returns_none_and_keeps_records） |
| 异常传参场景     | close 后再写 / 再 close 均抛 RuntimeError | 已覆盖（write_after_close_raises、close_twice_raises） |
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
class TestExportPt2ArchiveWriterClose(TestCase):
    """Test cases for torch.export.pt2_archive.PT2ArchiveWriter.close."""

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
    def test_close_persists_archive(self):
        """The context-manager exit persists a readable archive."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("a.txt", "hello")
        self.assertTrue(os.path.exists(self.archive_path))
        reader = PT2.PT2ArchiveReader(self.archive_path)
        self.assertEqual(reader.read_string("a.txt"), "hello")

    def test_close_returns_none_and_keeps_records(self):
        """close() returns None and every record written before it stays readable."""
        PT2 = torch.export.pt2_archive
        writer = PT2.PT2ArchiveWriter(self.archive_path)
        # close() only finalizes the file; the archive_format record is written by
        # the context-manager exit, so write it explicitly before a bare close().
        writer.write_string("archive_format", "pt2")
        writer.write_string("a.txt", "hello")
        writer.write_bytes("b.bin", b"\x00\x01\x02")
        self.assertIsNone(writer.close())
        with self._reader() as reader:
            self.assertEqual(reader.read_string("a.txt"), "hello")
            self.assertEqual(reader.read_bytes("b.bin"), b"\x00\x01\x02")

    def test_archive_unreadable_until_close(self):
        """The archive on disk is incomplete until close() finalizes it."""
        PT2 = torch.export.pt2_archive
        writer = PT2.PT2ArchiveWriter(self.archive_path)
        writer.write_string("archive_format", "pt2")
        with self.assertRaises(RuntimeError):
            PT2.PT2ArchiveReader(self.archive_path)
        writer.close()
        self.assertEqual(self._reader().read_string("archive_format"), "pt2")

    def test_close_persists_all_byte_values(self):
        """close() flushes binary records containing every byte value unchanged."""
        payload = bytes(range(256))
        PT2 = torch.export.pt2_archive
        writer = PT2.PT2ArchiveWriter(self.archive_path)
        writer.write_bytes("all.bin", payload)
        writer.write_string("archive_format", "pt2")
        writer.close()
        self.assertEqual(self._reader().read_bytes("all.bin"), payload)

    def test_write_after_close_raises(self):
        """Writing into a closed archive raises RuntimeError instead of being dropped."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            pass
        with self.assertRaises(RuntimeError):
            writer.write_string("late.txt", "too late")
        self.assertNotIn("late.txt", list(self._reader().get_file_names()))

    def test_close_twice_raises(self):
        """Closing an already closed archive raises RuntimeError."""
        PT2 = torch.export.pt2_archive
        writer = PT2.PT2ArchiveWriter(self.archive_path)
        writer.write_string("archive_format", "pt2")
        writer.close()
        with self.assertRaises(RuntimeError):
            writer.close()
        self.assertEqual(self._reader().read_string("archive_format"), "pt2")


if __name__ == "__main__":
    run_tests()
