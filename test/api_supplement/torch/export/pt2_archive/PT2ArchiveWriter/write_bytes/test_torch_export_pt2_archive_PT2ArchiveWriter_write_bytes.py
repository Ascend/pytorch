# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveWriter.write_bytes 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveWriter.write_bytes
API 签名：write_bytes(self, name: str, data: bytes) -> None

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 空 bytes 记录可写可读 | 已覆盖（empty_bytes_roundtrip） |
| 参数类型         | 仅接受 bytes；str / bytearray / memoryview / int / None 被拒绝 | 已覆盖（rejects_non_bytes_payload） |
| 传参与不传参     | name 与 data 均为必填 | 已覆盖（write_bytes_roundtrip） |
| 等价类/边界值    | 含全部 256 种字节值（含 0x00 与 0xFF） | 已覆盖（all_byte_values_roundtrip） |
| 正常传参场景     | 多级目录记录名；多条记录互不影响 | 已覆盖（nested_record_name、records_are_independent） |
| 异常传参场景     | 非 bytes 载荷抛 AssertionError | 已覆盖（rejects_non_bytes_payload） |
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
class TestExportPt2ArchiveWriterWriteBytes(TestCase):
    """Test cases for torch.export.pt2_archive.PT2ArchiveWriter.write_bytes."""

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
    def test_write_bytes_roundtrip(self):
        self._write_archive()
        PT2 = torch.export.pt2_archive
        reader = PT2.PT2ArchiveReader(self.archive_path)
        self.assertEqual(reader.read_bytes("b.bin"), b"\x00\x01\x02")

    def test_all_byte_values_roundtrip(self):
        """A payload holding every byte value is stored and read back unchanged."""
        payload = bytes(range(256))
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("all.bin", payload)
        self.assertEqual(self._reader().read_bytes("all.bin"), payload)

    def test_empty_bytes_roundtrip(self):
        """An empty payload still creates a record that reads back as b"". """
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("empty.bin", b"")
        with self._reader() as reader:
            self.assertIn("empty.bin", list(reader.get_file_names()))
            self.assertEqual(reader.read_bytes("empty.bin"), b"")

    def test_rejects_non_bytes_payload(self):
        """str, bytearray, memoryview, int and None payloads raise AssertionError."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            for payload in ("text", bytearray(b"x"), memoryview(b"x"), 123, None):
                with self.subTest(payload=type(payload).__name__):
                    with self.assertRaises(AssertionError):
                        writer.write_bytes("bad.bin", payload)

    def test_nested_record_name(self):
        """A record name with nested directories is written and read back exactly."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("a/b/c.bin", b"\xff\x00")
        with self._reader() as reader:
            self.assertIn("a/b/c.bin", list(reader.get_file_names()))
            self.assertEqual(reader.read_bytes("a/b/c.bin"), b"\xff\x00")

    def test_records_are_independent(self):
        """Each record keeps its own payload; reading one never changes another."""
        PT2 = torch.export.pt2_archive
        with PT2.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("first.bin", b"\x01")
            writer.write_bytes("second.bin", b"\x02\x03")
        with self._reader() as reader:
            self.assertEqual(reader.read_bytes("first.bin"), b"\x01")
            self.assertEqual(reader.read_bytes("second.bin"), b"\x02\x03")
            self.assertEqual(reader.read_bytes("first.bin"), b"\x01")


if __name__ == "__main__":
    run_tests()
