# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveReader.read_string 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveReader.read_string
API 签名：read_string(self, name: str) -> str

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 空记录读回 ""；不存在的记录抛 RuntimeError | 已覆盖（empty_record_reads_as_empty_string、missing_record_raises） |
| 参数类型         | 返回值是 str，等于 read_bytes 的 UTF-8 解码 | 已覆盖（equals_utf8_decode_of_read_bytes） |
| 传参与不传参     | name 为必填位置参数 | 已覆盖（read_string_roundtrip） |
| 等价类/边界值    | 非 ASCII 文本；非法 UTF-8 字节抛 UnicodeDecodeError | 已覆盖（non_ascii_roundtrip、invalid_utf8_raises） |
| 正常传参场景     | JSON 配置文本往返 | 已覆盖（json_payload_roundtrip） |
| 异常传参场景     | 缺失记录 RuntimeError；非 UTF-8 字节 UnicodeDecodeError | 已覆盖（missing_record_raises、invalid_utf8_raises） |
| 混合设备类型     | 纯 CPU 文件 IO，不涉及 | 未覆盖：不涉及设备迁移 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.export.pt2_archive 是纯 Python + zipfile 实现，公开成员为
  PT2ArchiveReader / PT2ArchiveWriter / is_pt2_package，与加速器后端无关，未换绑。
- 因此同一份代码在 NPU 与 CUDA 上执行路径完全一致。

每种错误实现的失效点见各用例 docstring；未列具体失效的断言不作为唯一断言。
未覆盖项及原因：
- 损坏归档/越权路径读取的异常行为未覆盖：上游归档格式内部契约，本文件守护读写契约。
"""
import json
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
class TestExportPt2ArchiveReaderReadString(TestCase):
    """Test cases for torch.export.pt2_archive.PT2ArchiveReader.read_string."""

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
    def test_read_string_roundtrip(self):
        self._write_archive()
        PT2 = torch.export.pt2_archive
        reader = PT2.PT2ArchiveReader(self.archive_path)
        self.assertEqual(reader.read_string("a.txt"), "hello")

    def test_non_ascii_roundtrip(self):
        """Multi-byte characters are decoded back to the original text."""
        text = "中文 é 🙂"
        with torch.export.pt2_archive.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("u.txt", text)
        self.assertEqual(self._reader().read_string("u.txt"), text)

    def test_missing_record_raises(self):
        """Reading a record that was never written raises RuntimeError."""
        self._write_archive()
        with self.assertRaises(RuntimeError):
            self._reader().read_string("missing.txt")

    def test_invalid_utf8_raises(self):
        """A record whose bytes are not valid UTF-8 raises UnicodeDecodeError."""
        with torch.export.pt2_archive.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("bin.dat", b"\xff\xfe\xfd")
        with self.assertRaises(UnicodeDecodeError):
            self._reader().read_string("bin.dat")

    def test_empty_record_reads_as_empty_string(self):
        """An empty record reads back as an empty string rather than raising."""
        with torch.export.pt2_archive.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_bytes("empty.txt", b"")
        with self._reader() as reader:
            self.assertEqual(reader.read_string("empty.txt"), "")

    def test_equals_utf8_decode_of_read_bytes(self):
        """read_string(name) is exactly read_bytes(name).decode("utf-8")."""
        text = "résumé ✓ 42"
        with torch.export.pt2_archive.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("s.txt", text)
        with self._reader() as reader:
            self.assertEqual(reader.read_string("s.txt"), text)
            self.assertEqual(reader.read_string("s.txt"), reader.read_bytes("s.txt").decode("utf-8"))

    def test_json_payload_roundtrip(self):
        """A JSON config written as a string parses back to the same object."""
        config = {"model": {"weight_0": [1, 2, 3]}, "flag": True}
        with torch.export.pt2_archive.PT2ArchiveWriter(self.archive_path) as writer:
            writer.write_string("config.json", json.dumps(config))
        self.assertEqual(json.loads(self._reader().read_string("config.json")), config)


if __name__ == "__main__":
    run_tests()
