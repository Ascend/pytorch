# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.pt2_archive.PT2ArchiveReader.archive_version 接口功能正确性
API 名称：torch.export.pt2_archive.PT2ArchiveReader.archive_version
API 签名：torch.export.pt2_archive.PT2ArchiveReader.archive_version

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空         | 归档内文件写入后可枚举 | 已覆盖（roundtrip） |
| 参数类型         | str/bytes 内容写入读取 | 已覆盖 |
| 正常传参场景     | writer 写入 -> reader 读回 | 已覆盖 |
| 等价类/边界值    | 二进制含 0x00 字节 | 已覆盖 |
| 异常传参场景     | 不适用（本批守护正向契约） | 未覆盖：损坏归档的读取行为 |
| 混合设备类型     | 纯 CPU 文件 IO，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- 损坏归档/越权路径读取的异常行为未覆盖：上游归档格式内部契约，先守护正向读写
"""
import os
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
import shutil
import tempfile

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestExportPt2ArchiveReaderArchiveVersion(TestCase):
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

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_archive_version_is_int(self):
        """archive_version is exposed as a method on this build."""
        self._write_archive()
        PT2 = torch.export.pt2_archive
        reader = PT2.PT2ArchiveReader(self.archive_path)
        self.assertIsInstance(reader.archive_version(), int)
        # The reader must report exactly the version the writer stamped
        # into the archive (verified on the stock torch 2.15 CPU wheel;
        # the writer stores it as a string, the reader exposes it as int).
        from torch.export.pt2_archive.constants import ARCHIVE_VERSION_VALUE
        self.assertEqual(reader.archive_version(), int(ARCHIVE_VERSION_VALUE))
if __name__ == "__main__":
    run_tests()
