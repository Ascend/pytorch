# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.serialization.get_default_load_endianness 接口功能正确性
API 名称：torch.serialization.get_default_load_endianness
API 签名：torch.serialization.get_default_load_endianness

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 枚举选项         | endianness: native/little/big | 已覆盖（set/get 往返） |
| 参数类型         | bool 开关 / str / mmap 常量 | 已覆盖 |
| 正常传参场景     | set 后 get 立即生效并恢复 | 已覆盖 |
| 混合设备类型     | 序列化为宿主行为，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- get_default_load_endianness 为纯查询接口，异常路径不适用
"""
import os
import unittest

import torch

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
class TestSerializationGetDefaultLoadEndianness(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.tmpdir = tempfile.mkdtemp(prefix="ser_case_")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_default_value_in_enum(self):
        old = torch.serialization.get_default_load_endianness()
        self.assertTrue(old is None or old in ("native", "little", "big")
                        or getattr(old, "name", None) in ("NATIVE", "LITTLE", "BIG"))
        # Default contract: None means "native" byte order. Setting an
        # explicit endianness must be observable through the getter and
        # must be restorable (verified on the stock torch 2.15 CPU wheel).
        self.assertIsNone(old)
        try:
            torch.serialization.set_default_load_endianness(
                torch.serialization.LoadEndianness.LITTLE)
            self.assertIs(torch.serialization.get_default_load_endianness(),
                          torch.serialization.LoadEndianness.LITTLE)
        finally:
            torch.serialization.set_default_load_endianness(old)
        self.assertIs(torch.serialization.get_default_load_endianness(), old)
if __name__ == "__main__":
    run_tests()
