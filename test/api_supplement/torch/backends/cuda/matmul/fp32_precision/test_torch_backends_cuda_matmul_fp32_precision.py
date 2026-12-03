# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.matmul.fp32_precision 接口功能正确性
API 名称：torch.backends.cuda.matmul.fp32_precision
API 签名：fp32_precision: "tf32" | "ieee"

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 枚举选项         | "tf32" / "ieee" | 已覆盖（set/get 往返） |
| 正常传参场景     | set 后 get 立即生效 | 已覆盖 |
| 异常传参场景     | 非法值被拒绝 | 已覆盖（RuntimeError） |
| 混合设备类型     | 全局后端开关，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- tf32 实际数值精度的数值级验证未覆盖：本开关属全局精度策略，数值对照由算子级用例承担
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
@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestBackendsCudaMatmulFp32Precision(TestCase):
    """fp32_precision flag: set/read roundtrip and invalid value rejection."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_set_and_restore(self):
        old = torch.backends.cuda.matmul.fp32_precision
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "tf32")
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
        finally:
            torch.backends.cuda.matmul.fp32_precision = old
        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, old)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_invalid_value_rejected(self):
        with self.assertRaises(RuntimeError):
            torch.backends.cuda.matmul.fp32_precision = "bogus"
if __name__ == "__main__":
    run_tests()
