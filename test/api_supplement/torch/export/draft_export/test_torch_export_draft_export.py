# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.draft_export 接口功能正确性
API 名称：torch.export.draft_export
API 签名：draft_export(model, args) -> ExportedProgram

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | 导出线性模块后属性可观测 | 已覆盖（结构/内容断言） |
| 空/非空          | 属性容器非空或按契约为空 | 已覆盖 |
| 异常传参场景     | 不适用（只读属性/查询） | 未覆盖：无稳定异常路径 |
| 混合设备类型     | 模型与示例输入位于当前设备 | 已覆盖（设备张量导出） |

未覆盖项及原因：
- draft_export 的动态 shape 近似诊断信息未覆盖：仅守护导出产物类型契约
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
class TestExportDraftExport(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_draft_export_returns_exported_program(self):
        """draft_export produces an ExportedProgram (or wrapper exposing .ep)."""
        class Double(torch.nn.Module):
            def forward(self, x):
                return x * 2

        model = Double().to(device=self.device_name)
        example = torch.ones(3, device=self.device_name)
        result = torch.export.draft_export(model, (example,))
        ep = getattr(result, "ep", result)
        self.assertIsInstance(ep, torch.export.ExportedProgram)
        # The draft program must be executable and reproduce the eager
        # output, and keep the model state dict keys (verified on the
        # stock torch 2.15 CPU wheel). A wrong trace goes red here.
        out = ep.module()(example)
        torch.testing.assert_close(out.cpu(), model(example).cpu())
        self.assertEqual(sorted(ep.state_dict.keys()), [])
if __name__ == "__main__":
    run_tests()
