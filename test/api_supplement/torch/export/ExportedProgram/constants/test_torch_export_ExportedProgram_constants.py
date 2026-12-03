# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.ExportedProgram.constants 接口功能正确性
API 名称：torch.export.ExportedProgram.constants
API 签名：torch.export.ExportedProgram.constants

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | 导出线性模块后属性可观测 | 已覆盖（结构/内容断言） |
| 空/非空          | 属性容器非空或按契约为空 | 已覆盖 |
| 异常传参场景     | 不适用（只读属性/查询） | 未覆盖：无稳定异常路径 |
| 混合设备类型     | 模型与示例输入位于当前设备 | 已覆盖（设备张量导出） |

未覆盖项及原因：
- 动态 shape 导出（range_constraints 具体取值）未覆盖：本文件用静态 shape 模块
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

class TestExportedProgramconstants(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _export_linear(self):
        class Linear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(3, 3))
                self.register_buffer("buf", torch.zeros(3))

            def forward(self, x):
                return torch.mm(x, self.weight.t()) + self.buf

        model = Linear().to(device=self.device_name)
        x = torch.ones(3, 3, device=self.device_name)
        return torch.export.export(model, (x,))

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_constants_contract(self):
        """constants observable on the exported program."""
        ep = self._export_linear()
        self.assertIsInstance(ep.constants, dict)
        # Parameters and buffers are lifted as graph inputs, so a model with
        # only parameter/buffer state must export an empty constants table
        # (verified on the stock torch 2.15 CPU wheel). If the exporter
        # wrongly lifts state into constants this goes red.
        self.assertEqual(ep.constants, {})

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_constants_hold_plain_tensor_attribute(self):
        """a plain tensor attribute is captured in constants with its value."""
        class WithConst(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c = torch.full((2, 2), 5.0)

            def forward(self, x):
                return x + self.c

        model = WithConst().to(device=self.device_name)
        # A plain tensor attribute does NOT move with .to(); re-place it
        # on the device, otherwise export raises a fake-tensor device
        # mismatch on accelerator backends.
        model.c = model.c.to(device=self.device_name)
        x = torch.ones(2, 2, device=self.device_name)
        ep = torch.export.export(model, (x,))
        self.assertIn("c", ep.constants)
        # Wrong constant content (stale, renamed or dropped constant) fails.
        torch.testing.assert_close(
            ep.constants["c"].cpu(), torch.full((2, 2), 5.0))
if __name__ == "__main__":
    run_tests()
