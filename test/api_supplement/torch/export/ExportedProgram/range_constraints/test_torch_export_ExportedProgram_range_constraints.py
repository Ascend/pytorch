# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.ExportedProgram.range_constraints 接口功能正确性
API 名称：torch.export.ExportedProgram.range_constraints
API 签名：torch.export.ExportedProgram.range_constraints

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

class TestExportedProgramrange_constraints(TestCase):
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
    def test_range_constraints_contract(self):
        """range_constraints observable on the exported program."""
        ep = self._export_linear()
        self.assertIsInstance(ep.range_constraints, dict)
        # Static-shape export must not record any range constraint
        # (verified on the stock torch 2.15 CPU wheel).
        self.assertEqual(ep.range_constraints, {})
        # A dynamic dimension is recorded as exactly one symbol range whose
        # lower bound is 0. A lost or mis-valued constraint goes red.

        class Scale(torch.nn.Module):
            def forward(self, x):
                return x * 2

        d = torch.export.dynamic_shapes.Dim("d0")
        model = Scale().to(device=self.device_name)
        x = torch.ones(4, device=self.device_name)
        dep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: d}})
        self.assertEqual(len(dep.range_constraints), 1)
        vr = next(iter(dep.range_constraints.values()))
        self.assertEqual(vr.lower, 0)
if __name__ == "__main__":
    run_tests()
