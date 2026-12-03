# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.ExportedProgram.graph_module 接口功能正确性
API 名称：torch.export.ExportedProgram.graph_module
API 签名：torch.export.ExportedProgram.graph_module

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

class TestExportedProgramgraph_module(TestCase):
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
    def test_graph_module_contract(self):
        """graph_module observable on the exported program."""
        ep = self._export_linear()
        sig = ep.graph_signature
        self.assertIsInstance(ep.graph_module, torch.nn.Module)
        self.assertTrue(callable(ep.graph_module))
        # The lifted module keeps the aten placeholders and node count of the
        # Linear (verified on the stock torch 2.15 CPU wheel).
        gm = ep.graph_module
        placeholders = [n.target for n in gm.graph.nodes if n.op == "placeholder"]
        self.assertEqual(placeholders, ["p_weight", "b_buf", "x"])
        self.assertEqual(len(list(gm.graph.nodes)), 7)
        # Executing the lifted graph module must reproduce the eager result
        # x @ W^T + buf with the known initial weights.
        out = gm(torch.ones(3, 3, device=self.device_name),
                 torch.zeros(3, device=self.device_name),
                 torch.ones(3, 3, device=self.device_name))
        # x @ W^T + buf with all-ones W and x is the all-3s matrix.
        torch.testing.assert_close(out[0].cpu(), torch.full((3, 3), 3.0))
if __name__ == "__main__":
    run_tests()
