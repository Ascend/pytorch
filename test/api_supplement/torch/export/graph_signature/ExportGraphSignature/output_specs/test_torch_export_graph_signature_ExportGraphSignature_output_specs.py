# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.graph_signature.ExportGraphSignature.output_specs 接口功能正确性
API 名称：torch.export.graph_signature.ExportGraphSignature.output_specs
API 签名：torch.export.graph_signature.ExportGraphSignature.output_specs

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | 导出线性模块后属性可观测 | 已覆盖（真实导出产物断言） |
| 空/非空          | mapping/list 按契约可空或非空 | 已覆盖 |
| 混合设备类型     | 模型与示例输入位于当前设备 | 已覆盖 |

未覆盖项及原因：
- token 类字段启用真实 token 输入的场景未覆盖：静态导出契约下容忍 None/空容器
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

class TestExportGraphSignatureoutput_specs(TestCase):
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
    def test_output_specs_contract(self):
        """output_specs observable on the exported graph signature."""
        ep = self._export_linear()
        sig = ep.graph_signature
        self.assertIsInstance(sig.output_specs, list)
        self.assertTrue(any(o.kind == torch.export.graph_signature.OutputKind.USER_OUTPUT for o in sig.output_specs))
        # The output spec list must match the Linear contract exactly: one
        # user output carrying the add result node (verified on the stock
        # torch 2.15 CPU wheel). A lost or renamed output goes red.
        GS = torch.export.graph_signature
        expected = [
            GS.OutputSpec(kind=GS.OutputKind.USER_OUTPUT,
                          arg=GS.TensorArgument(name="add"),
                          target=None),
        ]
        self.assertEqual(sig.output_specs, expected)
if __name__ == "__main__":
    run_tests()
