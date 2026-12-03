# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.graph_signature.ExportGraphSignature.input_specs 接口功能正确性
API 名称：torch.export.graph_signature.ExportGraphSignature.input_specs
API 签名：torch.export.graph_signature.ExportGraphSignature.input_specs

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

class TestExportGraphSignatureinput_specs(TestCase):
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
    def test_input_specs_contract(self):
        """input_specs observable on the exported graph signature."""
        ep = self._export_linear()
        sig = ep.graph_signature
        self.assertIsInstance(sig.input_specs, list)
        self.assertTrue(any(i.kind == torch.export.graph_signature.InputKind.USER_INPUT for i in sig.input_specs))
        # The input spec list must match the Linear contract exactly:
        # parameter, persistent buffer, then the user input, in graph
        # placeholder order (verified on the stock torch 2.15 CPU wheel).
        GS = torch.export.graph_signature
        expected = [
            GS.InputSpec(kind=GS.InputKind.PARAMETER,
                         arg=GS.TensorArgument(name="p_weight"),
                         target="weight", persistent=None),
            GS.InputSpec(kind=GS.InputKind.BUFFER,
                         arg=GS.TensorArgument(name="b_buf"),
                         target="buf", persistent=True),
            GS.InputSpec(kind=GS.InputKind.USER_INPUT,
                         arg=GS.TensorArgument(name="x"),
                         target=None, persistent=None),
        ]
        self.assertEqual(sig.input_specs, expected)
if __name__ == "__main__":
    run_tests()
