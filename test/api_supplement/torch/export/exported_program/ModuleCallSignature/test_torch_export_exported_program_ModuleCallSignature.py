# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.exported_program.ModuleCallSignature 接口功能正确性
API 名称：torch.export.exported_program.ModuleCallSignature
API 签名：torch.export.exported_program.ModuleCallSignature

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 参数类型         | 构造参数按上游 dataclass/NamedTuple 定义 | 已覆盖（构造+属性往返） |
| 正常传参场景     | 最小合法构造 | 已覆盖 |

未覆盖项及原因：
- 与 export 产物 module_call_graph 的联动未覆盖：本文件守护构造契约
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
class TestExportModuleCallSignature(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _export_linear(self):
        class Linear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(3, 3))

            def forward(self, x):
                return torch.mm(x, self.weight.t())

        model = Linear().to(device=self.device_name)
        x = torch.ones(3, 3, device=self.device_name)
        return torch.export.export(model, (x,))

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_construct_with_real_specs(self):
        cs = self._export_linear().call_spec
        sig = torch.export.exported_program.ModuleCallSignature(
            inputs=[], outputs=[], in_spec=cs.in_spec, out_spec=cs.out_spec
        )
        self.assertIsInstance(sig.inputs, list)
        self.assertIs(sig.in_spec, cs.in_spec)
        self.assertIs(sig.out_spec, cs.out_spec)
if __name__ == "__main__":
    run_tests()
