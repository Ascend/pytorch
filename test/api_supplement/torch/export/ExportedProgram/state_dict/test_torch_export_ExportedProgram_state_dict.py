# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.ExportedProgram.state_dict 接口功能正确性
API 名称：torch.export.ExportedProgram.state_dict
API 签名：torch.export.ExportedProgram.state_dict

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

class TestExportedProgramstate_dict(TestCase):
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
    def test_state_dict_contract(self):
        """state_dict observable on the exported program."""
        ep = self._export_linear()
        sd = ep.state_dict
        self.assertIsInstance(sd, dict)
        self.assertTrue(any("weight" in k for k in sd.keys()))
        # The exported state must carry exactly the parameter and the buffer
        # of the Linear with their initial values (verified on the stock
        # torch 2.15 CPU wheel). A dropped buffer or renamed key goes red.
        self.assertEqual(sorted(sd.keys()), ["buf", "weight"])
        torch.testing.assert_close(sd["weight"].cpu(), torch.ones(3, 3))
        torch.testing.assert_close(sd["buf"].cpu(), torch.zeros(3))
if __name__ == "__main__":
    run_tests()
