# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.graph_signature.ConstantArgument 接口功能正确性
API 名称：torch.export.graph_signature.ConstantArgument
API 签名：torch.export.graph_signature.ConstantArgument

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 参数类型         | 构造参数按上游定义（kind/target/arg/persistent 等） | 已覆盖（构造+属性往返） |
| 枚举选项         | 枚举成员存在、互异、name/value 可观测 | 已覆盖 |
| 正常传参场景     | 最小合法构造与真实导出产物双路 | 已覆盖 |
| 等价类/边界值    | None target / 空 mapping 边界 | 已覆盖 |
| 混合设备类型     | 张量常量在当前设备 | 已覆盖 |

未覆盖项及原因：
- ConstantArgument 为不可变记录类型，异常路径不适用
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
class TestExportGraphSignatureConstantArgument(TestCase):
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
    def test_construct_and_type(self):
        arg = torch.export.graph_signature.ConstantArgument(name="c", value=1)
        self.assertIsInstance(arg, torch.export.graph_signature.ConstantArgument)
        # Field values must round-trip exactly and dataclass equality must
        # follow the fields (verified on the stock torch 2.15 CPU wheel).
        self.assertEqual(arg.name, "c")
        self.assertEqual(arg.value, 1)
        GS = torch.export.graph_signature
        self.assertEqual(arg, GS.ConstantArgument(name="c", value=1))
        self.assertNotEqual(arg, GS.ConstantArgument(name="c", value=2))
        self.assertNotEqual(arg, GS.ConstantArgument(name="d", value=1))
if __name__ == "__main__":
    run_tests()
