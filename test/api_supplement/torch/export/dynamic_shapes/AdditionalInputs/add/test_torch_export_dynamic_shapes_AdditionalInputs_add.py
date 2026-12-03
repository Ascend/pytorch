# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.dynamic_shapes.AdditionalInputs.add 接口功能正确性
API 名称：torch.export.dynamic_shapes.AdditionalInputs.add
API 签名：torch.export.dynamic_shapes.AdditionalInputs.add

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | 构造/查询契约 | 已覆盖（构造+属性+可调用） |
| 混合设备类型     | 设备张量作为示例输入 | 已覆盖 |

未覆盖项及原因：
- verify/add 与 draft_export 联动的完整动态 shape 校验流程未覆盖：契约形态以上游实现为准，先守护接口存在性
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

class TestExportDynamicShapesAdditionalInputsAdd(TestCase):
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
    def test_add_accepts_tuple_example(self):
        example = torch.ones(3, device=self.device_name)
        ai = torch.export.dynamic_shapes.AdditionalInputs()
        # add() records the representative (args, kwargs) for the later
        # torch.export(..., dynamic_shapes=ai) call and returns None; the
        # record is verifiable via the internal examples store.
        self.assertIsNone(ai.add((example,)))
        self.assertEqual(len(ai._examples), 1)
        stored_args, stored_kwargs = ai._examples[0]
        self.assertEqual(stored_args, (example,))
        self.assertIsNone(stored_kwargs)
        # Documented negative contract: non-tuple args raise AssertionError.
        with self.assertRaises(AssertionError):
            ai.add([example])


if __name__ == "__main__":
    run_tests()
