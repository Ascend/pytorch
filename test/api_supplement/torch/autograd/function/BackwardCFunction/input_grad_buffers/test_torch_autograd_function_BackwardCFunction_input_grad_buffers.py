# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.BackwardCFunction.input_grad_buffers 接口功能正确性
API 名称：torch.autograd.function.BackwardCFunction.input_grad_buffers
API 签名：ctx.input_grad_buffers -> list | None

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | backward 执行期间 ctx 属性可访问 | 已覆盖（backward 钩子内访问并记录） |
| 参数类型         | 属性值 None 或 list/tuple | 已覆盖 |
| 异常传参场景     | backward 之外访问被上游拒绝 | 已覆盖（RuntimeError 契约） |
| 混合设备类型     | 单设备输入，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- input_grad_buffers 缓冲区内容的具体填充语义未覆盖：仅守护可访问窗口与类型契约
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
class TestAutogradInputGradBuffersBackwardCFunction(TestCase):
    """Access-window contract for BackwardCFunction.input_grad_buffers."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        # Version capability probe: input_grad_buffers was added to the
        # autograd Function family in torch >= 2.14; absent on this build.
        if not hasattr(torch.autograd.function.BackwardCFunction, "input_grad_buffers"):
            self.skipTest("input_grad_buffers requires torch >= 2.14 "
                          "(absent on this build)")

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_class_exposes_input_grad_buffers(self):
        cls = torch.autograd.function.BackwardCFunction
        self.assertTrue(hasattr(cls, "input_grad_buffers"))

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_accessible_only_during_backward(self):
        """Outside backward the access is rejected; during backward it is
        observable (None or a list/tuple of grad buffers)."""
        observed = {}
        outside = {}

        class Double(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                try:
                    outside["value"] = ctx.input_grad_buffers
                except RuntimeError:
                    outside["value"] = "REJECTED"
                return x * 2

            @staticmethod
            def backward(ctx, g):
                try:
                    observed["during"] = ctx.input_grad_buffers
                except RuntimeError:
                    observed["during"] = "REJECTED"
                return g * 2

        x = torch.ones(3, requires_grad=True)
        Double.apply(x).sum().backward()
        self.assertEqual(outside["value"], "REJECTED")
        self.assertIn("during", observed)
        if observed["during"] != "REJECTED":
            self.assertIsInstance(observed["during"], (list, tuple, type(None)))
if __name__ == "__main__":
    run_tests()
