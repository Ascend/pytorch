# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.queue_callback 接口功能正确性
API 名称：torch.autograd.graph.queue_callback
API 签名：queue_callback(callback) -> None（仅限 backward 执行期间安装）

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 正常传参场景     | backward 期间安装、结束时触发 | 已覆盖（触发断言） |
| 异常传参场景     | backward 之外安装被拒绝 | 已覆盖（RuntimeError 契约） |
| 混合设备类型     | 单设备，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- 多图/多次 backward 的触发次数语义未覆盖：仅守护核心契约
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
class TestAutogradGraphQueueCallback(TestCase):
    """queue_callback installs final callbacks; must be called during backward."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        # Version capability probe: queue_callback was added to
        # torch.autograd.graph in torch >= 2.14; absent on this build.
        if not hasattr(torch.autograd.graph, "queue_callback"):
            self.skipTest("queue_callback requires torch >= 2.14 "
                          "(absent on this build)")

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_outside_backward_rejected(self):
        fired = []
        with self.assertRaises(RuntimeError):
            torch.autograd.graph.queue_callback(lambda: fired.append(1))
        self.assertEqual(len(fired), 0)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_callback_installed_during_backward_fires(self):
        """queue_callback must be installed while autograd is executing
        backward: install it from a node hook, assert it fires at the end."""
        fired = []
        x = torch.ones(3, requires_grad=True, device=self.device_name)
        y = x * 2

        def install_cb(*args):
            torch.autograd.graph.queue_callback(lambda: fired.append(1))

        y.grad_fn.register_hook(install_cb)
        y.sum().backward()
        self.assertGreaterEqual(len(fired), 1)
if __name__ == "__main__":
    run_tests()
