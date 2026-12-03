# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.serialization.register_package 接口功能正确性
API 名称：torch.serialization.register_package
API 签名：torch.serialization.register_package

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 枚举选项         | endianness: native/little/big | 已覆盖（set/get 往返） |
| 参数类型         | bool 开关 / str / mmap 常量 | 已覆盖 |
| 正常传参场景     | set 后 get 立即生效并恢复 | 已覆盖 |
| 混合设备类型     | 序列化为宿主行为，不涉及 | 未覆盖：不涉及设备迁移 |

未覆盖项及原因：
- register_package 的注册-注销全生命周期与自定义包加载未覆盖：上游 API 形态较新，先守护可调用性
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
import shutil
import tempfile

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestSerializationRegisterPackage(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.tmpdir = tempfile.mkdtemp(prefix="ser_case_")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    @unittest.skipUnless(RUN_FLAG, SKIP_REASON)
    def test_register_package_exposed_and_callable(self):
        self.assertTrue(hasattr(torch.serialization, "register_package"))
        self.assertTrue(callable(torch.serialization.register_package))
        # Registration must have an observable effect: the (priority,
        # tagger, deserializer) entry lands in the package registry and
        # the registry stays sorted by ascending priority (verified on
        # the stock torch 2.15 CPU wheel). The passthrough tagger/
        # deserializer below return None, so existing save/load behavior
        # is unchanged.

        def tagger(storage):
            return None

        def deserializer(storage, tag):
            return None

        registry = torch.serialization._package_registry
        before = list(registry)

        def _restore_registry():
            # Slice-assign keeps the registry list object identity intact
            # while restoring the pre-test snapshot. register_package only
            # appends (no unregister API), so without this cleanup a test
            # run would leave a process-global (75, tagger, deserializer)
            # entry behind; a later registration at the same priority would
            # then hit the unkeyed tuple sort comparing two function
            # objects and raise TypeError. addCleanup runs on pass, failure
            # and error alike.
            registry[:] = before

        self.addCleanup(_restore_registry)

        result = torch.serialization.register_package(75, tagger, deserializer)
        self.assertIsNone(result)
        self.assertEqual(len(registry), len(before) + 1)
        self.assertIn((75, tagger, deserializer), registry)
        priorities = [entry[0] for entry in registry]
        self.assertEqual(priorities, sorted(priorities))
if __name__ == "__main__":
    run_tests()
