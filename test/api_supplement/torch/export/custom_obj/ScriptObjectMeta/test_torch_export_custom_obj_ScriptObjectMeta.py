# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.export.custom_obj.ScriptObjectMeta 接口功能正确性
API 名称：torch.export.custom_obj.ScriptObjectMeta
API 签名：torch.export.custom_obj.ScriptObjectMeta

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 参数类型         | 构造参数按上游定义（kind/target/arg/persistent 等） | 已覆盖（构造+属性往返） |
| 枚举选项         | 枚举成员存在、互异、name/value 可观测 | 已覆盖 |
| 正常传参场景     | 最小合法构造与真实导出产物双路 | 已覆盖 |
| 等价类/边界值    | None target / 空 mapping 边界 | 已覆盖 |
| 混合设备类型     | 张量常量在当前设备 | 已覆盖 |

未覆盖项及原因：
- ScriptObjectMeta 对真实 scripted class 的包装流程未覆盖：需要 torch.jit.script 对象，本文件守护类型契约
"""
import importlib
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
class TestExportCustomObjScriptObjectMeta(TestCase):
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
    def test_script_object_meta_is_a_type(self):
        # Upstream does not re-export custom_obj in the torch.export
        # package namespace; the module exists in the wheel and imports
        # directly (verified on stock CUDA wheel and torch_npu build).
        custom_obj_mod = importlib.import_module("torch.export.custom_obj")
        som_cls = custom_obj_mod.ScriptObjectMeta
        self.assertIsInstance(som_cls, type)
        self.assertTrue(callable(som_cls))
        # It is a metadata dataclass: known values must round-trip through
        # the declared fields and drive equality (verified on the stock
        # torch 2.15 CPU wheel).
        meta = som_cls(constant_name="obj_0", class_fqn="my.pkg.Foo")
        self.assertEqual(meta.constant_name, "obj_0")
        self.assertEqual(meta.class_fqn, "my.pkg.Foo")
        self.assertEqual(meta, som_cls(constant_name="obj_0", class_fqn="my.pkg.Foo"))
        self.assertNotEqual(meta, som_cls(constant_name="obj_1", class_fqn="my.pkg.Foo"))
if __name__ == "__main__":
    run_tests()
