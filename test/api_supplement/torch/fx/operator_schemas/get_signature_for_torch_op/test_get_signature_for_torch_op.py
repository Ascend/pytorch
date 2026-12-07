# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.operator_schemas.get_signature_for_torch_op 接口功能正确性
API 名称：torch.fx.operator_schemas.get_signature_for_torch_op
API 签名：get_signature_for_torch_op(op, return_schemas=False) -> list[inspect.Signature] | tuple[list[inspect.Signature]
    | None, list[torch.FunctionSchema] | None] | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | return_schemas 缺省、显式 False 以及请求返回 schema |
| 等价类/边界值 | 已覆盖：普通 Python 函数无 schema；算子包所有重载；可变 schema；显式 False 选项 |
| 正常传参场景 | 已覆盖：显式 OpOverload 的默认值、参数种类与 schema |
| 异常传参场景 | 未覆盖：没有稳定的异常契约 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

import inspect
from torch.fx.operator_schemas import get_signature_for_torch_op


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_overload_signature_retains_keyword_defaults(self):
        signatures = get_signature_for_torch_op(torch.ops.aten.add.Tensor)
        self.assertEqual(len(signatures), 1)
        alpha = signatures[0].parameters["alpha"]
        self.assertEqual(alpha.default, 1)
        self.assertEqual(alpha.kind, inspect.Parameter.KEYWORD_ONLY)

    def test_schema_matches_explicit_overload(self):
        _, schemas = get_signature_for_torch_op(torch.ops.aten.add.Tensor, return_schemas=True)
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0].name, "aten::add")
        self.assertFalse(schemas[0].is_mutable)

    def test_unknown_python_callable_has_no_torch_schema(self):
        def local_function(value):
            return value + 1

        self.assertIsNone(get_signature_for_torch_op(local_function))
        self.assertEqual(get_signature_for_torch_op(local_function, return_schemas=True), (None, None))

    def test_overload_packet_returns_corresponding_signatures_and_schemas(self):
        signatures, schemas = get_signature_for_torch_op(torch.ops.aten.add, return_schemas=True)
        self.assertEqual(len(signatures), len(schemas))
        self.assertGreater(len(signatures), 1)
        self.assertTrue(all(schema.name == "aten::add" for schema in schemas))

    def test_inplace_overload_schema_is_marked_mutable(self):
        signatures, schemas = get_signature_for_torch_op(torch.ops.aten.add_.Tensor, return_schemas=True)
        self.assertEqual(len(signatures), 1)
        self.assertTrue(schemas[0].is_mutable)

    def test_explicit_false_schema_option_returns_signatures_only(self):
        plain = get_signature_for_torch_op(torch.ops.aten.neg.default, return_schemas=False)
        with_schemas, _ = get_signature_for_torch_op(torch.ops.aten.neg.default, return_schemas=True)
        self.assertEqual(plain, with_schemas)


if __name__ == "__main__":
    run_tests()
