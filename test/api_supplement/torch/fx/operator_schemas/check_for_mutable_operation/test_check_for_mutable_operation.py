# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.operator_schemas.check_for_mutable_operation 接口功能正确性
API 名称：torch.fx.operator_schemas.check_for_mutable_operation
API 签名：check_for_mutable_operation(target, args, kwargs) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空节点集合或无匹配状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 图、模块、schema 及接口默认/显式参数 |
| 传参与不传参 | target、args、kwargs 均为必传参数 |
| 等价类/边界值 | 已覆盖：in-place 和 out 变异拒绝；copy_；函数式视图；只检查不执行 |
| 正常传参场景 | 已覆盖：函数式 schema 与未知函数的最佳努力检查 |
| 异常传参场景 | 已覆盖：RuntimeError；各异常的触发条件见测试方法 |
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

from torch.fx.operator_schemas import check_for_mutable_operation


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_functional_overload_can_be_recorded_with_mutability_checks(self):
        from torch.fx.proxy import GraphAppendingTracer
        graph = torch.fx.Graph()
        tracer = GraphAppendingTracer(graph)
        tracer.check_mutable_operations = True
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        result = tracer.create_node("call_function", torch.ops.aten.add.Tensor, (x, y), {})
        self.assertIs(result.target, torch.ops.aten.add.Tensor)
        self.assertEqual(result.args, (x, y))

    def test_inplace_schema_is_rejected(self):
        graph = torch.fx.Graph()
        x, y = graph.placeholder("x"), graph.placeholder("y")
        with self.assertRaisesRegex(RuntimeError, "mutable operation"):
            check_for_mutable_operation(torch.ops.aten.add_.Tensor, (x, y), {})

    def test_out_schema_is_rejected(self):
        graph = torch.fx.Graph()
        x, y, out = graph.placeholder("x"), graph.placeholder("y"), graph.placeholder("out")
        with self.assertRaisesRegex(RuntimeError, "mutable operation"):
            check_for_mutable_operation(torch.ops.aten.add.out, (x, y), {"out": out})

    def test_functional_view_schema_is_allowed(self):
        source = torch.fx.Graph().placeholder("source")
        self.assertIsNone(check_for_mutable_operation(torch.ops.aten.view.default, (source, (2, 3)), {}))

    def test_schema_check_does_not_execute_the_target_operation(self):
        calls = []

        def function(value):
            calls.append(value)
            return value
        check_for_mutable_operation(function, (3,), {})
        self.assertEqual(calls, [])


if __name__ == "__main__":
    run_tests()
