# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.get_parameter 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.get_parameter
API 签名：get_parameter(traced, target) -> torch.nn.parameter.Parameter

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空字符串和非空参数路径 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：Module、GraphModule 和字符串属性路径 |
| 传参与不传参 | traced 和 target 都是必需参数 |
| 等价类/边界值 | 已覆盖：缺失子模块与参数；根参数；运行时替换；多层模块路径 |
| 正常传参场景 | 已覆盖：嵌套参数解析和精确返回引用 |
| 异常传参场景 | 已覆盖：AttributeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import get_parameter


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_parameter_in_traced_module_is_returned_by_identity(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 2, device="meta"))
        traced = torch.fx.symbolic_trace(model)
        self.assertIs(get_parameter(traced, "0.weight"), model[0].weight)

    def test_missing_parent_module(self):
        root = torch.nn.Module()
        with self.assertRaises(AttributeError):
            get_parameter(root, "missing.weight")

    def test_missing_parameter(self):
        root = torch.nn.Module()
        with self.assertRaises(AttributeError):
            get_parameter(root, "weight")

    def test_root_parameter_is_returned_without_copying(self):
        root = torch.nn.Module()
        root.weight = torch.nn.Parameter(torch.empty((2, 3), device="meta"))
        self.assertIs(get_parameter(root, "weight"), root.weight)

    def test_parameter_replacement_is_visible_to_the_next_lookup(self):
        root = torch.nn.Module()
        root.child = torch.nn.Module()
        root.child.weight = torch.nn.Parameter(torch.empty((2, 3), device="meta"))
        first = get_parameter(root, "child.weight")
        root.child.weight = torch.nn.Parameter(torch.empty((3, 4), device="meta"))
        self.assertIs(get_parameter(root, "child.weight"), root.child.weight)
        self.assertIsNot(first, root.child.weight)

    def test_deep_module_path_resolves_the_final_parameter(self):
        root = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(3, 4, device="meta")))
        self.assertIs(get_parameter(root, "0.0.bias"), root[0][0].bias)

    def test_empty_path_reports_missing_parameter(self):
        root = torch.nn.Module()
        with self.assertRaises(AttributeError):
            get_parameter(root, "")


if __name__ == "__main__":
    run_tests()
