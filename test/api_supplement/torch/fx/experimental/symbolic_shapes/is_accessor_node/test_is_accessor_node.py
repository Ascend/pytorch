# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.is_accessor_node 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.is_accessor_node
API 签名：is_accessor_node(node) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | node 为必传参数 |
| 等价类/边界值 | 已覆盖：无 Tensor 元数据、普通算子和普通方法；所有 Aten 访问器选项；元数据种类；元数据变更 |
| 正常传参场景 | 已覆盖：size/stride/offset/item 方法和 aten 访问器 |
| 异常传参场景 | 不适用：有效符号输入的确定结果 |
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

from torch.fx.experimental.symbolic_shapes import is_accessor_node


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_tensor_accessor_methods_are_recognized(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.meta["example_value"] = torch.empty(2, 3, device="meta")
        for method in ("size", "stride", "storage_offset", "item"):
            with self.subTest(method=method):
                self.assertTrue(is_accessor_node(graph.call_method(method, (source,))))

    def test_ordinary_operator_is_not_an_accessor(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.meta["example_value"] = torch.empty(2, 3, device="meta")
        self.assertFalse(is_accessor_node(graph.call_function(torch.neg, (source,))))

    def test_placeholder_is_not_an_accessor(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        self.assertFalse(is_accessor_node(source))

    def test_unrelated_tensor_method_is_not_an_accessor(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        source.meta["example_value"] = torch.empty(0, device="meta")
        self.assertFalse(is_accessor_node(graph.call_method("relu", (source,))))

    def test_all_supported_symbolic_aten_accessor_overloads_are_recognized(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        operations = (torch.ops.aten.sym_size, torch.ops.aten.sym_size.default, torch.ops.aten.sym_size.int,
                      torch.ops.aten.sym_stride, torch.ops.aten.sym_stride.default, torch.ops.aten.sym_stride.int,
                      torch.ops.aten.sym_storage_offset, torch.ops.aten.sym_storage_offset.default,
                      torch.ops.aten.sym_numel.default)
        for operation in operations:
            self.assertTrue(is_accessor_node(graph.call_function(operation, (source,))))

    def test_ordinary_shape_field_metadata_is_not_an_example_tensor(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        source.meta["example_value"] = (2, 3)
        self.assertFalse(is_accessor_node(graph.call_method("size", (source,))))

    def test_changing_example_metadata_updates_accessor_classification(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        node = graph.call_method("size", (source,))
        source.meta["example_value"] = torch.empty((2, 3), device="meta")
        self.assertTrue(is_accessor_node(node))
        del source.meta["example_value"]
        self.assertFalse(is_accessor_node(node))


if __name__ == "__main__":
    run_tests()
