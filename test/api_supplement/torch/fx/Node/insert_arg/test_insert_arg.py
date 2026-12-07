# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.Node.insert_arg 接口功能正确性
API 名称：torch.fx.Node.insert_arg
API 签名：Node.insert_arg(self, idx, arg) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空参数列表、None、空字符串及空容器 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | Node、容器、Tensor、符号标量、数值/字符串、range/slice、dtype/device/layout 等 Argument |
| 传参与不传参 | 不适用：idx 和 arg 均必传 |
| 等价类/边界值 | 头/尾插入、重复依赖、值/身份保持及非法索引；重复引用的用户去重；位置参数修改保留关键字依赖 |
| 正常传参场景 | 头/尾插入、嵌套 Node 参数和 users 更新 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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




@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_appended_node_is_registered_as_an_input(self):
        graph = torch.fx.Graph()
        left = graph.placeholder("left")
        right = graph.placeholder("right")
        node = graph.call_function(torch.add, (left,))
        node.insert_arg(1, right)
        self.assertEqual(node.args, (left, right))
        self.assertIn(node, right.users)
        self.assertIn(node, left.users)
        self.assertEqual(node.all_input_nodes, [left, right])

    def test_literal_is_inserted_at_the_front(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        node = graph.call_function(tuple, (source,))
        node.insert_arg(0, 7)
        self.assertEqual(node.args, (7, source))

    def test_first_argument_may_contain_a_node(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(tuple, ())
        node.insert_arg(0, [source])
        self.assertEqual(node.args, ([source],))

    def test_invalid_insertion_keeps_existing_arguments_and_users(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        node = graph.call_function(tuple, ())
        node.insert_arg(0, [source])
        before = node.args
        for index in (-1, 2):
            with self.subTest(index=index):
                with self.assertRaises(AssertionError):
                    node.insert_arg(index, source)
                self.assertEqual(node.args, before)
                self.assertEqual(list(source.users), [node])


    def test_inserting_scalar_or_metadata_preserves_object_identity(self):
        graph = torch.fx.Graph()
        for value in (None, False, -2, 0.5, 1 + 2j, "", torch.float32, self.device, torch.strided,
                      torch.contiguous_format, torch.ops.aten.neg.default, range(3)):
            with self.subTest(value=value):
                node = graph.call_function(tuple, ())
                node.insert_arg(0, value)
                self.assertIs(node.args[0], value)

    def test_tensor_argument_retains_identity(self):
        graph = torch.fx.Graph()
        node = graph.call_function(tuple, ())
        value = torch.ones(1, device=self.device)
        node.insert_arg(0, value)
        self.assertIs(node.args[0], value)

    def test_symbolic_arguments_are_not_concretized(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        size = env.create_unbacked_symint()
        graph = torch.fx.Graph()
        for value in (size, env.create_unbacked_symfloat(), size > 0):
            with self.subTest(wrapper=type(value).__name__):
                node = graph.call_function(tuple, ())
                node.insert_arg(0, value)
                self.assertIs(node.args[0], value)

    def test_nested_node_registers_its_consumer(self):
        for wrap in (lambda x: (x,), lambda x: [x], lambda x: {"value": x}, lambda x: slice(None, x)):
            graph = torch.fx.Graph()
            source = graph.placeholder("value")
            node = graph.call_function(tuple, ())
            value = wrap(source)
            node.insert_arg(0, value)
            self.assertEqual(node.args, (value,))
            self.assertEqual(list(source.users), [node])

    def test_empty_containers_remain_empty(self):
        graph = torch.fx.Graph()
        for value in ((), [], {}):
            with self.subTest(kind=type(value).__name__):
                node = graph.call_function(tuple, ())
                node.insert_arg(0, value)
                self.assertEqual(node.args[0], value)
                self.assertEqual(node.all_input_nodes, [])

    def test_repeated_reference_does_not_duplicate_the_user_registration(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("value")
        node = graph.call_function(tuple, (source,))
        node.insert_arg(1, source)
        self.assertEqual(node.args, (source, source))
        self.assertEqual(list(source.users), [node])
        self.assertEqual(node.all_input_nodes, [source])

    def test_inserting_between_arguments_preserves_keyword_dependencies(self):
        graph = torch.fx.Graph()
        left, right = graph.placeholder("left"), graph.placeholder("right")
        node = graph.call_function(dict, (left,), {"named": right})
        node.insert_arg(1, {"nested": left})
        self.assertEqual(node.args, (left, {"nested": left}))
        self.assertEqual(node.kwargs, {"named": right})
        self.assertIn(node, left.users)
        self.assertIn(node, right.users)


if __name__ == "__main__":
    run_tests()
