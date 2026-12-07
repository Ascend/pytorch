# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.operator_support.any_chain 接口功能正确性
API 名称：torch.fx.passes.operator_support.any_chain
API 签名：any_chain(*op_support) -> torch.fx.passes.operator_support.OperatorSupportBase

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空支持链、初始状态或无迭代边界 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 节点或带可观测状态的 Python pass 回调 |
| 传参与不传参 | 无规则、单个或多个规则；检查逻辑或和短路顺序 |
| 等价类/边界值 | 已覆盖：空链、回调顺序与短路；所有回调的顺序；异常传播；模块映射的运行时更新 |
| 正常传参场景 | 已覆盖：any 链对真实节点的正反判定 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.passes.operator_support import any_chain, create_op_support


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_operator_support_combines_predicates(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        negative = graph.call_function(torch.neg, (source,))
        supports_call = create_op_support(lambda modules, node: node.op == "call_function")
        supports_neg = create_op_support(lambda modules, node: node.target is torch.neg)
        support = any_chain(supports_call, supports_neg)
        self.assertTrue(support.is_node_supported({}, negative))
        self.assertFalse(support.is_node_supported({}, source))

    def test_empty_chain_supports_no_nodes(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        negative = graph.call_function(torch.neg, (source,))
        self.assertEqual(any_chain().is_node_supported({}, negative), False)

    def test_short_circuit_and_callback_order(self):
        node = torch.fx.Graph().placeholder("value")
        calls = []

        def callback(label, result):
            def check(modules, current):
                self.assertIs(current, node)
                calls.append(label)
                return result

            return create_op_support(check)

        support = any_chain(
            callback("first", False), callback("stop", True),
            callback("unreached", False))
        self.assertEqual(support.is_node_supported({}, node), True)
        self.assertEqual(calls, ["first", "stop"])

    def test_every_non_decisive_callback_runs_in_registration_order(self):
        from torch.fx.passes.operator_support import any_chain as target
        from torch.fx.passes.operator_support import create_op_support
        node = torch.fx.Graph().placeholder("value")
        calls = []

        def check(label):
            def predicate(modules, current):
                calls.append(label)
                return False
            return create_op_support(predicate)
        result = target(check("a"), check("b"), check("c")).is_node_supported({}, node)
        self.assertIs(result, False)
        self.assertEqual(calls, ["a", "b", "c"])

    def test_callback_errors_are_visible_before_a_decisive_result(self):
        from torch.fx.passes.operator_support import any_chain as target
        from torch.fx.passes.operator_support import create_op_support
        node = torch.fx.Graph().placeholder("value")

        def fail(modules, current):
            raise ValueError("support callback")
        with self.assertRaisesRegex(ValueError, "support callback"):
            target(create_op_support(fail)).is_node_supported({}, node)

    def test_module_mapping_changes_are_observed_on_each_query(self):
        from torch.fx.passes.operator_support import any_chain as target
        from torch.fx.passes.operator_support import create_op_support
        graph = torch.fx.Graph()
        node = graph.call_module("activation", (graph.placeholder("value"),))
        modules = {"activation": torch.nn.ReLU()}
        support = target(create_op_support(lambda current, item: isinstance(current[item.target], torch.nn.ReLU)))
        self.assertTrue(support.is_node_supported(modules, node))
        modules["activation"] = torch.nn.Identity()
        self.assertFalse(support.is_node_supported(modules, node))


if __name__ == "__main__":
    run_tests()
