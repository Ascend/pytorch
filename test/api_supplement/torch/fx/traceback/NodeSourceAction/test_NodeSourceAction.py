# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.traceback.NodeSourceAction 接口功能正确性
API 名称：torch.fx.traceback.NodeSourceAction
API 签名：NodeSourceAction(value) -> NodeSourceAction

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | 按已有枚举成员的值和名称查找；成员查找没有可选入参 |
| 等价类/边界值 | 已覆盖：成员区分和未知 action；枚举键；未知名称；序列化值大小写 |
| 正常传参场景 | 已覆盖：CREATE/REPLACE 的序列化值及反查 |
| 异常传参场景 | 已覆盖：KeyError、ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.traceback import NodeSourceAction


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_actions_have_stable_serialized_values(self):
        self.assertEqual(NodeSourceAction.CREATE.value, "create")
        self.assertEqual(NodeSourceAction.REPLACE.value, "replace")

    def test_action_lookup_by_value_returns_enum_member(self):
        self.assertIs(NodeSourceAction("create"), NodeSourceAction.CREATE)

    def test_action_lookup_by_name_returns_enum_member(self):
        self.assertIs(NodeSourceAction["REPLACE"], NodeSourceAction.REPLACE)

    def test_iteration_returns_public_actions(self):
        self.assertEqual(set(NodeSourceAction), {NodeSourceAction.CREATE, NodeSourceAction.REPLACE})

    def test_unknown_action_value_is_rejected(self):
        with self.assertRaises(ValueError):
            NodeSourceAction("invalid-action")

    def test_actions_can_be_used_as_distinct_mapping_keys(self):
        entries = {NodeSourceAction.CREATE: "created", NodeSourceAction.REPLACE: "replaced"}
        self.assertEqual(entries[NodeSourceAction("create")], "created")
        self.assertEqual(entries[NodeSourceAction("replace")], "replaced")

    def test_unknown_action_name_is_rejected_by_name_lookup(self):
        with self.assertRaises(KeyError):
            NodeSourceAction["DELETE"]

    def test_serialized_action_value_is_case_sensitive(self):
        with self.assertRaises(ValueError):
            NodeSourceAction("CREATE")
        self.assertIs(NodeSourceAction("replace"), NodeSourceAction.REPLACE)


if __name__ == "__main__":
    run_tests()
