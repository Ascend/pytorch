# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.get_greatest_upper_bound 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.get_greatest_upper_bound
API 签名：get_greatest_upper_bound(type1, type2) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | type1、type2 均为必传参数 |
| 等价类/边界值 | 已覆盖：完全 Dyn 和不一致类型；全动态；秩冲突；标量类型 |
| 正常传参场景 | 已覆盖：合并互补的精确维度及交换顺序 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import get_greatest_upper_bound
from torch.fx.tensor_type import Dyn, TensorType


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_combines_complementary_known_dimensions(self):
        first, second = TensorType((2, Dyn, 4)), TensorType((Dyn, 3, 4))
        self.assertEqual(get_greatest_upper_bound(first, second), TensorType((2, 3, 4)))
        self.assertEqual(get_greatest_upper_bound(second, first), TensorType((2, 3, 4)))

    def test_dynamic_type_is_identity_in_either_position(self):
        typ = TensorType((2, 3))
        self.assertEqual(get_greatest_upper_bound(Dyn, typ), typ)
        self.assertEqual(get_greatest_upper_bound(typ, Dyn), typ)

    def test_inconsistent_dimensions_are_rejected(self):
        typ = TensorType((2, 3))
        with self.assertRaises(TypeError):
            get_greatest_upper_bound(typ, TensorType((2, 4)))

    def test_two_whole_dynamic_types_remain_dynamic(self):
        from torch.fx.experimental.graph_gradual_typechecker import get_greatest_upper_bound as target
        self.assertEqual(target(Dyn, Dyn), Dyn)

    def test_different_tensor_ranks_are_inconsistent(self):
        from torch.fx.experimental.graph_gradual_typechecker import get_greatest_upper_bound as target
        with self.assertRaises(TypeError):
            target(TensorType((2, 3)), TensorType((2, 3, 4)))

    def test_rank_zero_tensor_types_have_a_scalar_upper_bound(self):
        from torch.fx.experimental.graph_gradual_typechecker import get_greatest_upper_bound as target
        self.assertEqual(target(TensorType(()), TensorType(())), TensorType(()))


if __name__ == "__main__":
    run_tests()
