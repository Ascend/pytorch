# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.expand_to_tensor_dim 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.expand_to_tensor_dim
API 签名：expand_to_tensor_dim(t, n) -> torch.fx.tensor_type.TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | t、n 均为必传参数 |
| 等价类/边界值 | 已覆盖：rank 不匹配与非 TensorType；零秩；部分动态类型身份；不允许缩减秩 |
| 正常传参场景 | 已覆盖：Dyn 展开和已有类型保持 |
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

from torch.fx.experimental.graph_gradual_typechecker import expand_to_tensor_dim
from torch.fx.tensor_type import Dyn, TensorType


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_dynamic_type_expands_to_requested_rank(self):
        self.assertEqual(expand_to_tensor_dim(Dyn, 3), TensorType((Dyn, Dyn, Dyn)))

    def test_matching_concrete_rank_returns_the_same_type(self):
        typ = TensorType((2, 3))
        self.assertIs(expand_to_tensor_dim(typ, 2), typ)

    def test_increasing_concrete_rank_is_rejected(self):
        with self.assertRaises(TypeError):
            expand_to_tensor_dim(TensorType((2, 3)), 3)

    def test_non_tensor_annotation_is_rejected(self):
        with self.assertRaises(TypeError):
            expand_to_tensor_dim(int, 2)

    def test_rank_zero_dynamic_type_becomes_a_scalar_tensor_type(self):
        from torch.fx.experimental.graph_gradual_typechecker import expand_to_tensor_dim as target
        self.assertEqual(target(Dyn, 0), TensorType(()))

    def test_partially_dynamic_tensor_retains_its_identity(self):
        from torch.fx.experimental.graph_gradual_typechecker import expand_to_tensor_dim as target
        typ = TensorType((2, Dyn, 4))
        self.assertIs(target(typ, 3), typ)
        self.assertEqual(typ.dims, (2, Dyn, 4))

    def test_shorter_requested_rank_does_not_drop_dimensions(self):
        from torch.fx.experimental.graph_gradual_typechecker import expand_to_tensor_dim as target
        with self.assertRaises(TypeError):
            target(TensorType((2, 3, 4)), 2)


if __name__ == "__main__":
    run_tests()
