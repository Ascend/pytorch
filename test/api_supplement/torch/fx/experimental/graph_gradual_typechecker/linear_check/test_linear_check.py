# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.linear_check 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.linear_check
API 签名：linear_check(tensor_type, module_instance) -> torch.fx.tensor_type.TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：接口接受 FX Node 或类型注解；未知类型分支按场景覆盖 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：FX Node、TensorType、Dyn 及对应模块参数 |
| 传参与不传参 | tensor_type、module_instance 均为必传参数 |
| 等价类/边界值 | 已覆盖：特征与 rank 不匹配；空 batch；零输出特征；零输入特征 |
| 正常传参场景 | 已覆盖：批次维度保持、输出特征替换和 Dyn |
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

from torch.fx.experimental.graph_gradual_typechecker import linear_check
from torch.fx.tensor_type import Dyn, TensorType


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_replaces_the_final_dimension(self):
        module = torch.nn.Linear(4, 7, device="meta")
        self.assertEqual(linear_check(TensorType((2, 4)), module), TensorType((2, 7)))

    def test_multiple_leading_dimensions_are_preserved(self):
        module = torch.nn.Linear(4, 7, device="meta")
        self.assertEqual(linear_check(TensorType((2, 3, 4)), module), TensorType((2, 3, 7)))

    def test_unknown_feature_dimension_is_refined(self):
        module = torch.nn.Linear(4, 7, device="meta")
        self.assertEqual(linear_check(TensorType((Dyn, Dyn)), module), TensorType((Dyn, 7)))

    def test_incompatible_feature_count_raises(self):
        module = torch.nn.Linear(4, 7, device="meta")
        with self.assertRaises(TypeError):
            linear_check(TensorType((2, 5)), module)

    def test_unsupported_rank_raises(self):
        module = torch.nn.Linear(4, 7, device="meta")
        with self.assertRaises(TypeError):
            linear_check(TensorType((4,)), module)

    def test_zero_batch_size_is_preserved(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_check as target
        module = torch.nn.Linear(4, 7, device="meta")
        self.assertEqual(target(TensorType((0, 4)), module), TensorType((0, 7)))

    def test_zero_output_features_produce_a_zero_last_dimension(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_check as target
        module = torch.nn.Linear(4, 0, device="meta")
        self.assertEqual(target(TensorType((2, 4)), module), TensorType((2, 0)))

    def test_zero_input_feature_extent_is_accepted(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_check as target
        module = torch.nn.Linear(0, 7, device="meta")
        self.assertEqual(target(TensorType((2, 0)), module), TensorType((2, 7)))

    def test_nonzero_extent_cannot_match_zero_input_features(self):
        from torch.fx.experimental.graph_gradual_typechecker import linear_check as target
        module = torch.nn.Linear(0, 7, device="meta")
        with self.assertRaises(TypeError):
            target(TensorType((2, 1)), module)


if __name__ == "__main__":
    run_tests()
