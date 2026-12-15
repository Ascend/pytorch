# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.graph_gradual_typechecker.flatten_check 接口功能正确性
API 名称：torch.fx.experimental.graph_gradual_typechecker.flatten_check
API 签名：flatten_check(tensor_type: Any, start_dim: int, end_dim: int) -> TensorType

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：均为必选入参。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：TensorType，两个维度索引为整数。 |
| 传参与不传参 | 不适用：均为必选入参。 |
| 等价类/边界值 | 已覆盖：全轴、单轴、中段及包含未知维度的维度段。 |
| 正常传参场景 | 已覆盖：保留区间外的维度，将区间内尺寸相乘。 |
| 异常传参场景 | 已覆盖：逆序和越界区间报 TypeError。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 负 start_dim 的行为不作为有效输入的覆盖证据。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

from torch.fx.experimental.graph_gradual_typechecker import flatten_check
from torch.fx.tensor_type import Dyn, TensorType

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_flatten_all_axes(self):
        result = flatten_check(TensorType((2, 3, 5)), 0, -1)
        self.assertEqual(result, TensorType((30,)))

    def test_flatten_middle_axes_preserves_prefix_and_suffix(self):
        result = flatten_check(TensorType((2, 3, 5, 7)), 1, 2)
        self.assertEqual(result, TensorType((2, 15, 7)))

    def test_same_start_and_end_preserves_dimensions(self):
        result = flatten_check(TensorType((2, 3, 5)), 1, 1)
        self.assertEqual(result, TensorType((2, 3, 5)))

    def test_unknown_flattened_dimension_propagates(self):
        result = flatten_check(TensorType((2, Dyn, 5)), 1, -1)
        self.assertEqual(result, TensorType((2, Dyn)))

    def test_reversed_interval_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "Incompatible dimensions"):
            flatten_check(TensorType((2, 3, 5)), 2, 1)

    def test_end_beyond_rank_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "Incompatible dimensions"):
            flatten_check(TensorType((2, 3, 5)), 0, 3)


if __name__ == "__main__":
    run_tests()
