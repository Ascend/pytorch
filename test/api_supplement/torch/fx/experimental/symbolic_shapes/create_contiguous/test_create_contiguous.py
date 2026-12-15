# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.create_contiguous 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.create_contiguous
API 签名：create_contiguous(shape: Sequence[Int]) -> list[Int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 非空序列 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 整数或符号整数的序列 |
| 传参与不传参 | shape 必传 |
| 等价类/边界值 | 一维、同尺寸多轴、全单例、符号维度 |
| 正常传参场景 | 同尺寸输入的步长及返回值独立性 |
| 异常传参场景 | 不适用：验证目标版本支持的内部调用。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 等价类/边界值：目标版本的空 shape 和不等轴 shape 与 Tensor 连续步长不同，未据此假定通用行为。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv, create_contiguous

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_rank_one_has_unit_stride(self):
        self.assertEqual(create_contiguous((7,)), [1])

    def test_equal_size_matrix_accepts_list_shape(self):
        self.assertEqual(create_contiguous([4, 4]), list(torch.empty(4, 4).stride()))

    def test_cubic_shape_accumulates_two_products(self):
        self.assertEqual(create_contiguous((3, 3, 3)), list(torch.empty(3, 3, 3).stride()))

    def test_results_do_not_share_mutable_storage(self):
        first = create_contiguous((1, 1, 1))
        first[0] = 99
        self.assertEqual(create_contiguous((1, 1, 1)), [1, 1, 1])

    def test_equal_symbolic_sizes_keep_stride_symbolic(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        size = env.create_unbacked_symint()
        row, last = create_contiguous((size, size))
        self.assertIsInstance(row, torch.SymInt)
        self.assertEqual(row.node.expr, size.node.expr)
        self.assertEqual(last, 1)


if __name__ == "__main__":
    run_tests()
