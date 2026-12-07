# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.sym_node.sympy_is_contiguous 接口功能正确性
API 名称：torch.fx.experimental.sym_node.sympy_is_contiguous
API 签名：sympy_is_contiguous(sizes, strides) -> sympy.Basic

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的零尺寸或 rank 不匹配；专用布局不构造无意义的零 rank |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：整数与符号尺寸、步长列表及显式参数 |
| 传参与不传参 | sizes、strides 均为必传参数 |
| 等价类/边界值 | 已覆盖：零 rank、单位和零尺寸替换；由真实布局生产者核对扩展、切片和单维转置的连续性 |
| 正常传参场景 | 已覆盖：连续与转置布局的符号表达式 |
| 异常传参场景 | 不适用：有效尺寸/步长组合以布尔或整数结果表达 |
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

from torch.fx.experimental.sym_node import sympy_is_contiguous
import sympy


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_contiguous_strides(self):
        sizes = list(map(sympy.Integer, [2, 3]))
        self.assertEqual(sympy_is_contiguous(sizes, list(map(sympy.Integer, [3, 1]))), sympy.true)

    def test_noncontiguous_strides(self):
        sizes = list(map(sympy.Integer, [2, 3]))
        self.assertEqual(sympy_is_contiguous(sizes, list(map(sympy.Integer, [1, 2]))), sympy.false)

    def test_scalar_layout_is_contiguous(self):
        self.assertEqual(sympy_is_contiguous([], []), sympy.true)

    def test_sympy_is_contiguous_expression_distinguishes_singleton_and_general_sizes(self):
        dimension = sympy.Symbol("dimension", integer=True, nonnegative=True)
        expression = sympy_is_contiguous([dimension, sympy.Integer(3)],
                                         [sympy.Integer(4), sympy.Integer(1)])
        self.assertEqual(expression.subs(dimension, 2), sympy.false)
        self.assertEqual(expression.subs(dimension, 1), sympy.true)
        self.assertEqual(expression.subs(dimension, 0), sympy.true)

    def test_expanded_tensor_producer_exposes_zero_stride_overlap(self):
        from torch.fx.experimental.sym_node import sympy_is_contiguous as target
        value = torch.empty((1, 3), device="meta").expand(4, 3)
        sizes, strides = list(value.shape), list(value.stride())
        import sympy
        sizes = list(map(sympy.Integer, sizes))
        strides = list(map(sympy.Integer, strides))
        self.assertEqual(bool(target(sizes, strides)), False)
        self.assertEqual(value.is_contiguous(), False)

    def test_sliced_tensor_producer_exposes_storage_gaps(self):
        from torch.fx.experimental.sym_node import sympy_is_contiguous as target
        value = torch.empty((4, 6), device="meta")[:, ::2]
        sizes, strides = list(value.shape), list(value.stride())
        import sympy
        sizes = list(map(sympy.Integer, sizes))
        strides = list(map(sympy.Integer, strides))
        self.assertEqual(bool(target(sizes, strides)), False)
        self.assertEqual(value.is_contiguous(), False)

    def test_singleton_transposition_keeps_dense_contiguity(self):
        from torch.fx.experimental.sym_node import sympy_is_contiguous as target
        value = torch.empty((2, 1, 3), device="meta").transpose(0, 1)
        sizes, strides = list(value.shape), list(value.stride())
        import sympy
        sizes = list(map(sympy.Integer, sizes))
        strides = list(map(sympy.Integer, strides))
        self.assertEqual(bool(target(sizes, strides)), True)
        self.assertEqual(value.is_contiguous(), True)


if __name__ == "__main__":
    run_tests()
