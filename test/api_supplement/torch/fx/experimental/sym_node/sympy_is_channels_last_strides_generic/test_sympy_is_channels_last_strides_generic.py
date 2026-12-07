# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.sym_node.sympy_is_channels_last_strides_generic 接口功能正确性
API 名称：torch.fx.experimental.sym_node.sympy_is_channels_last_strides_generic
API 签名：sympy_is_channels_last_strides_generic(sizes, strides, dim_order) -> sympy.Basic

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的零尺寸或 rank 不匹配；专用布局不构造无意义的零 rank |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：整数与符号尺寸、步长列表及显式参数 |
| 传参与不传参 | sizes、strides、dim_order 均为必传参数 |
| 等价类/边界值 | 已覆盖：rank 不匹配和歧义单位通道；五维显式顺序；广播零步长；符号步长的条件表达式 |
| 正常传参场景 | 已覆盖：显式通道后置次序和普通布局 |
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

from torch.fx.experimental.sym_node import sympy_is_channels_last_strides_generic
import sympy


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_strides_match_explicit_order(self):
        sizes = list(map(sympy.Integer, [2, 3, 4, 5]))
        channels_last = list(map(sympy.Integer, [60, 1, 15, 3]))
        self.assertEqual(sympy_is_channels_last_strides_generic(sizes, channels_last, [1, 3, 2, 0]), sympy.true)

    def test_row_major_strides_violate_explicit_order(self):
        sizes = list(map(sympy.Integer, [2, 3, 4, 5]))
        standard = list(map(sympy.Integer, [60, 20, 5, 1]))
        self.assertEqual(sympy_is_channels_last_strides_generic(sizes, standard, [1, 3, 2, 0]), sympy.false)

    def test_wrong_rank_is_rejected(self):
        sizes = list(map(sympy.Integer, [2, 3]))
        strides = list(map(sympy.Integer, [3, 1]))
        self.assertEqual(sympy_is_channels_last_strides_generic(sizes, strides, [1, 3, 2, 0]), sympy.false)

    def test_ambiguous_singleton_channels_do_not_imply_channels_last(self):
        sizes = list(map(sympy.Integer, [2, 1, 1, 1]))
        strides = list(map(sympy.Integer, [1, 1, 1, 1]))
        self.assertEqual(sympy_is_channels_last_strides_generic(sizes, strides, [1, 3, 2, 0]), sympy.false)

    def test_explicit_order_supports_five_dimensional_channels_last(self):
        from torch.fx.experimental.sym_node import sympy_is_channels_last_strides_generic as target
        import sympy
        sizes = list(map(sympy.Integer, [2, 3, 4, 5, 6]))
        strides = list(map(sympy.Integer, [360, 1, 90, 18, 3]))
        self.assertEqual(target(sizes, strides, [1, 4, 3, 2, 0]), sympy.true)

    def test_broadcast_channel_stride_is_rejected(self):
        from torch.fx.experimental.sym_node import sympy_is_channels_last_strides_generic as target
        import sympy
        sizes = list(map(sympy.Integer, [2, 3, 4, 5]))
        strides = list(map(sympy.Integer, [60, 0, 15, 3]))
        self.assertEqual(target(sizes, strides, [1, 3, 2, 0]), sympy.false)

    def test_symbolic_channel_stride_retains_layout_condition(self):
        from torch.fx.experimental.sym_node import sympy_is_channels_last_strides_generic as target
        import sympy
        stride = sympy.Symbol("channel_stride", integer=True, nonnegative=True)
        sizes = list(map(sympy.Integer, [2, 3, 4, 5]))
        strides = [sympy.Integer(60), stride, sympy.Integer(15), sympy.Integer(3)]
        expression = target(sizes, strides, [1, 3, 2, 0])
        self.assertEqual(expression.subs(stride, 1), sympy.true)
        self.assertEqual(expression.subs(stride, 0), sympy.false)
        self.assertEqual(expression.subs(stride, 2), sympy.false)


if __name__ == "__main__":
    run_tests()
