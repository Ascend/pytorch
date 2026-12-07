# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.check_consistent 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.check_consistent
API 签名：check_consistent(new, old) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | new、old 均为必传参数 |
| 等价类/边界值 | 已覆盖：形状/数值不同及 Tensor-标量类型冲突；秩差异；零元素形状；布尔/数值种类边界 |
| 正常传参场景 | 已覆盖：相同 Tensor 形状和相同数值，dtype 不参与该检查 |
| 异常传参场景 | 已覆盖：AssertionError、RuntimeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import check_consistent


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_equal_shapes_are_consistent_across_dtypes(self):
        first = torch.empty(2, 3, device="meta", dtype=torch.float32)
        second = torch.empty(2, 3, device="meta", dtype=torch.int64)
        self.assertIsNone(check_consistent(first, second))

    def test_equal_scalar_values_are_consistent(self):
        self.assertIsNone(check_consistent(4, 4))
        self.assertIsNone(check_consistent(2.5, 2.5))

    def test_shape_mismatch_is_rejected(self):
        first = torch.empty(2, 3, device="meta")
        with self.assertRaises(RuntimeError):
            check_consistent(first, torch.empty(3, 2, device="meta"))

    def test_scalar_value_mismatch_is_rejected(self):
        with self.assertRaises(RuntimeError):
            check_consistent(4, 5)

    def test_tensor_and_scalar_are_incompatible(self):
        first = torch.empty(2, 3, device="meta")
        with self.assertRaises(AssertionError):
            check_consistent(first, 6)

    def test_tensor_rank_mismatch_is_not_just_a_numel_comparison(self):
        with self.assertRaises(RuntimeError):
            check_consistent(torch.empty((2, 3), device="meta"), torch.empty((6,), device="meta"))

    def test_zero_sized_shapes_are_compared_axis_by_axis(self):
        self.assertIsNone(check_consistent(torch.empty((0, 3), device="meta"), torch.empty((0, 3), device="meta")))
        with self.assertRaises(RuntimeError):
            check_consistent(torch.empty((0, 3), device="meta"), torch.empty((0, 4), device="meta"))

    def test_boolean_old_value_cannot_replace_a_numeric_scalar(self):
        with self.assertRaises(AssertionError):
            check_consistent(1, True)


if __name__ == "__main__":
    run_tests()
