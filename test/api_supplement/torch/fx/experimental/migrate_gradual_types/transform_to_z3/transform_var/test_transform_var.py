# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.transform_to_z3.transform_var 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.transform_to_z3.transform_var
API 签名：transform_var(tensor, counter, dimension_dict) -> tuple[typing.Any, int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空逻辑约束或映射；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实渐进类型约束、Z3 表达式、静态与动态维度 |
| 传参与不传参 | tensor、counter、dimension_dict 均为必传参数 |
| 等价类/边界值 | 已覆盖：Dyn 类型与不支持的 0/5 rank；最大支持秩的部分动态编码；变量独立；错误类型 |
| 正常传参场景 | 已覆盖：具体 TensorType 和相同 TVar 编码复用 |
| 异常传参场景 | 已覆盖：AssertionError、NotImplementedError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 以 SMT 可满足性或可证明的形状作为 oracle，不声明数值算子或 NPU codegen 覆盖。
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

import z3
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_var

from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.migrate_gradual_types.constraint import TVar


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _sat(self, formula, expected):
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)

    def test_static_shape_encodes_both_dimensions(self):
        encoded, counter = transform_var(TensorType([2, 3]), 20, {})
        self.assertEqual(encoded.num_args(), 2)
        self.assertEqual([encoded.arg(i).arg(1).as_long() for i in range(2)], [2, 3])
        self.assertEqual(counter, 20)

    def test_repeated_tensor_variable_has_one_identity(self):
        first, _ = transform_var(TVar(3), 20, {})
        again, _ = transform_var(TVar(3), 20, {})
        self._sat(first != again, False)

    def test_whole_dynamic_tensor_is_distinct_from_a_concrete_shape(self):
        dynamic, _ = transform_var(Dyn, 20, {})
        concrete, _ = transform_var(TensorType([2]), 20, {})
        self._sat(dynamic == concrete, False)

    def test_unsupported_tensor_ranks_are_rejected(self):
        for shape in ([], [1, 2, 3, 4, 5]):
            with self.subTest(shape=shape):
                with self.assertRaises(AssertionError):
                    transform_var(TensorType(shape), 20, {})

    def test_four_dimensional_encoding_preserves_a_dynamic_component(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_var as target
        result, counter = target(TensorType([2, Dyn, 0, 4]), 20, {})
        self.assertEqual(result.num_args(), 4)
        self.assertEqual(result.arg(0).arg(1).as_long(), 2)
        self.assertEqual(result.arg(1).arg(0).as_long(), 0)
        self.assertEqual(result.arg(2).arg(1).as_long(), 0)
        self.assertEqual(counter, 21)

    def test_different_tensor_variables_can_have_different_tensor_values(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_var as target
        left, _ = target(TVar(3), 20, {})
        right, _ = target(TVar(4), 20, {})
        self._sat(left != right, True)

    def test_non_tensor_type_is_explicitly_unsupported(self):
        from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import transform_var as target
        with self.assertRaises(NotImplementedError):
            target("Tensor", 20, {})


if __name__ == "__main__":
    run_tests()
