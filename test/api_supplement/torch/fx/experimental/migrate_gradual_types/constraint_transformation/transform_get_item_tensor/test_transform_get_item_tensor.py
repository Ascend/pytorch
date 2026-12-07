# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.transform_get_item_tensor 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.transform_get_item_tensor
API 签名：transform_get_item_tensor(constraint, counter) ->
    tuple[torch.fx.experimental.migrate_gradual_types.constraint.Constraint, int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：非空和零尺寸输入 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：对应的实际 Constraint、TensorType、静态/动态维度与计数器 |
| 传参与不传参 | constraint、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：零尺寸与输出 rank 超过编码上限；空索引保持类型；非完整切片限制；错误约束类型 |
| 正常传参场景 | 已覆盖：整段切片和 None 轴插入 |
| 异常传参场景 | 已覆盖：NotImplementedError、TypeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- Dyn 维度只检查动态标签，不约束其无语义的 payload；不声明数值算子或 NPU codegen 覆盖。
- 仅覆盖该转换器明确支持的默认 slice 和 None，不声明高级索引支持。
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
from torch.fx.tensor_type import Dyn, TensorType
from torch.fx.experimental.migrate_gradual_types.constraint import BinConstraintT, Conj, TVar
from torch.fx.experimental.migrate_gradual_types.operation import op_eq
from torch.fx.experimental.migrate_gradual_types.transform_to_z3 import (
    iterate_till_fixed_point,
    transform_to_z3,
    transform_var,
)

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import transform_get_item_tensor

from torch.fx.experimental.migrate_gradual_types.constraint import GetItemTensor


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _tensor_binding(self, identifier, shape):
        value = Dyn if shape == Dyn else TensorType(shape)
        return BinConstraintT(TVar(identifier), value, op_eq)

    def _formula(self, constraint, counter, bindings):
        normalized, counter = iterate_till_fixed_point(Conj([constraint, *bindings]), counter)
        dimensions = {}
        formula, counter = transform_to_z3(normalized, counter, dimensions)
        return formula, counter, dimensions

    def _check_predicate(self, formula, predicate, details):
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat, details)
        solver.add(z3.Not(predicate))
        verdict = solver.check()
        self.assertEqual(verdict, z3.unsat, details + (str(solver.model()) if verdict == z3.sat else ""))

    def _sat(self, constraint, counter, bindings, expected):
        formula, _, _ = self._formula(constraint, counter, bindings)
        solver = z3.Solver()
        solver.add(formula)
        self.assertEqual(solver.check(), z3.sat if expected else z3.unsat)

    def _tensor_results(self, constraint, counter, bindings, expected):
        formula, counter, dimensions = self._formula(constraint, counter, bindings)
        predicates = []
        for identifier, shape in expected.items():
            actual, counter = transform_var(TVar(identifier), counter, dimensions)
            if shape == Dyn:
                dynamic, counter = transform_var(Dyn, counter, dimensions)
                predicates.append(actual == dynamic)
                continue
            sort = actual.sort()
            constructor = next(index for index in range(sort.num_constructors())
                               if sort.constructor(index).name() == f"tensor{len(shape)}")
            predicates.append(sort.recognizer(constructor)(actual))
            for index, dimension in enumerate(shape):
                encoded = sort.accessor(constructor, index)(actual)
                dimension_sort = encoded.sort()
                tag = dimension_sort.accessor(0, 0)(encoded)
                value = dimension_sort.accessor(0, 1)(encoded)
                predicates.append(tag == (0 if dimension == Dyn else 1))
                if dimension != Dyn:
                    predicates.append(value == dimension)
        self._check_predicate(formula, z3.And(predicates), f"Expected tensor types {expected}; ")


    def _run(self, shape):
        index = (slice(None), None, slice(None))
        source = GetItemTensor(2, index, TVar(2), TVar(1))
        transformed, counter = transform_get_item_tensor(source, 50)
        self._tensor_results(transformed, counter, [self._tensor_binding(1, shape)],
                             {2: [shape[0], 1, shape[1]]})

    def test_transform_get_item_tensor_full_slice_and_new_axis_keep_original_dimensions(self):
        self._run([2, 3])

    def test_indexing_preserves_zero_extent(self):
        self._run([0, 3])

    def test_rank_overflow_constraints_are_unsatisfiable(self):
        source = GetItemTensor(2, (None, None, None), TVar(2), TVar(1))
        transformed, counter = transform_get_item_tensor(source, 50)
        self._sat(transformed, counter, [], False)

    def test_empty_index_preserves_all_original_axes(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            transform_get_item_tensor as target,
        )
        result, counter = target(GetItemTensor(2, (), TVar(2), TVar(1)), 50)
        self._tensor_results(result, counter, [self._tensor_binding(1, [2, Dyn])], {2: [2, Dyn]})

    def test_partial_slice_bounds_are_explicitly_unsupported(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            transform_get_item_tensor as target,
        )
        with self.assertRaises(NotImplementedError):
            target(GetItemTensor(2, (slice(0, 1),), TVar(2), TVar(1)), 50)

    def test_unrelated_constraint_class_is_rejected(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import (
            transform_get_item_tensor as target,
        )
        from torch.fx.experimental.migrate_gradual_types.constraint import T
        with self.assertRaises(TypeError):
            target(T(), 50)


if __name__ == "__main__":
    run_tests()
