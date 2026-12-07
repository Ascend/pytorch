# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unify_refinements.unify_eq 接口功能正确性
API 名称：torch.fx.experimental.unify_refinements.unify_eq
API 签名：unify_eq(list_of_eq) -> Any

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空图、空约束或无依赖状态 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX Graph/Node、类型对象及对应接口参数 |
| 传参与不传参 | list_of_eq 为必传参数 |
| 等价类/边界值 | 已覆盖：空等式和 tuple 结构；未注册的常量冲突；重复一致绑定；序列秩不一致 |
| 正常传参场景 | 已覆盖：变量链和具体值的最一般统一替换 |
| 异常传参场景 | 已覆盖：NotImplementedError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.graph_gradual_typechecker import Equality
from torch.fx.experimental.unification.variable import Var
from torch.fx.experimental.unify_refinements import unify_eq


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_unify_eq_variable_chain_gets_concrete_bindings(self):
        first, second = Var("first"), Var("second")
        mapping = unify_eq([Equality(first, 3), Equality(second, first)])
        self.assertEqual(mapping[first], 3)
        self.assertEqual(mapping[second], 3)

    def test_empty_equations_yield_empty_substitution(self):
        self.assertEqual(unify_eq([]), {})

    def test_structured_equation_binds_nested_variable(self):
        variable = Var("structured")
        mapping = unify_eq([Equality((variable, 2), (4, 2))])
        self.assertEqual(mapping[variable], 4)

    def test_incompatible_scalar_constants_report_an_unregistered_unification(self):
        from torch.fx.experimental.unify_refinements import unify_eq as target
        with self.assertRaisesRegex(NotImplementedError, "_unify: <int, int, dict>"):
            target([Equality(2, 3)])

    def test_consistent_repeated_bindings_keep_a_single_variable_solution(self):
        from torch.fx.experimental.unify_refinements import unify_eq as target
        variable = Var("repeated")
        self.assertEqual(target([Equality(variable, 2), Equality(variable, 2)]), {variable: 2})

    def test_different_rank_sequences_have_no_unifier(self):
        from torch.fx.experimental.unify_refinements import unify_eq as target
        variable = Var("rank")
        self.assertIs(target([Equality((variable, 3), (2, 3, 4))]), False)


if __name__ == "__main__":
    run_tests()
