# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_lists_of_dims 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_transformation.gen_lists_of_dims
API 签名：gen_lists_of_dims(num_tensors, dim_size, counter) ->
    tuple[list[list[torch.fx.experimental.migrate_gradual_types.constraint.DVar]], int]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空维度、空分支或空约束 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：维度变量、静态维度、动态类型或真实回调 |
| 传参与不传参 | num_tensors、dim_size、counter 均为必传参数 |
| 等价类/边界值 | 已覆盖：零张量和零维度不消耗计数器；连续分配；列表独立；数量参数类型错误 |
| 正常传参场景 | 已覆盖：多个张量分配不重复的维度标识 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 约束场景使用 Z3 的 SAT/UNSAT 作为独立结果断言；不声明数值算子执行或 NPU codegen 覆盖。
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

from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_lists_of_dims


from torch.fx.experimental.migrate_gradual_types.constraint import DVar

@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_dimension_identifiers_are_fresh_across_tensors(self):
        dimensions, counter = gen_lists_of_dims(2, 3, 10)
        self.assertEqual([[dimension.c for dimension in tensor] for tensor in dimensions],
                         [[11, 12, 13], [14, 15, 16]])
        self.assertEqual(counter, 16)
        self.assertEqual(len({dimension.c for tensor in dimensions for dimension in tensor}), 6)

    def test_zero_tensors_allocates_no_dimensions(self):
        self.assertEqual(gen_lists_of_dims(0, 3, 10), ([], 10))

    def test_zero_dimensions_keeps_one_empty_list_per_tensor(self):
        self.assertEqual(gen_lists_of_dims(2, 0, 10), ([[], []], 10))

    def test_successive_allocations_continue_after_the_returned_counter(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_lists_of_dims as target
        first, counter = target(1, 2, 10)
        second, final = target(1, 1, counter)
        self.assertEqual([value.c for value in first[0]], [11, 12])
        self.assertEqual(second[0][0].c, 13)
        self.assertEqual(final, 13)

    def test_dimension_lists_do_not_alias_each_other(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_lists_of_dims as target
        dimensions, counter = target(3, 1, 0)
        dimensions[0].append(DVar(99))
        self.assertEqual([[item.c for item in row] for row in dimensions], [[1, 99], [2], [3]])
        self.assertEqual(counter, 3)

    def test_non_integer_dimension_count_is_rejected(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_lists_of_dims as target
        with self.assertRaises(TypeError):
            target(2, 1.5, 0)

    def test_non_integer_tensor_count_is_rejected(self):
        from torch.fx.experimental.migrate_gradual_types.constraint_transformation import gen_lists_of_dims as target
        with self.assertRaises(TypeError):
            target(1.5, 2, 0)


if __name__ == "__main__":
    run_tests()
