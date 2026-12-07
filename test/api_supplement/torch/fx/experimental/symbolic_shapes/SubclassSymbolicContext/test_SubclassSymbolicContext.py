# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.SubclassSymbolicContext 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.SubclassSymbolicContext
API 签名：SubclassSymbolicContext(dynamic_sizes, dynamic_strides=None, constraint_sizes=None, constraint_strides=None,
    specialize_on=None, view_base_context=None, shape_ids=None, unbacked_bounds=None, inner_contexts=<factory>,
    track_outer_size_stride=True, *, tensor_source, shape_env_to_source_to_symbol_cache=<factory>,
    excluded_sizes=None)
    <factory> 表示默认工厂：inner_contexts=dict；shape_env_to_source_to_symbol_cache=dict，每次调用创建新对象。

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 标量的空维度列表、默认缓存、显式维度约束与子上下文 |
| 枚举选项 | 全部 DimDynamic 大小策略；三种合法 stride 策略及非法值 |
| 参数类型 | 动态策略、约束/回调、内层/基础上下文、shape_ids/bounds/cache 字典 |
| 传参与不传参 | 默认按维度生成的策略、显式约束、缓存、子上下文和外层跟踪开关 |
| 等价类/边界值 | 零维、多维、无上界的符号维度及带 None 的排除项 |
| 正常传参场景 | 不同轴的约束、嵌套上下文符号重用及实例缓存隔离 |
| 异常传参场景 | 非法 stride 策略触发 AssertionError |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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

from torch.fx.experimental.symbolic_shapes import SubclassSymbolicContext
from torch._dynamo.source import LocalSource
from torch.fx.experimental.symbolic_shapes import DimDynamic, SymbolicContext, SymIntSymbolicContext


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_source_specific_cache_is_used_by_the_inner_symbolic_context(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv, StatefulSymbolicContext
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        inner = StatefulSymbolicContext([DimDynamic.DYNAMIC], tensor_source=LocalSource("inner_tensor"))
        outer = SubclassSymbolicContext([DimDynamic.DYNAMIC], tensor_source=LocalSource("outer_tensor"),
                                        inner_contexts={"inner": inner})
        first = env.create_unspecified_symbol(
            7, LocalSource("inner_size"), DimDynamic.DYNAMIC, symbolic_context=outer.inner_contexts["inner"],
        )
        second = env.create_unspecified_symbol(
            7, LocalSource("inner_size"), DimDynamic.DYNAMIC, symbolic_context=inner,
        )
        self.assertIs(first, second)
        self.assertEqual(outer.shape_env_to_source_to_symbol_cache, {})

    def _context(self, sizes=(DimDynamic.DYNAMIC,), **options):
        return SubclassSymbolicContext(list(sizes), tensor_source=LocalSource("outer"), **options)

    def test_size_policies_keep_dimension_order(self):
        sizes = list(DimDynamic)
        self.assertEqual(self._context(sizes).dynamic_sizes, sizes)

    def test_inferred_stride_policy_is_created_for_each_dimension(self):
        sizes = [DimDynamic.DYNAMIC, DimDynamic.STATIC]
        self.assertEqual(self._context(sizes, dynamic_strides=None).dynamic_strides, [DimDynamic.INFER_STRIDE] * 2)

    def test_explicit_stride_policies_keep_dimension_order(self):
        policies = [DimDynamic.DYNAMIC, DimDynamic.INFER_STRIDE, DimDynamic.DUCK]
        ctx = self._context([DimDynamic.DYNAMIC] * 3, dynamic_strides=policies)
        self.assertEqual(ctx.dynamic_strides, policies)

    def test_illegal_stride_policy_is_rejected(self):
        for value in (DimDynamic.STATIC, DimDynamic.UNBACKED, None, "invalid"):
            with self.subTest(value=value), self.assertRaisesRegex(AssertionError, "dynamic_strides"):
                self._context(dynamic_strides=[value])

    def test_empty_shape_has_no_per_dimension_policies(self):
        ctx = self._context([], constraint_sizes=None, constraint_strides=None, specialize_on=None)
        self.assertEqual((ctx.dynamic_strides, ctx.constraint_sizes, ctx.constraint_strides, ctx.specialize_on),
                         ([], [], [], []))

    def test_size_and_stride_constraints_stay_on_their_respective_axes(self):
        from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint
        from torch.utils._sympy.value_ranges import ValueRanges

        size = StrictMinMaxConstraint(warn_only=False, vr=ValueRanges(2, 8))
        stride = StrictMinMaxConstraint(warn_only=False, vr=ValueRanges(1, 4))
        ctx = self._context(constraint_sizes=[size], constraint_strides=[stride])
        self.assertIs(ctx.constraint_sizes[0], size)
        self.assertIs(ctx.constraint_strides[0], stride)

    def test_specialization_callback_stays_on_its_dimension(self):
        def is_even(value):
            return value % 2 == 0

        ctx = self._context([DimDynamic.DYNAMIC] * 2, specialize_on=[[], [is_even]])
        self.assertEqual(ctx.specialize_on[0], [])
        self.assertIs(ctx.specialize_on[1][0], is_even)

    def test_view_retains_its_base_context(self):
        base = SymbolicContext()
        self.assertIs(self._context(view_base_context=base).view_base_context, base)
        self.assertIsNone(self._context().view_base_context)

    def test_shape_ids_preserve_the_named_axis(self):
        ctx = self._context([DimDynamic.DYNAMIC] * 2, shape_ids={1: "width"})
        self.assertEqual(ctx.shape_ids, {1: "width"})
        self.assertIsNone(self._context().shape_ids)

    def test_open_ended_unbacked_bounds(self):
        ctx = self._context(unbacked_bounds={0: (2, None)})
        self.assertEqual(ctx.unbacked_bounds, {0: (2, None)})
        self.assertIsNone(self._context().unbacked_bounds)

    def test_excluded_sizes_can_mix_an_exclusion_and_an_unrestricted_axis(self):
        ctx = self._context([DimDynamic.DYNAMIC] * 2, excluded_sizes=(2, None))
        self.assertEqual(ctx.excluded_sizes, (2, None))
        self.assertIsNone(self._context().excluded_sizes)

    def test_outer_tracking_can_be_disabled(self):
        self.assertTrue(self._context().track_outer_size_stride)
        self.assertFalse(self._context(track_outer_size_stride=False).track_outer_size_stride)

    def test_new_instances_have_independent_inner_contexts(self):
        first = self._context()
        first.inner_contexts["inner"] = SymIntSymbolicContext(None)
        self.assertEqual(self._context().inner_contexts, {})

    def test_symbol_cache_uses_the_mapping_supplied_by_the_caller(self):
        cache = {}
        ctx = self._context(shape_env_to_source_to_symbol_cache=cache)
        ctx.shape_env_to_source_to_symbol_cache[1] = {}
        self.assertEqual(cache, {1: {}})
        self.assertEqual(self._context().shape_env_to_source_to_symbol_cache, {})


if __name__ == "__main__":
    run_tests()
