# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.pass_manager.these_before_those_pass_constraint 接口功能正确性
API 名称：torch.fx.passes.pass_manager.these_before_those_pass_constraint
API 签名：these_before_those_pass_constraint(these, those) -> collections.abc.Callable[[collections.abc.Callable[...,
    typing.Any], collections.abc.Callable[..., typing.Any]], bool]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空支持链、初始状态或无迭代边界 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 节点或带可观测状态的 Python pass 回调 |
| 传参与不传参 | these、those 均为必传参数 |
| 等价类/边界值 | 已覆盖：同一回调及经过 wraps 包装的回调比较；多层包装；包装循环错误；仅比较 pass 而不执行 |
| 正常传参场景 | 已覆盖：合法、反向及不相关 pass 顺序 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.passes.pass_manager import these_before_those_pass_constraint, inplace_wrapper, loop_pass


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_constraint_rejects_only_reversed_order(self):
        def first(value):
            return value + 1

        def second(value):
            return value * 2

        def unrelated(value):
            return value - 1

        constraint = these_before_those_pass_constraint(first, second)
        self.assertTrue(constraint(first, second))
        self.assertFalse(constraint(second, first))
        self.assertTrue(constraint(first, unrelated))
        self.assertTrue(constraint(unrelated, second))
        self.assertTrue(constraint(first, first))

    def test_wrapped_pass_comparison(self):
        def first(value):
            return value + 1

        def second(value):
            return value * 2

        wrapped_first = inplace_wrapper(first)
        wrapped_second = loop_pass(second, n_iter=2)
        constraint = these_before_those_pass_constraint(first, second)
        self.assertTrue(constraint(wrapped_first, wrapped_second))
        self.assertEqual(constraint(wrapped_second, wrapped_first), False)

    def test_nested_wrappers_follow_the_declared_identity_policy(self):
        from torch.fx.passes.pass_manager import these_before_those_pass_constraint as target
        from functools import wraps

        def first(value):
            return value

        def second(value):
            return value

        def wrap(fn):
            @wraps(fn)
            def wrapped(value):
                return fn(value)
            return wrapped
        constraint = target(first, second)
        self.assertEqual(constraint(wrap(wrap(second)), wrap(wrap(first))), False)

    def test_a_wrapper_cycle_is_reported_only_by_the_unwrapping_constraint(self):
        from torch.fx.passes.pass_manager import these_before_those_pass_constraint as target

        def first(value):
            return value

        def second(value):
            return value

        def cyclic(value):
            return value
        cyclic.__wrapped__ = cyclic
        constraint = target(first, second)

        with self.assertRaises(ValueError):
            constraint(cyclic, first)

    def test_constraint_comparison_does_not_execute_either_pass(self):
        from torch.fx.passes.pass_manager import these_before_those_pass_constraint as target

        def first(value):
            raise RuntimeError("must not execute")

        def second(value):
            raise RuntimeError("must not execute")
        constraint = target(first, second)
        self.assertTrue(constraint(first, second))
        self.assertFalse(constraint(second, first))


if __name__ == "__main__":
    run_tests()
