# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.pass_manager.loop_pass 接口功能正确性
API 名称：torch.fx.passes.pass_manager.loop_pass
API 签名：loop_pass(base_pass, n_iter=None, predicate=None) -> collections.abc.Callable[[~_T], ~_T]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空支持链、初始状态或无迭代边界 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 节点或带可观测状态的 Python pass 回调 |
| 传参与不传参 | n_iter 和 predicate 分别指定，同时指定或均省略验证错误路径 |
| 等价类/边界值 | 已覆盖：初始 predicate 为假与非正次数；谓词异常；中途 pass 异常；返回对象链式传递 |
| 正常传参场景 | 已覆盖：固定迭代次数和基于新输出的 predicate 重检 |
| 异常传参场景 | 已覆盖：AssertionError、RuntimeError、ValueError；各异常的触发条件见测试方法 |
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

from torch.fx.passes.pass_manager import loop_pass


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_fixed_iteration_count(self):
        visited = []

        def advance(value):
            visited.append(value)
            return value + 2
        self.assertEqual(loop_pass(advance, n_iter=3)(1), 7)
        self.assertEqual(visited, [1, 3, 5])

    def test_predicate_checked_after_each_pass(self):
        visited = []

        def advance(value):
            visited.append(value)
            return value + 2
        self.assertEqual(loop_pass(advance, predicate=lambda value: value < 6)(0), 6)
        self.assertEqual(visited, [0, 2, 4])

    def test_false_initial_predicate_skips_pass(self):
        visited = []

        def advance(value):
            visited.append(value)
            return value + 2
        self.assertEqual(loop_pass(advance, predicate=lambda value: False)(9), 9)
        self.assertEqual(visited, [])

    def test_missing_loop_control(self):
        def identity(value):
            return value
        with self.assertRaises(AssertionError):
            loop_pass(identity)

    def test_mutually_exclusive_loop_controls(self):
        def identity(value):
            return value
        with self.assertRaises(AssertionError):
            loop_pass(identity, n_iter=2, predicate=lambda value: False)

    def test_nonpositive_iteration_limit(self):
        def identity(value):
            return value
        for count in (0, -1):
            with self.subTest(count=count):
                with self.assertRaisesRegex(RuntimeError, "positive int"):
                    loop_pass(identity, n_iter=count)(3)

    def test_predicate_error_stops_before_mutating_the_input(self):
        from torch.fx.passes.pass_manager import loop_pass as target
        calls = []

        def advance(value):
            calls.append(value)
            return value + 1

        def fail(value):
            raise ValueError("loop predicate")
        with self.assertRaisesRegex(ValueError, "loop predicate"):
            target(advance, predicate=fail)(0)
        self.assertEqual(calls, [])

    def test_base_pass_error_stops_later_iterations(self):
        from torch.fx.passes.pass_manager import loop_pass as target
        calls = []

        def advance(value):
            calls.append(value)
            if value == 1:
                raise RuntimeError("second iteration")
            return value + 1
        with self.assertRaisesRegex(RuntimeError, "second iteration"):
            target(advance, n_iter=5)(0)
        self.assertEqual(calls, [0, 1])

    def test_iterations_chain_returned_objects_instead_of_reusing_the_source(self):
        from torch.fx.passes.pass_manager import loop_pass as target
        source = []

        def extend(value):
            return value + [len(value)]
        result = target(extend, n_iter=3)(source)
        self.assertEqual(result, [0, 1, 2])
        self.assertEqual(source, [])
        self.assertIsNot(result, source)


if __name__ == "__main__":
    run_tests()
