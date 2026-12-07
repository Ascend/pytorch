# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.expect_true 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.expect_true
API 签名：expect_true(a, skip=0) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | skip 缺省与显式指定调用层级，验证登记断言的位置 |
| 等价类/边界值 | 已覆盖：未知谓词生成延迟运行时断言；静态假值；skip 参数；重复预期的状态保持 |
| 正常传参场景 | 已覆盖：常量 bool 和符号常量的结果 |
| 异常传参场景 | 已覆盖：AssertionError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.symbolic_shapes import expect_true, ShapeEnv
import sympy


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _env(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        return env

    def test_python_booleans_retain_their_value(self):
        self.assertTrue(expect_true(True))
        self.assertFalse(expect_true(False, skip=1))

    def test_statically_known_symbolic_predicates(self):
        env = self._env()
        self.assertTrue(expect_true(env.create_symboolnode(sympy.true)))
        self.assertFalse(expect_true(env.create_symboolnode(sympy.false)))

    def test_unknown_predicate_records_deferred_assertion(self):
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertTrue(expect_true(value > 3))
        assertions = [item.expr for items in env.deferred_runtime_asserts.values() for item in items]
        self.assertTrue(assertions)
        self.assertTrue(any(expression.subs(value.node.expr, 5) == sympy.true for expression in assertions))
        self.assertTrue(any(expression.subs(value.node.expr, 2) == sympy.false for expression in assertions))

    def test_integer_is_not_a_predicate(self):
        with self.assertRaises(AssertionError):
            expect_true(1)

    def test_known_false_predicate_does_not_record_a_deferred_assertion(self):
        from torch.fx.experimental.symbolic_shapes import expect_true as target
        env = self._env()
        value = env.create_unbacked_symint()
        self.assertFalse(target(value < value))
        self.assertEqual(env.deferred_runtime_asserts, {})
        self.assertEqual(env.guards, [])

    def test_skip_reports_the_callers_location_on_deferred_assertion(self):
        import sys

        env = self._env()
        value = env.create_unbacked_symint()

        def report(predicate):
            return expect_true(predicate, skip=1)

        frame = sys._getframe()
        report_line = frame.f_lineno + 1
        self.assertTrue(report(value > 2))
        recorded, = env.deferred_runtime_asserts[value.node.expr]
        self.assertEqual(recorded.msg, f"{frame.f_code.co_filename}:{report_line}")

    def test_repeating_an_expected_predicate_does_not_duplicate_the_assertion(self):
        from torch.fx.experimental.symbolic_shapes import expect_true as target
        env = self._env()
        value = env.create_unbacked_symint()
        predicate = value > 2
        target(predicate)
        before = sum(len(items) for items in env.deferred_runtime_asserts.values())
        target(predicate)
        self.assertEqual(sum(len(items) for items in env.deferred_runtime_asserts.values()), before)


if __name__ == "__main__":
    run_tests()
