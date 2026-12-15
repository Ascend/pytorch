# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.utils.xfail 接口功能正确性
API 名称：torch.fx.experimental.unification.utils.xfail
API 签名：xfail(func) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：仅接受可调用对象 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：函数和可调用对象 |
| 传参与不传参 | func 为必传参数 |
| 等价类/边界值 | 已覆盖：可调用对象的调用次数、连续调用及失败前副作用 |
| 正常传参场景 | 已覆盖：执行预期失败的回调并返回 None |
| 异常传参场景 | 已覆盖：普通 Exception 被处理，BaseException 继续传播 |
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

from torch.fx.experimental.unification.utils import xfail


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_expected_assertion_failure_returns_none(self):
        def fail():
            raise AssertionError("expected assertion failure")

        self.assertIsNone(xfail(fail))

    def test_base_exception_outside_exception_hierarchy_propagates(self):
        error = BaseException("stop")

        def interrupted():
            raise error

        with self.assertRaises(BaseException) as raised:
            xfail(interrupted)
        self.assertIs(raised.exception, error)

    def test_callable_object_executes_once_before_expected_failure(self):
        from torch.fx.experimental.unification.utils import xfail as target
        calls = []

        class CallableValue:
            def __call__(self):
                calls.append("called")
                raise ValueError("expected failure")
        target(CallableValue())
        self.assertEqual(calls, ["called"])

    def test_callback_side_effects_are_not_rolled_back(self):
        from torch.fx.experimental.unification.utils import xfail as target
        state = []

        def fail():
            state.append("before failure")
            raise LookupError("expected failure")
        target(fail)
        self.assertEqual(state, ["before failure"])

    def test_consecutive_expected_failures_are_independent(self):
        calls = []

        def first():
            calls.append("first")
            raise ValueError("first failure")

        def second():
            calls.append("second")
            raise LookupError("second failure")

        xfail(first)
        xfail(second)
        self.assertEqual(calls, ["first", "second"])


if __name__ == "__main__":
    run_tests()
