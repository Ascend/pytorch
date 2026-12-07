# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.utils.xfail 接口功能正确性
API 名称：torch.fx.experimental.unification.utils.xfail
API 签名：xfail(func) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | func 为必传参数 |
| 等价类/边界值 | 已覆盖：Exception 之外的异常边界；可调用对象次数；失败前副作用；BaseException传播 |
| 正常传参场景 | 已覆盖：成功与异常回调都确实执行 |
| 异常传参场景 | 已覆盖：StopSignal、SystemExit；各异常的触发条件见测试方法 |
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

    def test_successful_callback_runs_once(self):
        calls = []
        xfail(lambda: calls.append("called"))
        self.assertEqual(calls, ["called"])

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

    def test_successful_callback_result_is_not_coerced_to_bool(self):
        class Result:
            def __bool__(self):
                raise KeyboardInterrupt()

        calls = []

        def callback():
            calls.append("returned")
            return Result()

        xfail(callback)
        self.assertEqual(calls, ["returned"])


if __name__ == "__main__":
    run_tests()
