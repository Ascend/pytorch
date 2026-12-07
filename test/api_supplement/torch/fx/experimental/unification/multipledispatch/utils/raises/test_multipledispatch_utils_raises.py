# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.utils.raises 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.utils.raises
API 签名：raises(err, lamda) -> bool  # codespell:ignore lamda

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | 两个参数均须显式传入 |
| 等价类/边界值 | 已覆盖：异常类型不匹配；异常子类匹配；不同异常传播；成功回调次数与假值返回 |
| 正常传参场景 | 已覆盖：匹配异常与成功回调的不同结果 |
| 异常传参场景 | 已覆盖：LookupError、ZeroDivisionError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.multipledispatch.utils import raises


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_matching_exception_returns_true(self):
        self.assertTrue(raises(ZeroDivisionError, lambda: 1 / 0))

    def test_unmatched_error_object_propagates(self):
        error = LookupError("unmatched")

        def callback():
            raise error

        with self.assertRaises(LookupError) as raised:
            raises(ValueError, callback)
        self.assertIs(raised.exception, error)

    def test_matching_exception_subclass_is_recognized(self):
        from torch.fx.experimental.unification.multipledispatch.utils import raises as target

        class SpecificError(ValueError):
            pass

        def fail():
            raise SpecificError("expected")
        self.assertTrue(target(ValueError, fail))

    def test_base_exception_type_accepts_a_control_flow_exception(self):
        def interrupt():
            raise KeyboardInterrupt()

        self.assertTrue(raises(BaseException, interrupt))

    def test_successful_callable_is_invoked_exactly_once(self):
        from torch.fx.experimental.unification.multipledispatch.utils import raises as target
        calls = []

        def call():
            calls.append(1)
            return False
        self.assertFalse(target(RuntimeError, call))
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    run_tests()
