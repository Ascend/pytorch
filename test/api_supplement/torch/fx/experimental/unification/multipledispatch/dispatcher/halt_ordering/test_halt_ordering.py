# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.dispatcher.halt_ordering 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.dispatcher.halt_ordering
API 签名：halt_ordering() -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：重复调用与不同类型路由；弃用警告提升为异常；调用协议；弃用调用后的独立状态 |
| 正常传参场景 | 已覆盖：弃用通知及分发注册不变 |
| 异常传参场景 | 已覆盖：FutureWarning、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.multipledispatch.dispatcher import halt_ordering
import warnings
from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_deprecated_call_emits_future_warning(self):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            halt_ordering()
        self.assertEqual(len(captured), 1)
        self.assertTrue(issubclass(captured[0].category, FutureWarning))
        self.assertIn("deprecated", str(captured[0].message))

    def test_halt_ordering_repeated_calls_keep_type_routing(self):
        dispatcher = Dispatcher("repeated_rule")
        dispatcher.add((object,), lambda value: "object")
        dispatcher.add((int,), lambda value: "integer")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            halt_ordering()
            halt_ordering()
        self.assertEqual(dispatcher(3), "integer")
        self.assertEqual(dispatcher("x"), "object")

    def test_deprecation_can_be_promoted_to_an_error(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import halt_ordering as target
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                target()

    def test_unexpected_keyword_is_rejected(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import halt_ordering as target
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            with self.assertRaises(TypeError):
                target(unknown_ordering_option=True)

    def test_ordering_still_accepts_new_rules_after_deprecated_call(self):
        from torch.fx.experimental.unification.multipledispatch.dispatcher import halt_ordering as target
        import warnings
        from torch.fx.experimental.unification.multipledispatch.dispatcher import Dispatcher
        dispatcher = Dispatcher("after_halt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            target()
        dispatcher.add((object,), lambda value: "fallback")
        dispatcher.add((str,), lambda value: "text")
        self.assertEqual(dispatcher("x"), "text")
        self.assertEqual(dispatcher(2), "fallback")


if __name__ == "__main__":
    run_tests()
