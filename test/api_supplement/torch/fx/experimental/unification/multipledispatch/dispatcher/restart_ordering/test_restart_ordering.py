# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.dispatcher.restart_ordering 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.dispatcher.restart_ordering
API 签名：restart_ordering(on_ambiguity=ambiguity_warn) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | on_ambiguity 省略、None 和回调 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 回调及 None；弃用空操作不读取回调参数 |
| 传参与不传参 | on_ambiguity 默认值和显式 None/回调 |
| 等价类/边界值 | 重复调用逐次发出警告；弃用警告提升为异常 |
| 正常传参场景 | 默认调用提示替代方法，None 回调被接受，显式回调不执行 |
| 异常传参场景 | 已覆盖：FutureWarning、TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.multipledispatch.dispatcher import restart_ordering
import warnings


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_default_call_warns_to_reorder_each_dispatcher(self):
        with self.assertWarnsRegex(FutureWarning, r"reorder\(\)") as captured:
            restart_ordering()
        self.assertIn("deprecated", str(captured.warning))

    def test_each_repeated_call_emits_a_future_warning(self):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", FutureWarning)
            for _ in range(2):
                captured.clear()
                restart_ordering()
                self.assertEqual([entry.category for entry in captured], [FutureWarning])


    def test_explicit_none_is_accepted_as_the_callback(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertIsNone(restart_ordering(on_ambiguity=None))

    def test_supplied_ambiguity_callback_is_not_invoked(self):
        def callback(*args):
            self.fail("the deprecated entry point invoked the callback")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            restart_ordering(on_ambiguity=callback)

    def test_deprecation_can_be_promoted_to_an_error(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                restart_ordering()

    def test_unexpected_keyword_is_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            with self.assertRaises(TypeError):
                restart_ordering(unknown_ordering_option=True)


if __name__ == "__main__":
    run_tests()
