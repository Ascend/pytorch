# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.edge 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.edge
API 签名：edge(a, b, tie_breaker=hash) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | tie_breaker 省略及显式回调；检查相同签名的方向选择 |
| 等价类/边界值 | 已覆盖：相同、不兼容和空签名；严格优先级短路；不兼容签名短路；比较回调异常 |
| 正常传参场景 | 已覆盖：有向特异性边 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import edge


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_strict_specificity_orders_subclass_before_parent(self):
        self.assertTrue(edge((int,), (object,)))
        self.assertFalse(edge((object,), (int,)))

    def test_equal_signatures_require_tie_breaker_preference(self):
        self.assertFalse(edge((int,), (int,), tie_breaker=lambda value: 0))

    def test_empty_signatures_have_no_edge(self):
        self.assertFalse(edge((), ()))

    def test_strict_subclass_precedence_does_not_call_tie_breaker(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import edge as target
        calls = []

        def tie(signature):
            calls.append(signature)
            return 0
        self.assertTrue(target((bool,), (int,), tie_breaker=tie))
        self.assertEqual(calls, [])

    def test_incompatible_signatures_do_not_call_tie_breaker(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import edge as target

        def tie(signature):
            raise RuntimeError("tie breaker must not run")
        self.assertFalse(target((int,), (str,), tie_breaker=tie))

    def test_equivalent_signatures_propagate_tie_breaker_errors(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import edge as target

        def tie(signature):
            raise ValueError("tie comparison")
        with self.assertRaisesRegex(ValueError, "tie comparison"):
            target((int,), (int,), tie_breaker=tie)


if __name__ == "__main__":
    run_tests()
