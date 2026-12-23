# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.
set_warn_on_accumulate_grad_stream_mismatch 接口功能正确性
API 名称：torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
API 签名：set_warn_on_accumulate_grad_stream_mismatch(enabled: bool)
         -> None（v2.15.0 graph.py:647-651，转发 torch._C.
         _set_warn_on_accumulate_grad_stream_mismatch；读取端为
         torch._C._warn_on_accumulate_grad_stream_mismatch()，
         见 csrc/Module.cpp:1958-1968）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（enabled 必传布尔）         | 不适用                             |
| 枚举选项     | 开关只有 True/False 两种取值           | 已覆盖（toggle_round_trip）        |
| 参数类型     | 非 bool 实参必须被 C++ 校验拒绝        | 已覆盖（rejects_non_bool）         |
| 传参与不传参 | enabled 必传；包装层接受关键字（缺参 | 已覆盖（kw_only、rejects_non_bool）|
|              | TypeError）；C 绑定仅位置传参          |                                    |
| 等价类 | 设置前后可观测状态翻转并还原 | 状态翻转还原；重复设置幂等；autograd 执行后状态存续 |
| 正常传参     | True/False 写入后读取端一致            | 已覆盖（toggle_round_trip）        |
| 异常传参     | 非 bool 实参触发带文案的运行时错误     | 已覆盖（rejects_non_bool）         |
| 混合设备类型 | 流不匹配告警需多流加速器场景       | 不适用（见未覆盖项）               |
|              | 强相关，此处只验证全局开关契约         |                                    |

未覆盖项及原因：
- 未覆盖：AccumulateGrad 节点流与梯度生产者流不一致时的实际告警行为。
  该行为依赖加速器多流反传工作负载，无法在纯开关契约测试中伪造，
  不做伪对照。

注意：本开关为进程全局状态，每个用例在 setUp/tearDown 中保存并还原
初值，禁止用例间污染。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAutogradGraphSetWarnOnAccumulateGradStreamMismatch(TestCase):
    """Test cases for set_warn_on_accumulate_grad_stream_mismatch."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self._initial = torch._C._warn_on_accumulate_grad_stream_mismatch()

    def tearDown(self):
        torch._C._set_warn_on_accumulate_grad_stream_mismatch(self._initial)
        super().tearDown()

    def test_toggle_round_trip(self):
        """Setting True/False must be observable via the global getter."""
        api = torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
        self.assertIsNone(api(True))
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), True)
        self.assertIsNone(api(False))
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), False)

    def test_rejects_non_bool(self):
        """Non-bool argument must be rejected with a clear message."""
        api = torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
        for bad in (1, None, "true"):
            with self.assertRaisesRegex(RuntimeError, "enabled must be a bool"):
                api(bad)
        self.assertIs(
            torch._C._warn_on_accumulate_grad_stream_mismatch(), self._initial
        )

    def test_positional_only_no_keyword(self):
        """Keyword form of the Python wrapper toggles state; the C-level
        METH_O binding accepts positional args only; missing arg is a
        TypeError."""
        api = torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
        # The wrapper is a plain Python function, so the keyword form is a
        # valid call path: it must actually toggle the observable state.
        api(enabled=True)
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), True)
        api(enabled=False)
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), False)
        # The underlying METH_O binding rejects keyword arguments outright.
        with self.assertRaises(TypeError):
            torch._C._set_warn_on_accumulate_grad_stream_mismatch(enabled=True)
        # Omitting the required argument is a TypeError as well.
        with self.assertRaises(TypeError):
            api()

    def test_repeated_set_same_value_is_idempotent(self):
        """Setting the same value twice keeps the state and raises nothing."""
        api = torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
        api(True)
        api(True)
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), True)
        api(False)
        api(False)
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), False)

    def test_state_survives_autograd_work(self):
        """The flag survives autograd execution; no implicit reset."""
        api = torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch
        x = torch.randn(3, requires_grad=True)
        api(True)
        (x * 2.0).sum().backward()
        self.assertIs(torch._C._warn_on_accumulate_grad_stream_mismatch(), True)
        api(False)


if __name__ == "__main__":
    run_tests()
