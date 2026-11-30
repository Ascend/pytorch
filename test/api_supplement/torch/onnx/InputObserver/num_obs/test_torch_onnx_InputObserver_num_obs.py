# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.InputObserver.num_obs 接口功能正确性
API 名称：torch.onnx.InputObserver.num_obs
API 签名：num_obs(self) -> int（源码 torch/onnx/_internal/exporter/
         _input_observer.py:936-938：return 0 if not self.info else len(self.info)，
         即 info 未建立时返回 0，否则返回已采集输入组的数量 len(info.inputs)）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 未采集（info=None）返回 0；采集后返回非 0   | 已覆盖（zero_before_capture、equals_number_of_  |
|              |                                             | captured_calls）                                |
| 枚举选项     | 无枚举入参；返回值为 int 计数               | 已覆盖（zero_before_capture、type_is_int）      |
| 参数类型     | 方法仅含 self，无显式入参                   | 已覆盖（call_with_extra_positional_arg_raises） |
| 传参与不传参 | 仅默认无参调用形态                          | 已覆盖（各用例）                                |
| 等价类/边界  | 调用次数 = 上限（恰为 store_n_calls）与超限 | 已覆盖（capped_at_store_n_calls、               |
|              | 被截断 / 退出上下文后计数保持 三类边界      | count_persists_after_context_exit）             |
| 正常传参     | 每次被监视方法调用都计入观测数              | 已覆盖（equals_number_of_captured_calls）       |
| 异常传参     | 传入多余位置参数必须触发 TypeError          | 已覆盖（call_with_extra_positional_arg_raises） |
| 混合设备类型 | 计数为 Python 层面的采集统计，与设备无关；  | 不适用                                          |
|              | 被监视模型在 CPU 张量上运行                 |                                                 |

未覆盖项及原因：
- 未覆盖：store_n_calls 非法取值（如 0 或负数）的边界行为。源码中
  _store_n_calls 直接参与比较 n_stored < _store_n_calls，未做入参校验，
  其行为属于 __call__ 而非 num_obs 的契约，不做伪断言。
- 未覆盖：num_obs 在 info 内部被截断后的输出/延迟一致性，属于
  InputObserverInfo 的采集契约。

注意：本接口为纯 Python 计数契约，不依赖任何第三方包；被监视模型的
     前向计算在 CPU 张量上进行。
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
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


class _AddOneModel(torch.nn.Module):
    def forward(self, x):
        return x + 1.0


def _make_model():
    return _AddOneModel()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestInputObserverNumObs(TestCase):
    """Test cases for torch.onnx.InputObserver.num_obs."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _run_calls(self, model, observer, n):
        """Run the model n times inside the observer context."""
        with observer(model):
            for _ in range(n):
                model(torch.ones(2, 3))

    def test_zero_before_capture(self):
        """A fresh observer that captured nothing reports num_obs() == 0."""
        observer = torch.onnx.InputObserver()
        result = observer.num_obs()
        self.assertIsInstance(result, int)
        self.assertEqual(result, 0)

    def test_type_is_int(self):
        """num_obs() must return a plain int, not another numeric type."""
        observer = torch.onnx.InputObserver()
        self.assertIsInstance(observer.num_obs(), int)
        self.assertNotIsInstance(observer.num_obs(), bool)

    def test_equals_number_of_captured_calls(self):
        """num_obs() counts each monitored call while storing (below cap)."""
        observer = torch.onnx.InputObserver()
        model = _make_model()
        with observer(model):
            model(torch.ones(2, 3))
            self.assertEqual(observer.num_obs(), 1)
            model(torch.ones(2, 3))
            self.assertEqual(observer.num_obs(), 2)

    def test_boundary_exactly_store_n_calls(self):
        """Boundary: exactly store_n_calls calls -> all of them stored."""
        observer = torch.onnx.InputObserver()
        self._run_calls(_make_model(), observer, 3)
        self.assertEqual(observer.num_obs(), 3)

    def test_capped_at_store_n_calls(self):
        """Calls beyond store_n_calls are not stored: count stops growing."""
        observer = torch.onnx.InputObserver()
        model = _make_model()
        with observer(model, store_n_calls=2):
            for _ in range(5):
                model(torch.ones(2, 3))
            self.assertEqual(observer.num_obs(), 2)
        self.assertEqual(observer.num_obs(), 2)

    def test_count_persists_after_context_exit(self):
        """The captured info survives exiting the context manager."""
        observer = torch.onnx.InputObserver()
        self._run_calls(_make_model(), observer, 2)
        # Forward is restored after exit; the collected data remains.
        model = _make_model()
        with observer(model):
            model(torch.ones(2, 3))
        self.assertEqual(observer.num_obs(), 3)

    def test_call_with_extra_positional_arg_raises(self):
        """num_obs(self) takes no explicit arguments; extra args fail."""
        observer = torch.onnx.InputObserver()
        with self.assertRaises(TypeError):
            observer.num_obs(1)


if __name__ == "__main__":
    run_tests()
