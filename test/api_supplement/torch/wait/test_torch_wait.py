# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.wait 接口功能正确性
API 名称：torch.wait
API 签名：torch.wait(future: torch.futures.Future) -> object

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | Future 结果可为 Tensor/元组/列表/字典/None，参数不可为 None | 已覆盖：test_wait_returns_tensor_result |
|  |  | test_wait_returns_tuple_result, test_wait_returns_list_result, test_wait_returns_dict_result |
|  |  | test_wait_returns_none_result, test_wait_on_none_raises_runtime_error |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | Future 入参；非 Future 报错 | 已覆盖：test_wait_returns_tensor_result/test_wait_on_non_future_raises_type_error |
| 传参与不传参 | future 为必填参数 | 已覆盖：test_wait_missing_argument_raises |
| 等价类/边界值 | 已完成 Future 的同步返回、链式 Future、重复读取一致 | 已覆盖：test_wait_returns_chained_future_result |
|  |  | test_wait_is_idempotent_on_completed_future |
| 正常传参场景 | 阻塞至完成并返回结果（含对象同一性） | 已覆盖：test_wait_returns_tensor_result/test_wait_returns_tensor_object_identity |
| 异常传参场景 | 已完成 Future 携带异常时原样抛出、非 Future 报错 | 已覆盖：test_wait_propagates_future_exception |
|  |  | test_wait_exception_message_preserved, test_wait_on_non_future_raises_type_error |
| 混合设备类型 | 无多 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 接收单个 Future，不做多设备 Tensor 组合，故混合设备维度不适用。
- 本 API 为调度同步原语，返回 host 端结果，不做数值精度对照，仅做等值/同一性断言。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testwait(TestCase):
    """Test cases for torch.wait (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_wait_returns_tensor_result(self):
        """A Future holding a Tensor yields that Tensor."""
        fut = torch.futures.Future()
        expected = torch.tensor([1.0, 2.0, 3.0])
        fut.set_result(expected)
        self.assertTrue(torch.equal(torch.wait(fut), expected))

    def test_wait_returns_tensor_object_identity(self):
        """wait returns the exact object stored in the Future, not a copy."""
        fut = torch.futures.Future()
        expected = torch.arange(5)
        fut.set_result(expected)
        result = torch.wait(fut)
        self.assertIs(result, expected)
        self.assertEqual(result.data_ptr(), expected.data_ptr())

    def test_wait_returns_tuple_result(self):
        """A Future holding a tuple yields an equal tuple."""
        fut = torch.futures.Future()
        fut.set_result((1, 2, 3))
        self.assertEqual(torch.wait(fut), (1, 2, 3))

    def test_wait_returns_none_result(self):
        """A Future holding None yields None."""
        fut = torch.futures.Future()
        fut.set_result(None)
        self.assertIsNone(torch.wait(fut))

    def test_wait_returns_list_result(self):
        """A Future holding a list yields an equal list."""
        fut = torch.futures.Future()
        fut.set_result([1, 2, 3])
        self.assertEqual(torch.wait(fut), [1, 2, 3])

    def test_wait_returns_dict_result(self):
        """A Future holding a dict yields an equal dict."""
        fut = torch.futures.Future()
        fut.set_result({'a': 1, 'b': 2})
        self.assertEqual(torch.wait(fut), {'a': 1, 'b': 2})

    def test_wait_returns_chained_future_result(self):
        """wait on a callback-derived Future returns the callback's result."""
        fut = torch.futures.Future()
        derived = fut.then(lambda f: f.value() * 2)
        fut.set_result(21)
        self.assertEqual(torch.wait(derived), 42)

    def test_wait_is_idempotent_on_completed_future(self):
        """Waiting on the same completed Future twice returns the same value."""
        fut = torch.futures.Future()
        fut.set_result(7)
        self.assertEqual(torch.wait(fut), 7)
        self.assertEqual(torch.wait(fut), 7)

    def test_wait_propagates_future_exception(self):
        """An exception stored in the Future is re-raised by wait."""
        fut = torch.futures.Future()
        fut.set_exception(RuntimeError('boom'))
        with self.assertRaises(RuntimeError):
            torch.wait(fut)

    def test_wait_exception_message_preserved(self):
        """The original exception type and message are preserved."""
        fut = torch.futures.Future()
        fut.set_exception(ValueError('specific failure text'))
        with self.assertRaisesRegex(ValueError, 'specific failure text'):
            torch.wait(fut)

    def test_wait_on_none_raises_runtime_error(self):
        """Passing None is rejected with RuntimeError, not a hang."""
        with self.assertRaises(RuntimeError):
            torch.wait(None)

    def test_wait_on_non_future_raises_type_error(self):
        """Passing a non-Future object is rejected with TypeError."""
        for bad in (123, 'x', [1, 2], 4.5):
            with self.assertRaises(TypeError):
                torch.wait(bad)

    def test_wait_missing_argument_raises(self):
        """future is required; omitting it raises TypeError."""
        with self.assertRaises(TypeError):
            torch.wait()


if __name__ == "__main__":
    run_tests()
