# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.AcceleratorError 接口功能正确性
API 名称：torch.cuda.AcceleratorError
API 签名：AcceleratorError = torch._C.AcceleratorError（异常类，无独立构造签名）

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | 异常消息可为空串与非空串两种构造态                     | 已覆盖（constructor_keeps_message）|
| 枚举选项     | 本接口无枚举入参                                       | 不适用                            |
| 参数类型 | str 消息构造；args 元组完整保留 | 已覆盖 |
| 传参与不传参 | 传消息 vs 不传消息两种构造形态                         | 已覆盖（constructor_keeps_message）|
| 等价类/边界值| 空 / 单字符 / 多字符消息等价类                         | 已覆盖（constructor_keeps_message）|
| 正常传参     | 按源码别名契约：torch.cuda.AcceleratorError 即         | 已覆盖（alias_and_inheritance）   |
|              | torch._C.AcceleratorError 同一对象                     |                                   |
|              | 异常抛出与捕获（raise 后 assertRaises 捕获及消息）     | 已覆盖（raises_and_catch）        |
| 异常传参     | 构造入参无独立校验（继承 RuntimeError 任意入参语义）   | 未覆盖及原因                      |
| 混合设备类型 | 异常类为纯 Python 对象，不涉及设备输入                 | 不适用                            |

未覆盖项及原因：
- 未覆盖：C++ 抛出路径（c10::AcceleratorError 经 HANDLE_EXCEPTION 映射为
  torch.AcceleratorError，见 torch/csrc/Exceptions.h:90 与 Exceptions.cpp:129）。
  该路径需真实加速器硬件级错误（如 HIP unspecified launch failure）触发，
  无法在测试中稳定复现，不做伪造触发。
- 异常传参未覆盖：构造入参无独立校验路径（AcceleratorError 继承
  RuntimeError 的任意入参构造语义，非法入参不会稳定抛错），无可断言的
  稳定异常。

注意：本接口为异常类契约测试（torch/cuda/__init__.py:570 定义别名；
     torch/_C/__init__.pyi.in:3060 声明继承 RuntimeError），不涉及浮点
     Tensor 对照场景。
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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAcceleratorError(TestCase):
    """Test cases for the torch.cuda.AcceleratorError exception contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator_error(self):
        """Guard: the alias lives in torch.cuda and is backed by torch._C."""
        if not hasattr(torch.cuda, 'AcceleratorError'):
            self.skipTest("torch.cuda.AcceleratorError is not provided by this backend")
        if not hasattr(torch._C, 'AcceleratorError'):
            self.skipTest("torch._C.AcceleratorError is missing; the torch.cuda alias "
                          "cannot be verified against its source")

    def test_alias_and_inheritance(self):
        """torch.cuda.AcceleratorError is torch._C.AcceleratorError and subclasses RuntimeError.

        Source contract: torch/cuda/__init__.py:570 rebinds torch._C.AcceleratorError;
        Exceptions.cpp:129 creates it with PyExc_RuntimeError as the base class.
        """
        self._require_accelerator_error()
        self.assertIs(torch.cuda.AcceleratorError, torch._C.AcceleratorError)
        self.assertTrue(issubclass(torch.cuda.AcceleratorError, RuntimeError))

    def test_constructor_keeps_message(self):
        """Constructed instances carry the message and the RuntimeError type.

        A wrong base class or a dropped message would fail these asserts.
        """
        self._require_accelerator_error()
        for msg in ("", "x", "accelerator failure: stream sync error"):
            err = torch.cuda.AcceleratorError(msg)
            self.assertIsInstance(err, RuntimeError)
            self.assertIn(msg, str(err))
        # No-arg construction follows the RuntimeError base contract.
        err = torch.cuda.AcceleratorError()
        self.assertIsInstance(err, RuntimeError)

    def test_raises_and_catch(self):
        """The error can be raised and caught through the torch.cuda alias.

        A class that cannot be raised, is not catchable via the alias, or
        drops the message on propagation fails these asserts.
        """
        self._require_accelerator_error()
        with self.assertRaises(torch.cuda.AcceleratorError) as ctx:
            raise torch.cuda.AcceleratorError("accelerator error probe")
        self.assertIn("accelerator error probe", str(ctx.exception))

    def test_args_tuple_preserved(self):
        """The exception args tuple keeps the constructor arguments."""
        self._require_accelerator_error()
        err = torch.cuda.AcceleratorError("msg", 42)
        self.assertEqual(err.args, ("msg", 42))

    def test_instances_are_independent(self):
        """Two constructed instances are distinct objects with their own
        messages (no singleton or shared-state behavior)."""
        self._require_accelerator_error()
        e1 = torch.cuda.AcceleratorError("first probe")
        e2 = torch.cuda.AcceleratorError("second probe")
        self.assertIsNot(e1, e2)
        self.assertIn("first probe", str(e1))
        self.assertIn("second probe", str(e2))


if __name__ == "__main__":
    run_tests()
