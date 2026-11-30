# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.variable.Variable 类的别名/构造契约
API 名称：torch.autograd.variable.Variable
API 签名：class Variable(torch._C._LegacyVariableBase, metaclass=VariableMeta)

源码契约（torch v2.15.0 torch/autograd/variable.py:14-15；
torch/csrc/autograd/python_legacy_variable.cpp:15-111、113-153）：
- Variable 不是 torch.Tensor 的同一对象，Python MRO 也不是 Tensor 子类；但其
  元类 VariableMeta.__instancecheck__ 委托 isinstance(x, torch.Tensor)，即
  isinstance 契约与 Tensor 完全一致（别名契约）；
- 构造 Variable(data, requires_grad=False)（C 层 THPVariable_pynew）返回
  data 的 detach 张量；不传 data 时构造空张量（legacy 序列化路径）；
- volatile=True 触发 UserWarning（"volatile was removed"）且无效；
  volatile 与 requires_grad 同开抛 ValueError（TORCH_CHECK_VALUE）；
  _grad_fn 参数：普通 autograd Node 不满足 THPFunction_Check，先抛
  TypeError（"_grad_fn has to be a Function object"）；真正的
  torch.autograd.Function 实例通过类型校验后抛 RuntimeError
  （"no longer supported"）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 不传 data 构造空张量（numel 0）        | 已覆盖（no_arg_construction_empty）|
| 枚举选项     | requires_grad False/True 两态          | 已覆盖（construction_* 两态断言）  |
| 参数类型     | data 必须为张量；非法 _grad_fn 抛错    | 已覆盖（grad_fn_argument_rejected，|
|              |                                        | Node→TypeError / Function→RuntimeError）|
| 传参与不传参 | 不传参/仅 data/带 requires_grad        | 已覆盖（三个构造用例）             |
| 等价类/边界  | isinstance 对 Tensor 子类（Parameter） | 已覆盖（instancecheck_matches_    |
|              | 与非张量两类                           | tensor）                           |
| 正常传参     | Variable(t) 返回同值 detach 张量       | 已覆盖（construction_returns_     |
|              |                                        | detached_tensor assert_close）     |
| 异常传参     | volatile 警告/组合非法 ValueError/     | 已覆盖（volatile_warns、volatile_  |
|              | grad_fn 拒绝 RuntimeError              | with_requires_grad_raises 等）     |
| 混合设备类型 | 设备张量构造后设备/数值保持            | 已覆盖（construction_on_device，   |
|              |                                        | 需加速器守卫）                     |

未覆盖项及原因：
- 未覆盖：tracing 场景（jit::tracer::isTracing 分支）——需要 Tracer 上下文，
  属 JIT 契约；未覆盖 name= 参数（仅影响元数据名，无稳定可证伪断言点）。
"""
import os
import unittest
import warnings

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
    # TestCase. This file compares CPU floating point tensors only via
    # torch.testing.assert_close, so the fallback is safe.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

from torch.autograd.variable import Variable


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestVariable(TestCase):
    """Alias (isinstance) and construction contracts of legacy Variable."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: device-tensor construction needs a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "device-tensor Variable construction requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_instancecheck_matches_tensor(self):
        """isinstance(x, Variable) is True exactly when
        isinstance(x, torch.Tensor) is True (VariableMeta.__instancecheck__
        delegates to the Tensor check) — including Tensor subclasses like
        Parameter."""
        tensor_cases = [
            torch.ones(2),
            torch.zeros(3, 3),
            torch.nn.Parameter(torch.randn(2)),
        ]
        for obj in tensor_cases:
            self.assertIs(isinstance(obj, Variable), True)
            self.assertIs(isinstance(obj, Variable), isinstance(obj, torch.Tensor))
        non_tensor_cases = [None, 42, 1.5, "tensor", [1, 2], {"a": 1}]
        for obj in non_tensor_cases:
            self.assertIs(isinstance(obj, Variable), False)
            self.assertIs(isinstance(obj, Variable), isinstance(obj, torch.Tensor))

    def test_is_not_tensor_identity(self):
        """Variable is a distinct class from torch.Tensor and neither is a
        Python subclass of the other (the alias lives in isinstance only)."""
        self.assertIsNot(Variable, torch.Tensor)
        self.assertFalse(issubclass(Variable, torch.Tensor))
        self.assertFalse(issubclass(torch.Tensor, Variable))

    def test_metaclass_is_variable_meta(self):
        """type(Variable) is VariableMeta from torch.autograd.variable."""
        from torch.autograd.variable import VariableMeta
        self.assertIs(type(Variable), VariableMeta)

    def test_construction_returns_detached_tensor(self):
        """Variable(t) returns a Tensor with equal values, detached
        (requires_grad False), and not the same object as t."""
        t = torch.ones(2, 3)
        t.requires_grad_(True)
        v = Variable(t)
        self.assertIsInstance(v, torch.Tensor)
        self.assertIsNot(v, t)
        self.assertIs(v.requires_grad, False)
        torch.testing.assert_close(v, t)

    def test_construction_requires_grad_flag(self):
        """Variable(t, requires_grad=True) honors the flag."""
        t = torch.ones(2)
        v = Variable(t, requires_grad=True)
        self.assertIs(v.requires_grad, True)
        torch.testing.assert_close(v, t)

    def test_no_arg_construction_empty(self):
        """Variable() with no data builds an empty tensor (legacy
        serialization path, used by nn.Parameter() with no arguments)."""
        v = Variable()
        self.assertIsInstance(v, torch.Tensor)
        self.assertEqual(v.numel(), 0)

    def test_grad_fn_argument_rejected(self):
        """The legacy _grad_fn argument is rejected. Per the C++ contract
        (python_legacy_variable.cpp:58-95) the THPFunction_Check type gate
        runs first: a plain autograd Node is not a Function object and
        raises TypeError; a genuine torch.autograd.Function instance passes
        the gate and then hits the "no longer supported" RuntimeError."""
        x = torch.ones(2, requires_grad=True)
        node = (x * 2).grad_fn
        self.assertIsNotNone(node)
        t = torch.ones(2)
        # A Node object fails the Function type check first.
        with self.assertRaisesRegex(TypeError,
                                    "_grad_fn has to be a Function object"):
            Variable(t, False, False, node)
        # A real torch.autograd.Function instance passes the type check and
        # reaches the explicit rejection.

        class _IdentityFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):  # noqa: A002 - mirrors upstream signature
                return x

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out

        with self.assertRaisesRegex(RuntimeError, "no longer supported"):
            Variable(t, False, False, _IdentityFn())

    def test_volatile_warns(self):
        """volatile=True emits a UserWarning and has no effect.

        Use warnings.catch_warnings(record=True) instead of
        self.assertWarns: torch_npu's TestCase overrides assertWarns with
        an incompatible call_fn-first signature (not a context manager).
        """
        t = torch.ones(2)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            v = Variable(t, False, True)
        matching = [w for w in ws if issubclass(w.category, UserWarning)
                    and "volatile was removed" in str(w.message)]
        self.assertEqual(len(matching), 1)
        torch.testing.assert_close(v, t)
        self.assertIs(v.requires_grad, False)

    def test_volatile_with_requires_grad_raises(self):
        """volatile and requires_grad together are rejected: TORCH_CHECK_VALUE
        crosses to Python as ValueError."""
        t = torch.ones(2)
        with self.assertRaises(ValueError) as cm:
            Variable(t, True, True)
        self.assertIn("volatile", str(cm.exception))

    def test_execution_engine_attribute(self):
        """Variable carries the imperative execution engine as a class
        attribute."""
        from torch._C import _ImperativeEngine
        self.assertIsInstance(Variable._execution_engine, _ImperativeEngine)

    def test_construction_on_device(self):
        """Construction from a device tensor keeps the device and values."""
        self._require_accelerator()
        t = torch.ones(2, 3, device=self.device_name)
        t.requires_grad_(True)
        v = Variable(t)
        self.assertIsInstance(v, torch.Tensor)
        self.assertEqual(v.device, t.device)
        self.assertIs(v.requires_grad, False)
        torch.testing.assert_close(v, t)


if __name__ == "__main__":
    run_tests()
