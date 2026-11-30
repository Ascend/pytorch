# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.function.FunctionMeta 元类的身份与构造路径契约
API 名称：torch.autograd.function.FunctionMeta
API 签名：class FunctionMeta(type)；FunctionMeta.__init__(cls, name, bases, attrs)

源码契约（torch v2.15.0 torch/autograd/function.py:473-489）：
- FunctionMeta 是 type 的子类；torch.autograd.function.Function 的元类就是
  FunctionMeta；
- 每次用 FunctionMeta 构造类时，动态生成 name + "Backward" 的
  BackwardCFunction 子类并挂到 cls._backward_cls，其 _forward_cls 指回 cls；
- 同时分配递增且唯一的整数 _autograd_function_id（AUTOGRAD_FUNCTION_COUNTER）。

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | _autograd_function_id 非空（int 类型） | 已覆盖（ids_are_distinct_ints）    |
| 枚举选项     | 无枚举入参                             | 不适用                             |
| 参数类型     | 元类三参构造（name, bases, attrs）     | 已覆盖（subclassing_generates_    |
|              |                                        | backward_cls 经真实类定义触发）    |
| 传参与不传参 | 既有类（Function）与新建子类两条构造路径| 已覆盖（function_metaclass_       |
|              |                                        | identity、subclass 路径）          |
| 等价类/边界  | 两个子类各自得到不同的 _backward_cls   | 已覆盖（each_subclass_distinct_   |
|              |                                        | backward_class）                   |
| 正常传参     | 生成的 backward 类参与真实反向传播     | 已覆盖（backward_cls_is_runtime_  |
|              |                                        | node，梯度数值 assert_close）      |
| 异常传参     | 无定义异常路径（元类构造不做校验）     | 不适用                             |
| 混合设备类型 | 元类构造与设备无关                     | 不适用                             |

未覆盖项及原因：
- 未覆盖：AUTOGRAD_FUNCTION_COUNTER 的具体递增值序列（进程级全局计数器，
  顺序受其他模块定义的 Function 子类影响，只能断言唯一性不能断言具体值）。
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
    # TestCase. This file only checks metaclass structure and CPU-tensor
    # gradients via torch.testing.assert_close, so the fallback is safe.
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
class TestFunctionMeta(TestCase):
    """Metaclass identity and on-the-fly backward class generation contracts."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_function_metaclass_identity(self):
        """FunctionMeta is a type subclass and is the metaclass of Function."""
        fn = torch.autograd.function
        self.assertIsInstance(fn.FunctionMeta, type)
        self.assertTrue(issubclass(fn.FunctionMeta, type))
        self.assertIs(type(fn.Function), fn.FunctionMeta)
        self.assertEqual(fn.FunctionMeta.__name__, "FunctionMeta")

    def test_function_itself_gets_backward_cls(self):
        """Function itself was built by FunctionMeta, so it carries the
        generated FunctionBackward class pointing back at Function."""
        fn = torch.autograd.function
        backward_cls = fn.Function._backward_cls
        self.assertTrue(issubclass(backward_cls, fn.BackwardCFunction))
        self.assertEqual(backward_cls.__name__, "FunctionBackward")
        self.assertIs(backward_cls._forward_cls, fn.Function)

    def test_subclassing_generates_backward_cls(self):
        """Defining a subclass through normal class syntax triggers the
        metaclass: a <Name>Backward subclass of BackwardCFunction is
        generated with _forward_cls pointing back at the subclass."""
        fn = torch.autograd.function

        class SubFn(fn.Function):
            pass

        self.assertIs(type(SubFn), fn.FunctionMeta)
        self.assertTrue(issubclass(SubFn._backward_cls, fn.BackwardCFunction))
        self.assertEqual(SubFn._backward_cls.__name__, "SubFnBackward")
        self.assertIs(SubFn._backward_cls._forward_cls, SubFn)

    def test_ids_are_distinct_ints(self):
        """Each metaclass-built class receives an integer
        _autograd_function_id, and distinct classes get distinct ids."""

        class SubA(torch.autograd.Function):
            pass

        class SubB(torch.autograd.Function):
            pass

        self.assertIsInstance(SubA._backward_cls._autograd_function_id, int)
        self.assertIsInstance(SubB._backward_cls._autograd_function_id, int)
        self.assertNotEqual(SubA._backward_cls._autograd_function_id,
                            SubB._backward_cls._autograd_function_id)

    def test_each_subclass_distinct_backward_class(self):
        """Two subclasses never share the generated backward class."""

        class SubA(torch.autograd.Function):
            pass

        class SubB(torch.autograd.Function):
            pass

        self.assertIsNot(SubA._backward_cls, SubB._backward_cls)
        self.assertIsNot(SubA._backward_cls, torch.autograd.function.Function._backward_cls)

    def test_backward_cls_is_runtime_node(self):
        """The generated backward class is the actual node type at runtime:
        the output's grad_fn is an instance of _backward_cls, and a real
        backward through it yields correct gradients."""
        class DoubleFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * torch.full_like(x, 2.0)

        x = torch.full((4,), 3.0, requires_grad=True)
        out = DoubleFn.apply(x)
        self.assertIs(type(out.grad_fn), DoubleFn._backward_cls)
        self.assertIsInstance(out.grad_fn, DoubleFn._backward_cls)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


if __name__ == "__main__":
    run_tests()
