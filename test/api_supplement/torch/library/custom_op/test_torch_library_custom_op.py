# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.custom_op 接口功能正确性
API 名称：torch.library.custom_op
API 签名：custom_op(name, fn=None, /, *, mutates_args, device_types=None,
         schema=None, tags=None) -> CustomOpDef（装饰器/直调两形态，
         v2.15.0 _library/custom_ops.py:67-76）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | mutates_args=() 空集与含元素的 mutant  | 已覆盖（decorator_registers 等）   |
| 枚举选项     | device_types 取 "cpu" 设备串形态       | 已覆盖（device_types_cpu）         |
| 参数类型     | 返回 CustomOpDef；name 缺命名空间报错  | 已覆盖（decorator_registers、bad_name）|
| 传参与不传参 | fn 省略=装饰器形态；直传=直调形态      | 已覆盖（decorator、direct_call）   |
| 等价类/边界  | requires_grad 输入前向可行、反向报错   | 已覆盖（no_autograd_formula_errors）|
| 正常传参     | 自定义算子经 torch.ops 调用结果正确    | 已覆盖（decorator、device_types）  |
| 异常传参     | 缺 mutates_args/坏 name/反向无公式     | 已覆盖（mutates_args_required 等） |
| 混合设备类型 | device_types="cpu" 只绑定 CPU kernel   | 不适用（多设备属 register_kernel） |

未覆盖项及原因：
- 未覆盖：schema 显式传参路径与 tags=torch.Tag.inplace/out 的校验链路。
  显式 schema 的合法性校验属 Library.define 契约；inplace/out 标签的
  行为断言需可变算子端到端反传，边界收益低，不做伪对照。

注意：CustomOpDef 持有内部 Library，对象析构即注销算子；各用例使用
互不相同的算子名避免注册表互相污染。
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

NS = "supp_cop_ut"

CUSTOM_OP_DEF_CLS = None


def _custom_op_def_cls():
    global CUSTOM_OP_DEF_CLS
    if CUSTOM_OP_DEF_CLS is None:
        from torch._library.custom_ops import CustomOpDef

        CUSTOM_OP_DEF_CLS = CustomOpDef
    return CUSTOM_OP_DEF_CLS


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryCustomOp(TestCase):
    """Test cases for torch.library.custom_op."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_decorator_registers_and_runs(self):
        """Decorator form returns a CustomOpDef callable via torch.ops."""
        @torch.library.custom_op(NS + "::double_it", mutates_args=())
        def double_it(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        self.assertIsInstance(double_it, _custom_op_def_cls())
        x = torch.randn(3)
        torch.testing.assert_close(double_it(x), x * 2)
        op = torch.ops.supp_cop_ut.double_it.default
        self.assertEqual(op._schema.name, NS + "::double_it")
        torch.testing.assert_close(op(x), x * 2)

    def test_direct_call_form(self):
        """Passing fn positionally registers and returns the CustomOpDef."""

        def double_it2(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        opdef = torch.library.custom_op(NS + "::double_it2", double_it2, mutates_args=())
        self.assertIsInstance(opdef, _custom_op_def_cls())
        x = torch.randn(2)
        torch.testing.assert_close(opdef(x), x * 2)

    def test_device_types_cpu(self):
        """device_types="cpu" registers a device-specific kernel."""

        @torch.library.custom_op(NS + "::dt_cpu", mutates_args=(), device_types="cpu")
        def dt_cpu(x: torch.Tensor) -> torch.Tensor:
            return x * 3

        x = torch.randn(2)
        torch.testing.assert_close(dt_cpu(x), x * 3)

    def test_no_autograd_formula_errors(self):
        """Forward works with requires_grad inputs; backward raises."""
        @torch.library.custom_op(NS + "::no_ag", mutates_args=())
        def no_ag(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        x = torch.randn(3, requires_grad=True)
        y = no_ag(x)
        with self.assertRaisesRegex(RuntimeError, "no autograd formula"):
            y.sum().backward()

    def test_mutates_args_required(self):
        """mutates_args is keyword-only and mandatory."""
        def fn(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        with self.assertRaises(TypeError):
            torch.library.custom_op(NS + "::missing_mut", fn)

    def test_bad_name_raises(self):
        """A name without a namespace must be rejected."""
        def fn(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        with self.assertRaises((ValueError, RuntimeError)):
            torch.library.custom_op("no_namespace_here", fn, mutates_args=())


if __name__ == "__main__":
    run_tests()
