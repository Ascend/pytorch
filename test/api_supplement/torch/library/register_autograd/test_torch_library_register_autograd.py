# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.register_autograd 接口功能正确性
API 名称：torch.library.register_autograd
API 签名：register_autograd(op, backward, /, *, setup_context=None,
         lib=None) -> None（v2.15.0 library.py:1322-1454；backward 签名
         (ctx, *grads)，setup_context 签名 (ctx, inputs, output)）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | setup_context 缺省 None 与显式提供两态 | 已覆盖（grad_constant_scale 等）   |
| 枚举选项     | op 接受 str/CustomerOpDef 两种形态     | 已覆盖（custom_opdef_method_form） |
| 参数类型     | backward/setup_context 均须可调用      | 已覆盖（各用例）                   |
| 传参与不传参 | setup_context 省略=不需要保存量的公式  | 已覆盖（grad_constant_scale）      |
| 等价类/边界  | 线性算子 vs 需保存输入的非线性算子     | 已覆盖（setup_context_saved）      |
| 正常传参 | 反传梯度与解析解对照；setup_context 可保存 forward output | 已覆盖 |
| 异常传参     | 非函数型 schema 注册 autograd 报错     | 已覆盖（non_functional_schema_error）|
| 混合设备类型 | autograd 公式与设备无关               | 不适用（CPU 反传即可验证）         |

未覆盖项及原因：
- 未覆盖：torch.Tag.out 算子注册 autograd 的拒绝路径
  （library.py:1432-1436 的 RuntimeError 分支）——需要定义带 out 语义
  的合法 schema 并通过 _validate_out_schema，构造复杂且该分支文案
  属实现细节；非函数型 schema 的拒绝契约已覆盖同类校验逻辑。

注意：autograd kernel 注册在 Autograd dispatch key 上，随算子注销而
还原；各用例使用独立算子名。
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

NS = "supp_ra_ut"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryRegisterAutograd(TestCase):
    """Test cases for torch.library.register_autograd."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_grad_constant_scale(self):
        """backward without setup_context: grad = 2 * grad_out."""
        @torch.library.custom_op(NS + "::double_it", mutates_args=())
        def double_it(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        def backward(ctx, grad):
            return grad * 2

        torch.library.register_autograd(NS + "::double_it", backward)
        x = torch.randn(3, requires_grad=True)
        y = torch.ops.supp_ra_ut.double_it(x)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.full((3,), 2.0))

    def test_setup_context_saved_quantities(self):
        """setup_context saves the forward input for the backward formula."""
        @torch.library.custom_op(NS + "::square_it", mutates_args=())
        def square_it(x: torch.Tensor) -> torch.Tensor:
            return x * x

        def setup_context(ctx, inputs, output):
            x, = inputs
            ctx.save_for_backward(x)

        def backward(ctx, grad):
            x, = ctx.saved_tensors
            return grad * 2 * x

        torch.library.register_autograd(
            NS + "::square_it", backward, setup_context=setup_context
        )
        x = torch.randn(3, requires_grad=True)
        torch.ops.supp_ra_ut.square_it(x).sum().backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())

    def test_custom_opdef_method_form(self):
        """register_autograd can be called on the CustomOpDef object."""
        @torch.library.custom_op(NS + "::triple_it", mutates_args=())
        def triple_it(x: torch.Tensor) -> torch.Tensor:
            return x * 3

        def backward(ctx, grad):
            return grad * 3

        triple_it.register_autograd(backward)
        x = torch.randn(2, requires_grad=True)
        triple_it(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full((2,), 3.0))

    def test_non_functional_schema_error(self):
        """A mutating op must reject autograd registration."""
        @torch.library.custom_op(NS + "::mutating", mutates_args=("x",))
        def mutating(x: torch.Tensor) -> torch.Tensor:
            x.mul_(2)
            return x

        def backward(ctx, grad):
            return grad

        with self.assertRaisesRegex(RuntimeError, "non-functional operator"):
            torch.library.register_autograd(NS + "::mutating", backward)

    def test_setup_context_can_save_output(self):
        """setup_context receives the forward output and may save it for
        the backward formula (d exp(x)/dx = exp(x) = output)."""
        @torch.library.custom_op(NS + "::exp_it", mutates_args=())
        def exp_it(x: torch.Tensor) -> torch.Tensor:
            return x.exp()

        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(output)

        def backward(ctx, grad):
            out, = ctx.saved_tensors
            return grad * out

        torch.library.register_autograd(
            NS + "::exp_it", backward, setup_context=setup_context
        )
        x = torch.randn(4, requires_grad=True)
        torch.ops.supp_ra_ut.exp_it(x).sum().backward()
        torch.testing.assert_close(x.grad, x.detach().exp())


if __name__ == "__main__":
    run_tests()
