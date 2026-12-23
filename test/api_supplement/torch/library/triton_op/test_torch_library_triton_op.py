# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.triton_op 接口功能正确性
API 名称：torch.library.triton_op
API 签名：triton_op(name, fn=None, /, *, mutates_args, schema=None)
         -> CustomOpDef（v2.15.0 _library/triton.py:297-470；内部按
         custom_op 注册并为 fn 注册 fake 与 FunctionalTensorMode 派发规则）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | mutates_args=() 空集形态注册成功       | 已覆盖（registration_and_eager）   |
| 枚举选项     | schema=None（推断）形态                | 已覆盖（registration_and_eager）   |
| 参数类型 | 返回 CustomOpDef；schema 注解推断（含标量参数） | 已覆盖 |
| 传参与不传参 | fn 省略=装饰器形态                     | 已覆盖（registration_and_eager）   |
| 等价类/边界  | eager 真张量 vs FakeTensor 元信息两态  | 已覆盖（registration_and_eager）   |
| 正常传参     | eager 调用结果与 x+y 逐元素对照        | 已覆盖（registration_and_eager）   |
| 异常传参 | mutates_args 缺失 TypeError；同名重复注册静默替换实现 | 已覆盖 |
| 混合设备类型 | triton kernel 实际发射需加速器+triton  | 见未覆盖项与条件用例               |

未覆盖项及原因：
- 未覆盖：内嵌真实 triton kernel 的发射路径。依赖 triton 包与加速器
  同时可用；条件用例 test_triton_kernel_launch 在两者缺一时 skipTest
  （缺依赖），满足条件时才执行发射断言。纯 torch 组合的注册/调用/
  fake 契约无需 triton，已无条件覆盖。

注意：triton_op 生成 CustomOpDef，对象析构即注销算子；用例间使用
独立算子名。
"""
import os
import unittest

import torch

# triton JIT resolves kernel-body names from the MODULE globals, not from
# the enclosing test method's locals. Import tl at module scope (guarded)
# so the @triton.jit kernel below can resolve `tl` on every triton version.
try:
    import triton  # noqa: F401
    from triton import language as tl  # noqa: F401
except ImportError:
    triton = None
    tl = None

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

NS = "supp_trop_ut"


def _has_triton():
    import importlib.util

    return importlib.util.find_spec("triton") is not None


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryTritonOp(TestCase):
    """Test cases for torch.library.triton_op."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator_and_triton(self):
        if not _has_triton():
            self.skipTest("triton dependency missing: triton kernel "
                          "launch path requires the triton package")
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.library.triton_op triton kernel launch "
                          "requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_registration_and_eager(self):
        """triton_op registers a CustomOpDef with inferred schema; eager
        and fake paths work with a pure-torch body (no triton needed)."""
        from torch._library.custom_ops import CustomOpDef
        from torch._subclasses.fake_tensor import FakeTensorMode

        @torch.library.triton_op(NS + "::add_t", mutates_args=())
        def add_t(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        self.assertIsInstance(add_t, CustomOpDef)
        schema = torch.ops.supp_trop_ut.add_t.default._schema
        arg_names = [a.name for a in schema.arguments]
        self.assertEqual(arg_names, ["x", "y"])

        x = torch.randn(3)
        y = torch.randn(3)
        torch.testing.assert_close(add_t(x, y), x + y)
        torch.testing.assert_close(torch.ops.supp_trop_ut.add_t(x, y), x + y)

        with FakeTensorMode():
            out = torch.ops.supp_trop_ut.add_t(torch.randn(2), torch.randn(2))
        from torch._subclasses.fake_tensor import is_fake

        self.assertTrue(is_fake(out) or out.is_meta)
        self.assertEqual(out.shape, (2,))

    def test_mutates_args_required(self):
        """mutates_args is keyword-only and mandatory."""
        def add_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        with self.assertRaises(TypeError):
            torch.library.triton_op(NS + "::missing_mut", add_fn)

    def test_duplicate_registration_replaces(self):
        """Re-defining the same qualified name replaces the implementation
        silently (observed contract of triton_op in torch 2.15)."""
        @torch.library.triton_op(NS + "::dup_add", mutates_args=())
        def dup_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        def dup_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x * 3

        torch.library.triton_op(NS + "::dup_add", dup_fn, mutates_args=())
        x = torch.tensor([1.0, 2.0])
        torch.testing.assert_close(
            torch.ops.supp_trop_ut.dup_add(x, x), x * 3)

    def test_schema_inference_with_scalar_arg(self):
        """triton_op infers schemas including non-tensor scalar args."""
        @torch.library.triton_op(NS + "::scale_t", mutates_args=())
        def scale_t(x: torch.Tensor, factor: float) -> torch.Tensor:
            return x * factor

        schema = torch.ops.supp_trop_ut.scale_t.default._schema
        arg_names = [a.name for a in schema.arguments]
        self.assertEqual(arg_names, ["x", "factor"])
        x = torch.randn(3)
        torch.testing.assert_close(scale_t(x, 3.0), x * 3.0)
        torch.testing.assert_close(
            torch.ops.supp_trop_ut.scale_t(x, 3.0), x * 3.0)

    def test_triton_kernel_launch(self):
        """Functional path with a real triton kernel; skipped without the
        triton dependency or an accelerator (see coverage notes)."""
        self._require_accelerator_and_triton()
        # triton/tl are imported at module scope above so the JIT can resolve
        # them from the module globals.

        # Capability probe: torch_npu <2.14 leaves both the NVIDIA and
        # ascend triton drivers active (transfer_to_npu rebinds torch.cuda.*),
        # so driver.active cannot resolve. torch_npu >= 2.14 pins CudaDriver
        # off inside transfer_to_npu; skip when this build lacks that fix.
        try:
            from triton.runtime.driver import driver
            _ = driver.active
        except RuntimeError as e:
            self.skipTest("triton driver selection is ambiguous on this "
                          "build (torch_npu >= 2.14 pins CudaDriver off): "
                          + str(e)[:70])

        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements,
                       BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        @torch.library.triton_op(NS + "::triton_add", mutates_args=())
        def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            torch.library.wrap_triton(add_kernel)[grid](
                x, y, output, n_elements, 16
            )
            return output

        x = torch.randn(8, device=self.device_name)
        y = torch.randn(8, device=self.device_name)
        torch.testing.assert_close(triton_add(x, y), x + y)


if __name__ == "__main__":
    run_tests()
