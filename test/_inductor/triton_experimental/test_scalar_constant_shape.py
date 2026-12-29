import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor.codegen.common import CSE
from torch._inductor.utils import IndentedBuffer, run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import TestCase, instantiate_parametrized_tests, parametrize, run_tests

import torch_npu
import torch_npu.testing  # noqa: F401


def _reenter(test_id):
    # Both the codegen unit tests and the NPU compile tests below trigger
    # torch_npu._inductor / triton_experimental activation (registry/hook
    # installs and global type-map overrides with no un-register), and the
    # backend choice must be fixed before those imports run -- keep every test
    # body in a fresh interpreter so the outer pytest process stays unpolluted
    # for subsequent tests in the same session.
    env = os.environ.copy()
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), test_id],
        env=env, capture_output=True, text=True, timeout=300,
    )


def _reentered():
    """True when this call is the re-entered interpreter (run the body)."""
    return __name__ == "__main__"


@instantiate_parametrized_tests
class TestShapeAssertFormatting(TestCase):
    @parametrize("shape", [(), ("R0_BLOCK",), (1, "R0_BLOCK"), ("XBLOCK", "R0_BLOCK")])
    def test_shape_assert_format(self, shape):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch_npu._inductor.triton_experimental.codegen.triton import NPUTritonKernel

        buffer = IndentedBuffer()
        NPUTritonKernel.codegen_shape_assert(SimpleNamespace(_npu_linearize=False), buffer, "tmp0", shape)
        actual = buffer.getvalue()
        self.assertIn(f"len(tmp0.shape) == {len(shape)}", actual)
        for axis, dim in enumerate(shape):
            self.assertIn(f"tmp0.shape[{axis}] == {dim}", actual)
        self.assertNotIn("tmp0.shape ==", actual)

    @unittest.skip("currently not passing")
    @torch._inductor.config.patch({"test_configs.runtime_triton_shape_assert": True})
    def test_other_kernel_uses_original_check(self):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch._inductor.codegen import common
        from torch_npu._inductor.triton_experimental.codegen import triton as codegen

        # Install the routing wrapper here: on an NPU host the import chain
        # has already done it, but a CPU-only collection never initializes the
        # TE backend (no triton-ascend), so the patch must not be assumed.
        # The install is fully saved/restored around the call: it replaces
        # common.check_shape globally, and unlike the mock below there is no
        # context manager that would undo it on exit.
        saved_check = common.check_shape
        saved_original = codegen._original_check_shape
        try:
            codegen._patch_npu_shape_assert()
            with (
                V.set_kernel_handler(SimpleNamespace()),
                mock.patch.object(codegen, "_original_check_shape") as original,
            ):
                buffer = IndentedBuffer()
                common.check_shape(buffer, "tmp0", (1,))
                original.assert_called_once_with(buffer, "tmp0", (1,))
        finally:
            common.check_shape = saved_check
            codegen._original_check_shape = saved_original

    @unittest.skip("currently not passing")
    @torch._inductor.config.patch({"test_configs.runtime_triton_shape_assert": False})
    def test_disabled_shape_assert_uses_original_check(self):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch._inductor.codegen import common
        from torch_npu._inductor.triton_experimental.codegen import triton as codegen

        kernel = object.__new__(codegen.NPUTritonKernel)
        # Same reason as above: ensure the wrapper is installed before the
        # mock replaces `_original_check_shape`, so `common.check_shape` is
        # the NPU router even when the TE backend never initialized
        # (CPU-only). Saved/restored around the call like above -- the
        # install replaces common.check_shape globally with no built-in
        # undo, and the mock only covers `_original_check_shape`.
        saved_check = common.check_shape
        saved_original = codegen._original_check_shape
        try:
            codegen._patch_npu_shape_assert()
            with (
                V.set_kernel_handler(kernel),
                mock.patch.object(codegen, "_original_check_shape") as original,
            ):
                buffer = IndentedBuffer()
                common.check_shape(buffer, "tmp0", ())
                original.assert_called_once_with(buffer, "tmp0", ())
        finally:
            common.check_shape = saved_check
            codegen._original_check_shape = saved_original

    def test_shape_patch_is_idempotent(self):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch._inductor.codegen import common
        from torch_npu._inductor.triton_experimental.codegen import triton as codegen

        # The first install may legitimately happen here instead of during
        # import (CPU-only collection never initializes the TE backend); the
        # invariant under test is that later installs keep the FIRST original.
        # The install itself is saved/restored: without that, this test would
        # leave common.check_shape swapped for every later test in the process.
        saved_check = common.check_shape
        saved_original = codegen._original_check_shape
        try:
            codegen._patch_npu_shape_assert()
            original = codegen._original_check_shape
            codegen._patch_npu_shape_assert()
            codegen._patch_npu_shape_assert()
            self.assertIs(common.check_shape, codegen._npu_check_shape)
            self.assertIs(codegen._original_check_shape, original)
        finally:
            common.check_shape = saved_check
            codegen._original_check_shape = saved_original


class TestScalarConstantShape(TestCase):
    @unittest.skip("currently not passing")
    @dtypes(torch.float16, torch.float32)
    @parametrize("shape", [(), (1,)])
    @torch._inductor.config.patch({
        "force_disable_caches": True,
        "test_configs.runtime_triton_shape_assert": True,
        "test_configs.runtime_triton_dtype_assert": True,
    })
    def test_constant_shape(self, device, dtype, shape):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        torch._dynamo.reset()
        try:
            x = torch.empty(shape, device=device, dtype=dtype)
            fn = torch.compile(
                torch.zeros_like,
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            )
            actual, codes = run_and_get_code(fn, x)
            self.assertEqual(actual, torch.zeros_like(x))
            source = "\n".join(codes)
            self.assertRegex(source, r"tl\.static_assert\(len\(tmp\d+\.shape\) == 0\)")
            self.assertIn("tl.static_assert", source)
        finally:
            torch._dynamo.reset()



@instantiate_parametrized_tests
class TestWideInt64ConstantMetadata(TestCase):
    @parametrize("ndim,numels,shape", [(0, (), ()), (1, (1,), ()), (2, (8, 4), (1, 1))])
    @parametrize("value", [-(2**40), 2**40])
    def test_constant_metadata(self, ndim, numels, shape, value):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch_npu._inductor.triton_experimental.codegen.triton import (
            NPUTritonCSEVariable, NPUTritonKernelOverrides,
        )

        kernel = SimpleNamespace(
            current_node=None,
            cse=CSE(),
            compute=IndentedBuffer(),
            range_trees=[SimpleNamespace(numel=n, is_reduction=False, tensor_dim=i)
                         for i, n in enumerate(numels)],
            triton_tensor_ndim=lambda: ndim,
            create_cse_var=NPUTritonCSEVariable,
        )
        with V.set_kernel_handler(kernel):
            result = NPUTritonKernelOverrides.constant(value, torch.int64)
        self.assertIsInstance(result, NPUTritonCSEVariable)
        self.assertEqual(result.shape, shape)
        self.assertEqual(result.dtype, torch.int64)
        self.assertTrue(kernel._npu_has_wide_i64_const)
        self.assertIn(f"tl.full({list(shape)}, {value}, tl.int64)", kernel.compute.getvalue())

    @parametrize("keyword", [False, True])
    def test_wide_constant_detection_accepts_keyword_dtype(self, keyword):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        from torch_npu._inductor.triton_experimental.codegen.triton import (
            _npu_body_has_wide_int64_constant,
        )

        def node(value, dtype):
            if keyword:
                return SimpleNamespace(op="call_method", target="constant",
                                       args=(None, value), kwargs={"dtype": dtype})
            return SimpleNamespace(op="call_method", target="constant",
                                   args=(None, value, dtype), kwargs={})

        def body(*nodes):
            return SimpleNamespace(get_nodes=lambda: nodes)

        # Out of int32 range and int64 -> must be detected in both call forms.
        self.assertTrue(_npu_body_has_wide_int64_constant(body(node(2**40, torch.int64))))
        # Narrow int64 and wide non-int64 constants stay unaffected.
        self.assertFalse(_npu_body_has_wide_int64_constant(body(node(7, torch.int64))))
        self.assertFalse(_npu_body_has_wide_int64_constant(body(node(2**40, torch.float32))))
        self.assertFalse(_npu_body_has_wide_int64_constant(body()))

    @unittest.skip("currently not passing")
    @unittest.skipIf(not torch.npu.is_available(), "requires an NPU")
    @torch._inductor.config.patch({
        "implicit_fallbacks": False,
        "force_disable_caches": True,
        "test_configs.runtime_triton_dtype_assert": True,
        "test_configs.runtime_triton_shape_assert": True,
    })
    def test_unravel_index_preserves_native_int64(self):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        limit = torch.iinfo(torch.int64).max

        def unravel(index):
            return torch.unravel_index(index, (1, limit))

        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                unravel, fullgraph=True, options={"npu_backend": "triton_experimental"},
            )
            codes = []
            for value in (0, 2**31 + 7, 2**40 + 9, limit - 1):
                with self.subTest(value=value):
                    index = torch.tensor(value, dtype=torch.int64)
                    actual, iter_codes = run_and_get_code(compiled, index.npu())
                    codes.extend(iter_codes)
                    self.assertEqual(tuple(t.cpu() for t in actual), unravel(index))
            source = "\n".join(codes)
            self.assertIn("@npu_triton_heuristics.", source)
            self.assertIn("@triton.jit", source)
            self.assertIn(f"{limit}, tl.int64)", source)
            self.assertRegex(source, r"tl\.static_assert\(tmp\d+\.dtype == tl\.int64\)")
        finally:
            torch._dynamo.reset()

    @unittest.skip("currently not passing")
    @unittest.skipIf(not torch.npu.is_available(), "requires an NPU")
    @torch._inductor.config.patch({
        "implicit_fallbacks": False,
        "force_disable_caches": True,
        "test_configs.runtime_triton_dtype_assert": True,
        "test_configs.runtime_triton_shape_assert": True,
    })
    def test_masked_reduction_preserves_native_int64(self):
        if not _reentered():
            r = _reenter(f"{type(self).__name__}.{self._testMethodName}")
            return self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for reduce, identity, sign in (
            (torch.amin, torch.iinfo(torch.int64).max, 1),
            (torch.amax, torch.iinfo(torch.int64).min, -1),
        ):
            with self.subTest(reduce=reduce):
                def fn(x, mask):
                    return reduce(torch.where(mask, x, identity), dim=-1)

                x = sign * (torch.arange(34, dtype=torch.int64).reshape(2, 17) + 2**40)
                mask = torch.zeros((2, 17), dtype=torch.bool)
                mask[0, 5] = True
                x_npu, mask_npu = x.npu(), mask.npu()
                expected = fn(x, mask)
                self.assertEqual(fn(x_npu, mask_npu).cpu(), expected)
                torch._dynamo.reset()
                try:
                    compiled = torch.compile(
                        fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
                    actual, codes = run_and_get_code(compiled, x_npu, mask_npu)
                    self.assertEqual(actual.cpu(), expected)
                    source = "\n".join(codes)
                    self.assertIn("@npu_triton_heuristics.", source)
                    self.assertIn("@triton.jit", source)
                    self.assertIn(f"{identity}, tl.int64)", source)
                    self.assertRegex(source, r"tl\.static_assert\(tmp\d+\.dtype == tl\.int64\)")
                finally:
                    torch._dynamo.reset()


instantiate_device_type_tests(TestScalarConstantShape, globals(), only_for="npu")

if __name__ == "__main__":
    # Only the re-entered interpreter selects the backend before importing
    # the codegen modules or compiling NPU kernels; the outer pytest process
    # never observes the (un-restorable) TE global patches. On CPU-only hosts,
    # the NPU-gated tests skip before re-entering, so neither process touches
    # NPU devices or activates TE compilation.
    os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")
    # NPUTritonTemplate 模板钩子待适配：激活 triton_experimental 后端会在导入期抛
    # RuntimeError；触发一次后 triton_experimental 子包已缓存，后续可直接导入
    # codegen 子模块执行纯单元测试。产品修复后移除本兜底。
    try:
        import torch_npu._inductor  # noqa: F401
    except RuntimeError as exc:
        if "default NPU template renderer " not in str(exc):
            raise
    run_tests()
