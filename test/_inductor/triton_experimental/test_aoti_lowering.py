import unittest
from unittest import mock

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.utils import fresh_cache, run_and_get_code
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import torch_npu  # noqa: F401


@instantiate_parametrized_tests
@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestAotiLowering(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @unittest.skip("currently not passing")
    @unittest.skipUnless(
        hasattr(torch.ops.aten.mm, "dtype"), "requires aten.mm.dtype"
    )
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("shape", [(64, 32, 64), (4, 1, 3)])
    def test_mm_out_dtype(self, dtype, shape):
        import torch._inductor.kernel.mm as inductor_mm

        def fn(x, y):
            return torch.mm(x, y, out_dtype=torch.float32)

        m, k, n = shape
        inputs = (
            torch.randn(m, k, device="npu", dtype=dtype),
            torch.randn(k, n, device="npu", dtype=dtype),
        )
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        with fresh_cache(), config.patch("size_asserts", True):
            actual, code = run_and_get_code(compiled, *inputs)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual, fn(*inputs))
        expected_call = (
            "extern_kernels.mm_dtype("
            if hasattr(inductor_mm, "aten_mm_dtype")
            else "torch.ops.aten.mm.dtype("
        )
        self.assertIn(expected_call, "\n".join(code))

    @unittest.skip("currently not passing")
    def test_inplace_constant_pad(self):
        def fn(x):
            x = torch.ops.aten.constant_pad_nd(x + 1, (0, 1, 0, 0), 12345.0)
            return x @ x

        x = torch.randn(2048, 2047, device="npu")
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        before = counters["inductor"]["inplace_padding"]
        with fresh_cache(), config.patch("size_asserts", True):
            actual = compiled(x)
        self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-2)
        self.assertEqual(counters["inductor"]["inplace_padding"] - before, 1)

    @unittest.skip("currently not passing")
    def test_scatter_src_cpp_shim(self):
        def fn(x, index, src):
            return x.scatter(1, index, src)

        x = torch.full((3, 5), 2**40 + 3, dtype=torch.int64, device="npu")
        expected_x = x.clone()
        index = torch.tensor([[0, 2, 3, 1]], device="npu")
        src = torch.full((1, 4), 2**40 + 1, dtype=torch.int64, device="npu")
        compiled = torch.compile(
            fn, fullgraph=True,
            options={
                "npu_backend": "triton_experimental",
                "cpp_wrapper": True,
                "triton.autotune_at_compile_time": True,
            },
        )
        with fresh_cache():
            actual, code = run_and_get_code(compiled, x, index, src)
        self.assertEqual(actual, fn(x, index, src))
        self.assertEqual(x, expected_x)
        self.assertIn(
            "AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_npu_scatter_src_out(",
            "\n".join(code),
        )

    @unittest.skip("currently not passing")
    def test_constant_pad_preserves_int64_values(self):
        def fn(x):
            return torch.ops.aten.constant_pad_nd(x, (1, 1), 7)

        x = torch.tensor([2**40 + 1, -(2**40) + 2], dtype=torch.int64, device="npu")
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        with fresh_cache():
            self.assertEqual(compiled(x), fn(x))


@instantiate_parametrized_tests
class TestAotiLoweringCompat(TestCase):
    @parametrize("version", [(2, 13), (2, 14), (2, 16)])
    def test_scatter_fallback_compat_version_resolution(self, version):
        from torch_npu._compat import _impl, inductor

        with mock.patch.object(_impl, "CURRENT_VERSION", version):
            resolved = _impl.compat_impl_container[
                "compat_generate_scatter_fallback"
            ].resolve()
        expected = (
            inductor.compat_generate_scatter_fallback_upstream
            if version >= (2, 14)
            else inductor.compat_generate_scatter_fallback_local
        )
        self.assertIs(resolved, expected)

    def test_scatter_fallback_compat_local_wraps_bare_shim_call(self):
        from torch_npu._compat import inductor

        class DummyWrapper:
            def __init__(self):
                self.lines = []

            def writeline(self, line):
                self.lines.append(line)

        wrapper = DummyWrapper()
        bare = "aoti_torch_npu_scatter_src_out(buf0, arg0, 1, arg1, arg2);"
        checked = (
            "AOTI_TORCH_ERROR_CODE_CHECK("
            "aoti_torch_npu_scatter_src_out(buf0, arg0, 1, arg1, arg2));"
        )

        def fake_super(*_args, **_kwargs):
            wrapper.writeline("// comment")
            wrapper.writeline(f"    {bare}")
            wrapper.writeline(checked)

        inductor.compat_generate_scatter_fallback_local(wrapper, fake_super)
        self.assertEqual(wrapper.lines, ["// comment", f"    {checked}", checked])
        self.assertNotIn("writeline", wrapper.__dict__)

        def failing_super(*_args, **_kwargs):
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            inductor.compat_generate_scatter_fallback_local(wrapper, failing_super)
        self.assertNotIn("writeline", wrapper.__dict__)

    def test_scatter_fallback_compat_upstream_passthrough(self):
        from torch_npu._compat import inductor

        wrapper = mock.Mock()
        super_fn = mock.Mock(return_value=mock.sentinel.result)
        result = inductor.compat_generate_scatter_fallback_upstream(
            wrapper, super_fn, "a", key="b"
        )
        self.assertIs(result, mock.sentinel.result)
        super_fn.assert_called_once_with("a", key="b")


if __name__ == "__main__":
    run_tests()
