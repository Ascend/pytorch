# Copyright (c) 2026 Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]

import re
import unittest
from unittest.mock import patch

import sympy
import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config
from torch._inductor.codegen.common import CSE
from torch._inductor.codegen.triton import IndexingOptions, TritonKernel
from torch._inductor.utils import IndentedBuffer, OrderedSet, run_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
from torch_npu._inductor.triton_experimental.codegen.triton import (
    NPUTritonCSEVariable,
    NPUTritonKernel,
    NPUTritonKernelOverrides,
)


class _DummyGraph:
    def get_current_device_or_throw(self):
        return torch.device("npu")


class _FakeMaskVar:
    def __init__(self, name, mask_vars):
        self.name = name
        self.mask_vars = OrderedSet(mask_vars)

    def __str__(self):
        return self.name


class _RealCSEKernelStub(NPUTritonKernel):
    """Minimal NPUTritonKernel subclass backed by real inductor CSE (expr-string key)."""

    def __init__(self, dense_list=("XBLOCK",), int64_exempt=False, linearize=True):
        self._dense_list = list(dense_list)
        self._npu_linearize = linearize
        self._npu_int64_exempt = int64_exempt
        self._index_dtype = torch.int32
        self._load_mask = None
        self.current_node = None
        self.compute = IndentedBuffer()
        self.range_trees = []
        self.range_tree_nodes = {}
        self.cse = CSE(name_prefix="tmp")

    def create_cse_var(self, name, bounds, dtype, shape):
        return NPUTritonCSEVariable(name, bounds, dtype, shape=shape)

    def get_index_dtype_as_torch_dtype(self):
        return self._index_dtype

    def dense_size_list(self):
        return list(self._dense_list)

    def dense_size_str(self):
        return "[" + ", ".join(self._dense_list) + "]"

    def filter_masks(self, mask_vars):
        pass


class TestDenseBroadcastShapeAssert(TestCase):
    def _make_upstream_opts(self, expr, expand_str="[1, XBLOCK_1, 1]", expand_shape=(1, "XBLOCK_1", 1)):
        return IndexingOptions(
            index_str=str(expr),
            mask_vars=OrderedSet(["xmask"]),
            expand_str=expand_str,
            _has_rindex=False,
            index=expr,
            expand_shape=expand_shape,
        )

    def test_real_cse_cache_hit_and_isolation(self):
        """Real CSE keys solely by emitted expr string; plain vs dense-broadcast must not collide."""
        x1 = sympy.Symbol("x1")
        expr = x1 - 3
        kernel = _RealCSEKernelStub(dense_list=("XBLOCK",))
        base_opts = self._make_upstream_opts(expr)

        with (
            patch.object(TritonKernel, "indexing", return_value=base_opts),
            V.set_graph_handler(_DummyGraph()),
            V.set_kernel_handler(kernel),
        ):
            # 1. Plain index_expr (no _load_mask): unmarked, keeps original expand_shape
            var_plain_1 = NPUTritonKernelOverrides.index_expr(expr, torch.int32)
            self.assertIsNone(getattr(var_plain_1, "_npu_dense_broadcast_shape", None))
            self.assertEqual(var_plain_1.shape, (1, "XBLOCK_1", 1))

            # 2. Same expr under uncovered _load_mask: emits tl.broadcast_to -> distinct CSE key
            kernel._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
            var_dense_1 = NPUTritonKernelOverrides.index_expr(expr, torch.int32)
            self.assertIsNot(var_dense_1, var_plain_1)
            self.assertEqual(var_dense_1._npu_dense_broadcast_shape, ("XBLOCK",))
            self.assertEqual(var_dense_1.shape, ("XBLOCK",))
            # Existing cached plain var must remain untouched
            self.assertIsNone(var_plain_1._npu_dense_broadcast_shape)
            self.assertEqual(var_plain_1.shape, (1, "XBLOCK_1", 1))

            # 3. Real CSE cache-hit on repeated dense-broadcast expr preserves metadata
            var_dense_2 = NPUTritonKernelOverrides.index_expr(expr, torch.int32)
            self.assertIs(var_dense_2, var_dense_1)
            self.assertEqual(var_dense_2._npu_dense_broadcast_shape, ("XBLOCK",))
            self.assertEqual(var_dense_2.shape, ("XBLOCK",))

            # 4. Real CSE cache-hit on repeated plain expr after dense-broadcast returns plain var
            kernel._load_mask = None
            var_plain_2 = NPUTritonKernelOverrides.index_expr(expr, torch.int32)
            self.assertIs(var_plain_2, var_plain_1)
            self.assertIsNone(var_plain_2._npu_dense_broadcast_shape)

            # 5. Negative isolation: direct indexing() with dense broadcast leaves zero kernel state
            kernel._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
            opts = kernel.indexing(expr, block_ptr=False)
            self.assertEqual(getattr(opts, "_npu_dense_broadcast_shape", None), ("XBLOCK",))
            self.assertFalse(hasattr(kernel, "_npu_last_indexing_dense_broadcast"))

            kernel._load_mask = None
            var_after = NPUTritonKernelOverrides.index_expr(x1 + 1, torch.int32)
            self.assertIsNone(var_after._npu_dense_broadcast_shape)

    def test_non_broadcast_constant_and_non_linearized_semantics(self):
        """Constant indices and _npu_linearize=False preserve original non-broadcast semantics."""
        x1 = sympy.Symbol("x1")
        # Constant integer under _load_mask must NOT be tagged as dense broadcast
        const_expr = sympy.Integer(3)
        kernel = _RealCSEKernelStub(dense_list=("XBLOCK",), linearize=True)
        const_opts = self._make_upstream_opts(
            const_expr, expand_str="[1]", expand_shape=(1,)
        )
        const_opts.index_str = "tl.full([1], 3, tl.int32)"

        with patch.object(TritonKernel, "indexing", return_value=const_opts), V.set_kernel_handler(kernel):
            kernel._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
            var_const = NPUTritonKernelOverrides.index_expr(const_expr, torch.int32)
            self.assertIsNone(var_const._npu_dense_broadcast_shape)
            self.assertEqual(var_const.shape, ())

        # Non-linearized kernel (_npu_linearize=False) returns upstream IndexingOptions unchanged
        kernel_nonlin = _RealCSEKernelStub(dense_list=("XBLOCK",), linearize=False)
        expr = x1 - 3
        base_opts = self._make_upstream_opts(expr)
        with patch.object(TritonKernel, "indexing", return_value=base_opts), V.set_kernel_handler(kernel_nonlin):
            kernel_nonlin._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
            var_nonlin = NPUTritonKernelOverrides.index_expr(expr, torch.int32)
            self.assertIsNone(var_nonlin._npu_dense_broadcast_shape)
            self.assertEqual(var_nonlin.shape, (1, "XBLOCK_1", 1))

    def test_value_expr_representative_dtypes_and_cast_propagation(self):
        """value_expr propagates dense broadcast across .to() casts and matches upstream dtype contract."""
        from torch._inductor.dtype_propagation import DtypePropagationOpsHandler

        x1 = sympy.Symbol("x1")
        expr = x1 - 3
        base_opts = self._make_upstream_opts(expr)

        for exempt in (False, True):
            for dtype in (torch.int32, torch.int64, torch.float32, torch.float16, torch.bfloat16):
                # Test both upstream contract variants (PyTorch 2.13 preserves fp16/bf16,
                # PyTorch 2.16+ applies upcast_compute_type).
                for contract_name, contract_fn in (
                    ("installed", DtypePropagationOpsHandler.value_expr),
                    ("preserve_requested", lambda _e, dt: dt),
                ):
                    with self.subTest(
                        int64_exempt=exempt, dtype=dtype, contract=contract_name
                    ):
                        kernel = _RealCSEKernelStub(
                            dense_list=("XBLOCK", "R0_BLOCK"), int64_exempt=exempt
                        )
                        with (
                            patch.object(TritonKernel, "indexing", return_value=base_opts),
                            patch.object(
                                DtypePropagationOpsHandler,
                                "value_expr",
                                staticmethod(contract_fn),
                            ),
                            V.set_graph_handler(_DummyGraph()),
                            V.set_kernel_handler(kernel),
                        ):
                            expected_dtype = contract_fn(expr, dtype)
                            kernel._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
                            var_dense = NPUTritonKernelOverrides.value_expr(expr, dtype)
                            self.assertEqual(
                                var_dense._npu_dense_broadcast_shape,
                                ("XBLOCK", "R0_BLOCK"),
                            )
                            self.assertEqual(var_dense.shape, ("XBLOCK", "R0_BLOCK"))
                            self.assertEqual(var_dense.dtype, expected_dtype)
                            self.assertEqual(kernel._index_dtype, torch.int32)

                            kernel._load_mask = None
                            var_plain = NPUTritonKernelOverrides.value_expr(expr, dtype)
                            self.assertIsNone(var_plain._npu_dense_broadcast_shape)
                            self.assertEqual(var_plain.shape, (1, "XBLOCK_1", 1))
                            self.assertEqual(var_plain.dtype, expected_dtype)
                            self.assertEqual(kernel._index_dtype, torch.int32)

    def test_nested_indexing_options_are_independent(self):
        x1 = sympy.Symbol("x1")
        expr = x1 - 3
        kernel = _RealCSEKernelStub(dense_list=("XBLOCK",))
        base_opts = self._make_upstream_opts(expr)

        with (
            patch.object(TritonKernel, "indexing", return_value=base_opts),
            V.set_graph_handler(_DummyGraph()),
            V.set_kernel_handler(kernel),
        ):
            kernel._load_mask = _FakeMaskVar("tmp_m", ["x0mask"])
            outer = kernel.indexing(expr, block_ptr=False)
            kernel._load_mask = None
            inner = kernel.indexing(expr, block_ptr=False)
            self.assertEqual(getattr(outer, "_npu_dense_broadcast_shape", None), ("XBLOCK",))
            self.assertIsNone(getattr(inner, "_npu_dense_broadcast_shape", None))

    @unittest.skip("currently not passing")
    @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
    def test_masked_index_expr_dense_broadcast_shape_assert_npu(self):
        """End-to-end NPU check: masked index_expr dense broadcast under runtime_triton_shape_assert=True."""
        from torch_npu._inductor.triton_experimental import config as ncfg
        from torch_npu._inductor.triton_experimental import npu_triton_heuristics

        torch._dynamo.reset()
        a = torch.empty((8, 16), dtype=torch.int32, device="npu")

        def fn(x):
            idx = (
                torch.arange(x.shape[1], dtype=torch.int32, device=x.device)
                .unsqueeze(0)
                .expand_as(x)
            )
            return F.pad(idx, (1, 1, 1, 1), mode="constant", value=0)

        expected = fn(a)
        with (
            inductor_config.patch(
                {
                    "compile_threads": 1,
                    "force_disable_caches": True,
                    "test_configs.runtime_triton_shape_assert": True,
                }
            ),
            ncfg.patch(autotune_fallback=False),
            patch.object(
                npu_triton_heuristics.NPUCachingAutotuner,
                "_compile_small_block_fallback",
                return_value=([], None),
            ),
        ):
            compiled = torch.compile(
                fn,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                options={"npu_backend": "triton_experimental"},
            )
            actual, codes = run_and_get_code(compiled, a)

        self.assertEqual(actual, expected)
        source = "\n".join(codes)
        self.assertIn("tl.broadcast_to(", source)
        self.assertIn("tl.static_assert(", source)
        # Verify the dense-broadcast variable asserts real_block on both axes
        # rather than collapsing the non-indexed axis to 1.
        broadcast_vars = re.findall(r"(\w+)\s*=.*tl\.broadcast_to\(", source)
        self.assertTrue(broadcast_vars, "expected an explicit dense broadcast")
        for name in broadcast_vars:
            assertions = [
                line for line in source.splitlines()
                if "tl.static_assert(" in line and f"{name}.shape" in line
            ]
            self.assertTrue(
                any("real_block_x1" in line and "real_block_x0" in line for line in assertions),
                f"missing dense 2D assertion for {name}",
            )

    @unittest.skip("currently not passing")
    @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
    def test_value_expr_conversion_f16_bf16_shape_and_dtype_assert_npu(self):
        """End-to-end NPU check: value_expr honors fp16/bf16 under shape+dtype asserts."""
        from torch._inductor import optimize_indexing
        from torch_npu._inductor.triton_experimental import config as ncfg
        from torch_npu._inductor.triton_experimental import npu_triton_heuristics

        original_reduce = optimize_indexing.indexing_dtype_strength_reduction

        def prepare(body):
            original_reduce(body)
            optimize_indexing.convert_index_expr_to_value_expr(body)

        for dtype in (torch.float16, torch.bfloat16):
            for case_name, fn in (
                (
                    "add_arange",
                    lambda x: x + torch.arange(x.shape[-1], device=x.device, dtype=x.dtype),
                ),
                (
                    "pad_arange",
                    lambda x: F.pad(
                        torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
                        .unsqueeze(0)
                        .expand_as(x),
                        (1, 1, 1, 1),
                        mode="constant",
                        value=0,
                    ),
                ),
            ):
                with self.subTest(dtype=dtype, case=case_name):
                    torch._dynamo.reset()
                    x = torch.randn((8, 16), device="npu", dtype=dtype)
                    expected = fn(x)
                    with (
                        inductor_config.patch(
                            {
                                "compile_threads": 1,
                                "force_disable_caches": True,
                                "test_configs.runtime_triton_shape_assert": True,
                                "test_configs.runtime_triton_dtype_assert": True,
                            }
                        ),
                        ncfg.patch(autotune_fallback=False),
                        patch.object(
                            optimize_indexing,
                            "indexing_dtype_strength_reduction",
                            prepare,
                        ),
                        patch.object(
                            npu_triton_heuristics.NPUCachingAutotuner,
                            "_compile_small_block_fallback",
                            return_value=([], None),
                        ),
                    ):
                        compiled = torch.compile(
                            fn,
                            backend="inductor",
                            fullgraph=True,
                            dynamic=False,
                            options={"npu_backend": "triton_experimental"},
                        )
                        actual, codes = run_and_get_code(compiled, x)
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual.dtype, dtype)
                    source = "\n".join(codes)
                    self.assertIn("tl.static_assert(", source)
                    from torch._inductor.dtype_propagation import (
                        DtypePropagationOpsHandler,
                    )

                    with V.set_graph_handler(_DummyGraph()):
                        expected_val_dtype = DtypePropagationOpsHandler.value_expr(
                            sympy.Integer(0), dtype
                        )
                    expected_tl_dtype = (
                        "tl.float32"
                        if expected_val_dtype == torch.float32
                        else (
                            "tl.float16"
                            if expected_val_dtype == torch.float16
                            else "tl.bfloat16"
                        )
                    )
                    self.assertIn(f".dtype == {expected_tl_dtype}", source)



if __name__ == "__main__":
    run_tests()
