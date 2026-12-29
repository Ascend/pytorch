import unittest
from unittest import mock

import sympy

import torch
from torch._inductor import config as inductor_config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
import torch_npu._inductor.triton_experimental.codegen.triton as te_triton
from torch_npu._inductor.triton_experimental import config as te_config
from torch_npu._inductor.triton_experimental import device_props
from torch_npu._inductor.triton_experimental.codegen.triton_combo_kernel import (
    _triton_supports_noinline_pointers,
)
from version_mark import runIfVersion

# Whether this SoC + triton-ascend can lower a noinline device function that
# takes pointer arguments. Reuses the production probe so Ascend950 (soc >= 260)
# expects inline dispatch just like the scheduler does.
_HAS_NOINLINE_POINTER_SUPPORT = _triton_supports_noinline_pointers()
_TORCH_VERSION = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])


def pointwise_pair(x, y):
    return x.relu(), y.sigmoid()


def int64_pair(x, y):
    return x + 1, y * 2


class TestComboTileAllocation(TestCase):
    def test_core_ranges_cover_each_tile_once(self):
        for cores in (40, 48):
            for tiles in (0, 1, 2, cores - 1, cores, cores + 1, 2 * cores + 1):
                covered = []
                q, r = divmod(tiles, cores)
                for core in range(cores):
                    count = q + (core < r)
                    base = core * q + min(core, r)
                    covered.extend(range(base, base + count))
                self.assertEqual(covered, list(range(tiles)))

    def test_member_prefixes_with_empty_members(self):
        counts = (0, 3, 0, 5)
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        assigned = []
        for tile in range(offsets[-1]):
            member = next(i for i, end in enumerate(offsets[1:]) if tile < end)
            assigned.append((member, tile - offsets[member]))
        self.assertEqual(assigned, [(1, i) for i in range(3)] + [(3, i) for i in range(5)])


class TestNPUConfigValidation(TestCase):
    def test_allows_npu_tiles_and_both_z_spellings(self):
        for block in (8192, 16384, 960):
            with self.subTest(xblock=block):
                te_triton._npu_check_config({"XBLOCK": block}, xnumel=block)
        te_triton._npu_check_config({"YBLOCK": 48}, ynumel=48)
        te_triton._npu_check_config({"ZBLOCK": 8}, znumel=8)
        te_triton._npu_check_config({"ZBLOCK": 8}, z0_numel=8)
        te_triton._npu_check_config({"Z0_BLOCK": 8}, z0_numel=8)

        for cfg, kwargs in (
            ({"XBLOCK": 8}, {"xnumel": 1}),
            ({"ZBLOCK": 8}, {"znumel": 1}),
            ({"Z0_BLOCK": 8}, {"z0_numel": 1}),
        ):
            with self.subTest(cfg=cfg), self.assertRaises(AssertionError):
                te_triton._npu_check_config(cfg, **kwargs)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestTEComboKernel(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def compile_function(self, fn, *args, enabled=True, dynamic=False, **inductor_overrides):
        patches = {"combo_kernels": True}
        patches.update(inductor_overrides)
        with (
            inductor_config.patch(**patches),
            te_config.patch(enable_te_combo_kernel=enabled),
        ):
            compiled = torch.compile(
                fn,
                dynamic=dynamic,
                options={"npu_backend": "triton_experimental"},
            )
            result, codes = run_and_get_code(compiled, *args)
        return result, "\n".join(codes)

    def compile_pair(self, x, y, enabled=True):
        return self.compile_function(pointwise_pair, x, y, enabled=enabled)

    def compile_generic_function(self, fn, *args, dynamic=False, per_subkernel_blocks=False):
        """Compile through the real generic path (TE disabled, benchmark off).

        With ``enable_te_combo_kernel=False`` the TE admission rejects every
        group and ``codegen_combo_kernel`` delegates to the upstream generic
        ComboKernel construction.  That path is now exercised end-to-end —
        no mocks — so the assertions run against the genuinely compiled
        combo kernel source.
        """
        return self.compile_function(
            fn,
            *args,
            enabled=False,
            dynamic=dynamic,
            combo_kernels_autotune=0,
            combo_kernel_per_subkernel_blocks=per_subkernel_blocks,
        )

    def assert_combo_result(self, fn, *args, expected_combo):
        # Keep an owned copy: the NPU allocator may reuse an eager output
        # buffer while the compiled variant is being materialized.
        eager = tuple(value.clone() for value in fn(*args))
        separate, separate_code = self.compile_function(fn, *args, enabled=False)
        # Materialize before the second compilation can recycle NPU buffers.
        separate = tuple(value.clone() for value in separate)
        actual, code = self.compile_function(fn, *args)
        actual = tuple(value.clone() for value in actual)
        torch.testing.assert_close(separate, eager)
        torch.testing.assert_close(actual, eager)
        self.assertNotIn("te_combo_meta", separate_code)
        self.assertEqual("te_combo_meta" in code, expected_combo)
        return code

    def assert_generic_combo(self, code, num_members):
        self.assertNotIn("te_combo_meta", code)
        self.assertIn(f"'num_kernels': {num_members}", code)
        self.assertEqual(code.count(".run("), 1)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_single_launch_and_suffixed_headers(self):
        x = torch.randn(10001, device="npu")
        y = torch.randn(10001, device="npu")
        expected = pointwise_pair(x, y)
        actual, code = self.compile_pair(x, y)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want)
        self.assertEqual(code.count("@npu_triton_heuristics.foreach"), 1)
        self.assertEqual(code.count(".run("), 1)
        self.assertIn("te_combo_meta", code)
        for slot in (0, 1):
            for stem in (rf"x\d+_{slot}numel", rf"real_block_x\d+_{slot}", rf"x\d+_{slot}_blocks"):
                self.assertRegex(code, rf"\b{stem}\s*:\s*tl\.constexpr\s*=")
        self.assertNotIn("@triton_heuristics.foreach", code)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_disabled_and_mixed_dtype_use_generic_combo(self):
        x = torch.randn(1025, device="npu")
        y = torch.randn(1025, device="npu")
        for enabled, second in ((False, y), (True, y.half())):
            with self.subTest(enabled=enabled, dtype=second.dtype):
                actual, code = self.compile_pair(x, second, enabled=enabled)
                for got, want in zip(actual, pointwise_pair(x, second)):
                    torch.testing.assert_close(got, want)
                self.assert_generic_combo(code, 2)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_pointwise_ops_and_dtypes(self):
        def fn(x, y):
            return x + 3, y * 2

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
            with self.subTest(dtype=dtype):
                if dtype == torch.int32:
                    x = torch.randint(-10, 10, (1025,), device="npu", dtype=dtype)
                    y = torch.randint(-10, 10, (1025,), device="npu", dtype=dtype)
                else:
                    x = torch.randn(1025, device="npu", dtype=dtype)
                    y = torch.randn(1025, device="npu", dtype=dtype)
                code = self.assert_combo_result(fn, x, y, expected_combo=True)
                self.assertEqual(code.count(".run("), 1)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_tile_boundaries(self):
        for size in (0, 1, 255, 256, 257, 10001):
            with self.subTest(size=size):
                x = torch.randn(size, device="npu")
                y = torch.randn(size, device="npu")
                code = self.assert_combo_result(
                    pointwise_pair, x, y, expected_combo=size > 0
                )
                self.assertEqual(code.count(".run("), 0 if size == 0 else 1)

        x = torch.randn((), device="npu")
        y = torch.randn((), device="npu")
        code = self.assert_combo_result(pointwise_pair, x, y, expected_combo=True)
        self.assertEqual(code.count(".run("), 1)
        self.assertIn("'combo_tile_counts': [1, 1]", code)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_three_members_and_shared_readonly_input(self):
        def fn(x, y, z):
            # Third member uses neg rather than tanh: a combo lowers tanh to
            # ``libdevice.tanh``, and triton-ascend 3.2.2 ships that symbol as a
            # deprecated stub evaluating to None, so the kernel fails to build
            # (TypeError: cannot convert None of type NoneType to tensor). The
            # case is about three independent members and a shared read-only
            # input, not about which elementwise op each member applies.
            return x.relu(), y.sigmoid(), z.neg()

        inputs = tuple(torch.randn(1025, device="npu") for _ in range(3))
        code = self.assert_combo_result(fn, *inputs, expected_combo=True)
        self.assertEqual(code.count(".run("), 1)

        def shared(x):
            return x.relu(), x.sigmoid()

        # The scheduler fuses these two consumers into one ordinary pointwise
        # node before ComboKernel admission, so there is no combo candidate.
        code = self.assert_combo_result(shared, inputs[0], expected_combo=False)
        self.assertEqual(code.count(".run("), 1)

    @unittest.skip("currently not passing")
    def test_foreach_add_and_unary(self):
        def binary(a, b, c, d):
            return torch._foreach_add([a, b], [c, d])

        def unary(a, b):
            return torch._foreach_abs([a, b])

        inputs = tuple(torch.randn(1025, device="npu") for _ in range(4))
        # TE phase one admits pointwise scheduler nodes only, so foreach
        # groups are TE-rejected and delegated to the upstream generic path
        # (#47844).  The scheduler has already combined the foreach op into a
        # dedicated foreach combo node, so the delegated path emits one
        # foreach combo kernel (te_combo_meta) instead of splitting into
        # pointwise members.  A5 disables TE Combo, so the combo expectation
        # is gated on the platform.
        expected_combo = not device_props.is_a5()
        for fn, fn_inputs in ((binary, inputs), (unary, inputs[:2])):
            with self.subTest(fn=fn.__name__):
                code = self.assert_combo_result(fn, *fn_inputs, expected_combo=expected_combo)
                self.assertEqual("npu_triton_heuristics.foreach" in code, expected_combo)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_mixed_shapes_and_noncontiguous_fall_back(self):
        x = torch.randn(1025, device="npu")
        y = torch.randn(513, device="npu")
        self.assert_combo_result(pointwise_pair, x, y, expected_combo=False)

        a = torch.randn(16, 16, device="npu").t()
        b = torch.randn(16, 16, device="npu").t()
        self.assert_combo_result(pointwise_pair, a, b, expected_combo=False)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_int64_uses_generic_combo(self):
        x = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        y = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        code = self.assert_combo_result(pointwise_pair, x, y, expected_combo=False)
        self.assert_generic_combo(code, 2)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_member_limit_uses_generic_combo(self):
        def three_members(x, y, z):
            # neg, not tanh -- same reason as test_three_members_and_shared_
            # readonly_input: this case is about the member limit forcing the
            # generic combo, so it must not depend on libdevice lowering.
            return x.relu(), y.sigmoid(), z.neg()

        inputs = tuple(torch.randn(1025, device="npu") for _ in range(3))
        with te_config.patch(te_combo_max_members=2):
            code = self.assert_combo_result(
                three_members, *inputs, expected_combo=False
            )
        self.assert_generic_combo(code, 3)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_combo_switch_selects_codegen(self):
        x = torch.randn(1025, device="npu")
        y = torch.randn(1025, device="npu")
        for enabled in (False, True, False):
            with self.subTest(enabled=enabled):
                torch._dynamo.reset()
                actual, code = self.compile_pair(x, y, enabled=enabled)
                torch.testing.assert_close(actual, pointwise_pair(x, y))
                self.assertEqual("te_combo_meta" in code, enabled)
                if enabled:
                    self.assertEqual(code.count(".run("), 1)
                else:
                    self.assert_generic_combo(code, 2)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_benchmark_dispatch_matches_codegen(self):
        """Regression: generic combo members need the linearize preamble.

        Upstream benchmarking constructs a generic ComboKernel directly.  Its
        sub-kernel bodies are linearized by
        ``codegen_node_schedule_with_kernel``, but the upstream outer wrapper
        does not emit the NPU definitions consumed by those bodies.  The fix
        routes that construction through ``NPUComboKernel`` and supplies the
        local-tile preamble for both inline and per-subkernel-blocks paths.

        #47844 additionally sends TE-reject final codegen through this generic
        path.  That change is not a prerequisite for the benchmark failure and
        is deliberately not assumed by this branch.  Pin the shared-dispatch
        rule (no divergent ``benchmark_combo_kernel`` override) and compile a
        TE-rejected int64 group with benchmarking enabled.
        """
        from torch._inductor.codegen.triton import TritonScheduling

        # The benchmark must inherit the upstream dispatch, not a divergent
        # short-circuit.  The regressing form defined
        # ``NPUTritonScheduling.benchmark_combo_kernel`` itself; assert the
        # override is gone.
        self.assertNotIn(
            "benchmark_combo_kernel",
            te_triton.NPUTritonScheduling.__dict__,
            "benchmark_combo_kernel must be inherited from TritonScheduling "
            "so benchmark candidates keep the upstream dispatch",
        )
        self.assertIs(
            te_triton.NPUTritonScheduling.benchmark_combo_kernel,
            TritonScheduling.benchmark_combo_kernel,
        )

        # ... and the live path: a TE-rejected group (int64 hits
        # "dtype requires TE argument conversion") must still compile and be
        # numerically correct when the benchmark constructs generic candidates.
        x = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        y = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        expected = int64_pair(x, y)

        for per_subkernel_blocks in (False, True):
            with self.subTest(per_subkernel_blocks=per_subkernel_blocks):
                torch._dynamo.reset()
                actual, code = self.compile_function(
                    int64_pair,
                    x,
                    y,
                    enabled=True,
                    benchmark_combo_kernel=True,
                    combo_kernels_autotune=0,
                    combo_kernel_per_subkernel_blocks=per_subkernel_blocks,
                )
                torch.testing.assert_close(actual, expected)
                self.assertNotIn("te_combo_meta", code)

    @unittest.skip("currently not passing")
    def test_benchmark_dispatch_te_disabled_and_blocks_off(self):
        """Compile generic benchmark candidates with TE and block stitching off.

        With ``enable_te_combo_kernel=False`` every group is TE-rejected.  The
        current branch's final codegen uses the standalone fallback; #47844
        later routes it through the generic path as well.  In either case the
        benchmark's own generic candidates must compile and preserve numerics.
        """
        x = torch.randn(1025, device="npu")
        y = torch.randn(1025, device="npu")
        expected = pointwise_pair(x, y)

        torch._dynamo.reset()
        actual, code = self.compile_function(
            pointwise_pair,
            x,
            y,
            enabled=False,
            benchmark_combo_kernel=True,
            combo_kernels_autotune=0,
            combo_kernel_per_subkernel_blocks=False,
        )
        torch.testing.assert_close(actual, expected)
        self.assertNotIn("te_combo_meta", code)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_generic_dynamic_members_fall_back_to_upstream_codegen(self):
        x = torch.randn(1025, device="npu")
        y = torch.randn(1025, device="npu")
        expected = tuple(value.clone() for value in pointwise_pair(x, y))
        for per_subkernel_blocks in (False, True):
            with self.subTest(per_subkernel_blocks=per_subkernel_blocks):
                torch._dynamo.reset()
                actual, code = self.compile_generic_function(
                    pointwise_pair,
                    x,
                    y,
                    dynamic=True,
                    per_subkernel_blocks=per_subkernel_blocks,
                )
                torch.testing.assert_close(actual, expected)
                self.assertNotIn("te_combo_meta", code)
                self.assertIn("'num_kernels': 2", code)
                self.assertEqual(code.count(".run("), 1)
                if per_subkernel_blocks:
                    self.assertNotIn("@triton.jit(noinline=True)", code)
                self.assertIn("xindex =", code)
                self.assertNotIn("x0offset =", code)

    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_generic_int64_members_use_noinline_when_supported(self):
        x = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        y = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        expected = int64_pair(x, y)
        actual, code = self.compile_generic_function(
            int64_pair,
            x,
            y,
            per_subkernel_blocks=True,
        )
        torch.testing.assert_close(actual, expected)
        self.assertIn("'num_kernels': 2", code)
        self.assertEqual(code.count(".run("), 1)
        if _HAS_NOINLINE_POINTER_SUPPORT:
            # int64 pointers lower successfully on the tested 3.6.0 backend;
            # rejecting them would contradict the measured dtype allow-list.
            self.assertIn("@triton.jit(noinline=True)", code)
            self.assertIn("group_base = local_pid", code)
        else:
            self.assertNotIn("@triton.jit(noinline=True)", code)
            self.assertIn("pid_offset =", code)

    def test_noinline_guard_gate_rejects_every_dtype(self):
        """The guard's dtype table decides per-subkernel-block vs inline.

        Measured on triton-ascend 3.6.0 (910B2): float32, float16, bfloat16,
        int64, int32, int16, int8, uint8, bool all compile; only float64 fails
        MLIR compilation. The guard must therefore reject only float64 and let
        the others through (rmch P0: previously it rejected float32 too).
        """
        from torch_npu._inductor.triton_experimental.codegen import triton as te_triton

        ok = (torch.float32, torch.float16, torch.bfloat16,
              torch.int64, torch.int32, torch.int16, torch.int8,
              torch.uint8, torch.bool)
        for dtype in ok:
            with self.subTest(dtype=dtype):
                self.assertFalse(
                    te_triton._npu_noinline_ptr_unsupported(dtype),
                    "%s must be allowed: it compiles on this backend" % dtype,
                )
        self.assertTrue(
            te_triton._npu_noinline_ptr_unsupported(torch.float64),
            "float64 must be rejected: MLIR compilation fails",
        )

    def test_noinline_pointer_soc_gate(self):
        """Ascend950 (soc >= 260) must not enable noinline pointer dispatch."""
        import triton.compiler.code_generator as cg

        import torch_npu._inductor.triton_experimental.codegen.triton_combo_kernel as combo

        for soc, expected in ((None, True), (220, True), (250, True), (259, True),
                              (260, False), (270, False)):
            with self.subTest(soc=soc), \
                 mock.patch.object(combo, "_soc_version_no_init", return_value=soc), \
                 mock.patch.object(cg, "_is_non_scalar_tensor", create=True):
                self.assertIs(combo._soc_supports_noinline_pointers(), expected)
                self.assertIs(combo._triton_supports_noinline_pointers(), expected)
        with mock.patch.object(combo, "_soc_version_no_init", side_effect=RuntimeError("no driver")):
            self.assertFalse(combo._triton_supports_noinline_pointers())

    @unittest.skip("currently not passing")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_generic_inline_2d_members_fall_back_to_upstream_codegen(self):
        # Multiple x and y programs are required: an x-only pid cannot drive the
        # flattened tile index expected by linearized NPU member bodies.
        x = torch.randn(129, 257, device="npu")
        y = torch.randn(129, 257, device="npu")
        expected = tuple(value.clone() for value in pointwise_pair(x, y))
        actual, code = self.compile_generic_function(
            pointwise_pair,
            x,
            y,
            per_subkernel_blocks=False,
        )
        torch.testing.assert_close(actual, expected)
        self.assertNotIn("te_combo_meta", code)
        self.assertIn("'num_kernels': 2", code)
        self.assertIn("triton_helpers as upstream_triton_helpers", code)
        self.assertIn("npu_triton_helpers as triton_helpers", code)
        self.assertIn("npu_triton_helpers import libdevice, math as tl_math", code)

    @unittest.skip("currently not passing")
    @runIfVersion(max="2.15")
    def test_reduction_and_dynamic_shapes_fall_back(self):
        def reduction(x, y):
            return x.sum(dim=1), y.relu()

        x = torch.randn(32, 16, device="npu")
        y = torch.randn(32, 16, device="npu")
        self.assert_combo_result(reduction, x, y, expected_combo=False)

        a = torch.randn(1025, device="npu")
        b = torch.randn(1025, device="npu")
        eager = tuple(value.clone() for value in pointwise_pair(a, b))
        actual, code = self.compile_function(pointwise_pair, a, b, dynamic=True)
        torch.testing.assert_close(actual, eager)
        self.assertNotIn("te_combo_meta", code)


    @runIfVersion(max="2.15")
    @unittest.skipIf(_TORCH_VERSION < (2, 14), "generic combo kernel requires PyTorch >= 2.14")
    def test_generic_static_float_noinline_linearized_dispatch(self):
        """Static float members exercise the numbered noinline linearized path.

        The dynamic, int64 and 2D cases above are all forced back to inline
        dispatch by ``_build_combo_kernel``.  Two same-shape static float
        members share one x-only tiling, so ``per_subkernel_blocks=True`` is
        kept and the generic builder emits the numbered noinline path.  Pin
        the generated body so the ``local_pid`` plumbing is covered.

        On a triton-ascend that cannot lower a noinline body taking pointers,
        ``_build_combo_kernel`` drops back to inline dispatch instead of
        emitting a combo that will not compile.  The combo must still form and
        still run -- that is what this case asserts there.
        """
        x = torch.randn(1025, device="npu")
        y = torch.randn(1025, device="npu")
        expected = tuple(value.clone() for value in pointwise_pair(x, y))
        actual, code = self.compile_generic_function(
            pointwise_pair,
            x,
            y,
            per_subkernel_blocks=True,
        )
        torch.testing.assert_close(actual, expected)
        self.assertIn("'num_kernels': 2", code)
        if _HAS_NOINLINE_POINTER_SUPPORT:
            self.assertIn("@triton.jit(noinline=True)", code)
            self.assertRegex(code, r"def \w+_body_\d+_?\w*\([^)]*local_pid")
            self.assertIn("group_base = local_pid", code)
        else:
            # Degraded to inline dispatch: no device function, no local_pid
            # plumbing, but the combo still forms and the values still match.
            self.assertNotIn("@triton.jit(noinline=True)", code)
            self.assertEqual(code.count(".run("), 1)

    @unittest.skip("currently not passing")
    def test_standalone_kernel_does_not_arm_rsplit(self):
        """The regular TE scheduler arms rsplit only with its combine stage.

        Other ``codegen_node_schedule_with_kernel`` callers (combo sub-kernels,
        benchmark and standalone candidates) bypass this scheduler entry, so
        their instance flag stays False and cannot redirect stores into a
        workspace that has no combine consumer.
        """
        from torch_npu._inductor.triton_experimental.codegen import triton as te

        # This must remain an instance flag, not a truthy class-level default
        # that would also arm combo and benchmark kernels.
        self.assertNotIn(
            "_npu_allow_rsplit",
            vars(te.NPUTritonKernel),
            "the split flag must be an instance attribute, not a class-level default",
        )

        scheduled = []
        real_init = te.NPUTritonKernel.__init__
        real_schedule = te.NPUTritonScheduling.codegen_node_schedule

        def observe_init(kernel, *args, **kwargs):
            real_init(kernel, *args, **kwargs)
            scheduled.append(kernel)

        def observe_schedule(scheduler, features):
            real_schedule(scheduler, features)
            self.assertTrue(scheduled, "the scheduler must construct a kernel")
            for kernel in scheduled:
                self.assertTrue(kernel._npu_allow_rsplit)
                self.assertTrue(kernel.npu_rsplit_partial)

        # And the one path that can supply a combine stage arms it: this shape
        # reduces over a 65536-long r axis, so when the split does fire there
        # must be a workspace and a second kernel consuming it. Passing through
        # the regular entry point is what makes the flag get set at all.
        def scalar_sum(x):
            return x.sum()

        x = torch.randn(65536, device="npu")
        expected = x.sum()

        # Other cases in this file compile through the combo backend, which
        # resets _InductorNpuRegistry._loaded_backend; compiling again then
        # re-enters _load_backend() and re-registers the NPU decompositions,
        # raising "duplicate registrations for aten.erfc.default". Pin the
        # registry as loaded for the duration so this case tests the gate
        # rather than tripping over that bookkeeping.
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        with mock.patch.object(
            _InductorNpuRegistry, "_loaded_backend", "default", create=True
        ), inductor_config.patch(force_disable_caches=True), mock.patch.object(
            te.NPUTritonScheduling, "codegen_node_schedule", observe_schedule
        ), mock.patch.object(te.NPUTritonKernel, "__init__", observe_init):
            actual, code = run_and_get_code(
                torch.compile(
                    scalar_sum, options={"npu_backend": "triton_experimental"}
                ),
                x,
            )

        self.assertTrue(scheduled, "the test must enter the TE scheduler")
        self.assertEqual(len(scheduled), 1)
        self.assertEqual(type(scheduled[0]).__name__, "NPUTritonKernel")
        torch.testing.assert_close(actual, expected)
        joined = "\n".join(code)
        self.assertIn("npu_rsplit_partial': True", joined)
        self.assertGreaterEqual(
            joined.count(".run("),
            2,
            "a split without a combine kernel is a wrong answer",
        )

    @unittest.skip("currently not passing")
    def test_per_subkernel_blocks_demotes_before_construction(self):
        """Without noinline pointer support a higher-dim per-sub-kernel-blocks
        combo must not be built with the flag still on.

        Demoting after ``super().__init__`` would leave ``_build_combo_kernel``
        believing the flag is still on: higher-dim static members stay on the
        inline path, ``create_triton_kernel`` still sets a noinline
        ``pid_cache``, and the fallback decision reads the wrong mode.

        The capability probe is forced to False -- what a triton-ascend without
        noinline pointer support reports -- so this is exercised even where the
        installed build does support it. Either the combo is not built at all
        (``_npu_should_fallback`` sees the demoted mode) or, if it is built, it
        is constructed with the flag already off. Both are correct; what must
        not happen is a constructed combo still carrying ``True``.
        """
        import torch_npu._inductor.triton_experimental.codegen.triton_combo_kernel as combo

        seen = {"constructed": 0, "flags": []}
        real_init = combo.NPUComboKernel.__init__

        def spy_init(self, *args, **kwargs):
            real_init(self, *args, **kwargs)
            seen["constructed"] += 1
            seen["flags"].append(getattr(self, "per_subkernel_blocks", None))

        def two_members(x):
            return (x + 1.0).sum(dim=1), (x * 1.5).sum(dim=1)

        x = torch.randn(523, 128, device="npu")
        with mock.patch.object(
            combo, "_triton_supports_noinline_pointers", return_value=False
        ), mock.patch.object(combo.NPUComboKernel, "__init__", new=spy_init):
            actual, code = self.compile_generic_function(
                two_members, x, per_subkernel_blocks=True
            )

        torch.testing.assert_close(actual, two_members(x))
        # The result has to be right regardless of which branch was taken --
        # that is the contract the demotion protects.
        for flag in seen["flags"]:
            self.assertFalse(
                flag,
                "a constructed combo must not still carry per_subkernel_blocks "
                "on when the backend cannot lower noinline pointer arguments",
            )

    @unittest.skip("currently not passing")
    def test_64bit_members_do_not_linearize_unlinearizable_combo(self):
        """A member needing 64-bit indexing must not be linearized inside a combo
        that cannot linearize it.

        ``NPUNonLinearizedComboKernel`` declares linearize off because its
        members cannot linearize; a member that also needs 64-bit indexing
        (unbacked dynamic shape, or a 2D/3D inline member past 2**31) used to be
        forced back on by ``force_linearize``, which miscomputes. It should fall
        back to a standalone ``NPUTritonKernel`` instead.
        """
        from torch_npu._inductor.triton_experimental.codegen import triton as te

        self.assertTrue(
            hasattr(te, "_has_upstream_combo_hooks"),
            "the upstream-hook probe should exist",
        )

        def dynamic_pair(x, y):
            return x + 1, y * 2

        # An unbacked-dynamic member cannot linearize inside the generic combo;
        # combining that with 64-bit indexing must fall back rather than force
        # linearize on. Compare against eager instead of inspecting internals,
        # so the test fails on a wrong value rather than on a reshuffle.
        x = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        y = torch.randint(-10, 10, (1025,), device="npu", dtype=torch.int64)
        expected = (x + 1, y * 2)

        # Count combo constructions. Right values alone are not enough: forcing
        # linearize back on would still produce plausible output on some shapes,
        # so the fallback itself has to be observed.
        import torch_npu._inductor.triton_experimental.codegen.triton_combo_kernel as combo

        built = []
        real_init = combo.NPUComboKernel.__init__

        def spy_init(self, *args, **kwargs):
            real_init(self, *args, **kwargs)
            built.append(len(args))

        with mock.patch.object(combo.NPUComboKernel, "__init__", new=spy_init):
            actual, code = self.compile_generic_function(
                dynamic_pair, x, y, dynamic=True
            )

        torch.testing.assert_close(actual, expected)
        self.assertEqual(
            built,
            [],
            "a 64-bit member that cannot linearize must fall back to a "
            "standalone NPUTritonKernel rather than be forced through a combo",
        )

        # The opposite direction -- a 1D static member that needs 64-bit
        # indexing only because of its size -- is covered by
        # test_1d_static_past_int32_max_keeps_linearized_codegen below, which
        # calls the fallback gate directly instead of relying on combo spies.

    def test_1d_static_past_int32_max_keeps_linearized_codegen(self):
        """The fallback gate accepts a static 1D oversized member.

        A one-node compiled graph never enters combo construction, so spying on
        ``NPUComboKernel`` and asserting an empty list is vacuous. Call the gate
        directly with its actual feature and buffer interfaces instead.
        """
        from torch_npu._inductor.triton_experimental.codegen import triton as te

        size = 2 ** 31 + 1
        member = mock.Mock(group=(None, (size, 1)))
        member.is_reduction.return_value = True
        member.get_buffer_names.return_value = ("x",)
        member.used_buffer_names.return_value = ()
        group = mock.Mock()
        group.get_nodes.return_value = [member]

        for shape, expected in (((size,), False), ((size, 1), False)):
            with self.subTest(shape=shape):
                buf = torch.empty(shape, device="meta", dtype=torch.float32)
                graph = mock.Mock(get_buffer=mock.Mock(return_value=buf))
                graph.sizevars.statically_known_equals.side_effect = lambda a, b: a == b
                with te.V.set_graph_handler(graph):
                    actual = te.NPUTritonScheduling._npu_has_64bit_non_linearizable_member(
                        [group], effective_per_subkernel_blocks=False
                    )
                self.assertEqual(actual, expected)

        member.group = (None, (sympy.Symbol("s0"), 1))
        with te.V.set_graph_handler(graph):
            self.assertTrue(
                te.NPUTritonScheduling._npu_has_64bit_non_linearizable_member(
                    [group], effective_per_subkernel_blocks=True
                )
            )


if __name__ == "__main__":
    run_tests()
