import sympy
import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests
from unittest import mock, skipUnless

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.kernel import bmm as bmm_kernel
from torch_npu._inductor.kernel.mm_common import (
    ACCUM_BYTES,
    DEFAULT_ELEM_BYTES,
    L0C_BUFFERING_KEY,
    L0C_BYTES,
    L0C_DOUBLE_BUFFERED,
    L0C_DOUBLE_BUFFERED_BYTES,
    L0C_SINGLE_BUFFERED,
    L1_BUFFER_COPIES,
    MMAD_K_FRACTAL,
    MMAD_M_FRACTAL,
    get_num_cube_cores,
    use_shared_bmm,
)

from testutils import TestUtils


requires_ascend950 = skipUnless(npu_config.is_ascend950, "shared BMM template tests require Ascend950")


def _cdiv(a, b):
    return (a + b - 1) // b


def _call_grid(grid_fn, *args, **kwargs):
    """Grid functions are wrapped by SymbolicGridFn; unwrap when needed."""
    return getattr(grid_fn, "fn", grid_fn)(*args, **kwargs)


class _FakeNode:
    """Minimal stand-in for an IR node: the dispatch gates read size only."""

    def __init__(self, size, stride=None):
        self._size = tuple(size)
        self._stride = tuple(stride if stride else size)

    def get_size(self):
        return self._size

    def get_stride(self):
        return self._stride


class _FakeLayout:
    def __init__(self, size, stride):
        self.size = tuple(size)
        self.stride = tuple(stride)


class TestNpuBmmKernelHelpers(TestUtils):
    """Assert the tiling generators directly; they need no device."""

    def test_capacity_split_and_wave_helpers(self):
        for dtype, expected in [(torch.float32, 4), (torch.float16, 2), (torch.bfloat16, 2),
                                (torch.int8, 1), (torch.float64, 8)]:
            self.assertEqual(bmm_kernel._elem_bytes(dtype), expected)
        self.assertEqual(bmm_kernel._elem_bytes(None), DEFAULT_ELEM_BYTES)
        self.assertEqual(bmm_kernel._l0c_buffering(1), L0C_DOUBLE_BUFFERED)
        self.assertEqual(bmm_kernel._l0c_buffering(L0C_DOUBLE_BUFFERED_BYTES), L0C_DOUBLE_BUFFERED)
        self.assertEqual(bmm_kernel._l0c_buffering(L0C_DOUBLE_BUFFERED_BYTES + 1), L0C_SINGLE_BUFFERED)
        self.assertEqual(bmm_kernel._l0c_buffering(L0C_BYTES), L0C_SINGLE_BUFFERED)

        for n_groups in (1, 2, 8, 27, 28, 29, 30, 56, 100, 1024):
            programs, per_program, ragged = bmm_kernel._split_groups(n_groups)
            self.assertTrue(1 <= programs <= min(n_groups, get_num_cube_cores()))
            self.assertEqual(per_program, _cdiv(n_groups, programs))
            if ragged:
                self.assertEqual(programs, min(n_groups, get_num_cube_cores()))
            else:
                self.assertEqual(n_groups % programs, 0)

        self.assertAlmostEqual(bmm_kernel._wave_use(get_num_cube_cores()), 1.0)
        self.assertAlmostEqual(bmm_kernel._wave_use(2 * get_num_cube_cores()), 1.0)
        self.assertAlmostEqual(bmm_kernel._wave_use(1), 1.0 / get_num_cube_cores())
        self.assertEqual(bmm_kernel._window(1), 1)
        self.assertEqual(bmm_kernel._window(1024), round(get_num_cube_cores() ** 0.5))
        for m_tiles in (2, 5, 7, 64):
            self.assertTrue(1 <= bmm_kernel._window(m_tiles) <= m_tiles)

    def test_tiling_helpers(self):
        # A 64x64 fp16 tile stages the whole of K=256 in one turn.
        self.assertEqual(bmm_kernel._k_step(64, 64, 256, 2), 256)
        self.assertEqual(bmm_kernel._k_step(64, 64, 100, 2) % MMAD_K_FRACTAL, 0)
        # An extent too large for L0A can stage nothing at all.
        self.assertEqual(bmm_kernel._k_step(1 << 16, 64, 256, 4), 0)
        self.assertEqual(bmm_kernel._k_steps(64, 64, 256, 2), [256])
        self.assertEqual(bmm_kernel._k_steps(1 << 16, 64, 256, 4), [])
        steps = bmm_kernel._k_steps(64, 64, 1024, 2)
        self.assertLessEqual(len(steps), 3)
        self.assertEqual(steps[-1], 512)
        self.assertTrue(all(s % MMAD_K_FRACTAL == 0 and s <= 1024 for s in steps))

        tilings = bmm_kernel._derived_tilings(1024, 1024, 1024, 2)
        self.assertTrue(tilings)
        self.assertLessEqual(len(tilings), 8)
        for block_m, block_n in tilings:
            self.assertEqual(block_m % MMAD_M_FRACTAL, 0)
            self.assertEqual(block_n % MMAD_M_FRACTAL, 0)
            self.assertLessEqual(block_m * block_n * ACCUM_BYTES, L0C_BYTES)
        self.assertTrue(bmm_kernel._wants_single_buffered_tile(256, 256))
        self.assertFalse(bmm_kernel._wants_single_buffered_tile(255, 512))

        for extent in (100, 513, 1024, 4096):
            widths = bmm_kernel._low_waste_widths(extent, 64)
            self.assertTrue(widths)
            for width in widths:
                self.assertEqual(width % MMAD_M_FRACTAL, 0)
                self.assertTrue(16 <= width <= 512)
        for batch, m_tiles, n, block_n in [(1, 1, 100, 64), (1, 2, 512, 256),
                                           (4, 4, 4096, 256), (8, 1, 30, 64)]:
            width = bmm_kernel._rebalanced_n(batch, m_tiles, n, block_n)
            self.assertEqual(width % MMAD_K_FRACTAL, 0)
            self.assertTrue(16 <= width <= block_n)

        # The wide single buffered tile is only offered when it can be filled.
        self.assertIn((256, 256), bmm_kernel._tile_shapes(1024, 1024, 1024, 2))
        self.assertNotIn((256, 256), bmm_kernel._tile_shapes(64, 64, 64, 2))
        self.assertEqual(bmm_kernel._merged_group(1, 1), 16)
        self.assertEqual(bmm_kernel._merged_group(8, 8), 2)
        # An output already one fractal wide gains nothing from folding.
        self.assertEqual(bmm_kernel._merged_group(16, 16), 0)

    def test_config_generators(self):
        m, n, k = 128, 256, 256
        configs = bmm_kernel._get_npu_bmm_configs(m, n, k, elem_bytes=2, batch=4, dtype=None)
        self.assertTrue(configs)
        for cfg in configs:
            self.assertIn(cfg["GROUP_M"], (1, 8))
            self.assertIn(cfg["L1_COPIES"], (0, L1_BUFFER_COPIES))
            self.assertEqual(cfg["EVEN_K"], k % cfg["BLOCK_K"] == 0)
            self.assertEqual(cfg["K_MAIN"], (k // cfg["BLOCK_K"]) * cfg["BLOCK_K"])
            for axis, extent in (("M", m), ("N", n)):
                block = cfg[f"BLOCK_{axis}"]
                rem = extent % block != 0
                self.assertEqual(cfg[f"SHIFT_{axis}"], rem and extent >= block)
                self.assertEqual(cfg[f"MASK_{axis}"], rem and extent < block)
        # Dynamic shapes have no tiling to offer.
        s = sympy.Symbol("s0", integer=True, positive=True)
        self.assertEqual(bmm_kernel._get_npu_bmm_configs(128, 256, s), [])

        batch, m, n, k = 4, 128, 256, 256
        configs = bmm_kernel._get_npu_bmm_tile_configs(batch, m, n, k, elem_bytes=2, dtype=None)
        self.assertTrue(configs)
        for cfg in configs:
            self.assertEqual(cfg["M_TILES"], _cdiv(m, cfg["BLOCK_M"]))
            self.assertEqual(cfg["N_TILES"], _cdiv(n, cfg["BLOCK_N"]))
            self.assertEqual(cfg["TOTAL_TILES"], batch * cfg["M_TILES"] * cfg["N_TILES"])
            self.assertEqual(cfg["WINDOW"], bmm_kernel._window(cfg["M_TILES"]))
        self.assertEqual(bmm_kernel._get_npu_bmm_tile_configs(0, m, n, k, elem_bytes=2), [])

    @mock.patch.object(bmm_kernel, "get_num_cube_cores", lambda: 28)
    def test_cyclic_bmm_group_coverage(self):
        make_cyclic = bmm_kernel._cyclic_bmm_config
        base = dict(BLOCK_Q=4, BLOCK_M=128, BLOCK_N=64, TOTAL_GROUPS=256,
                    M_TILES=1, N_TILES=1, MASKED_M=False, MASKED_N=False, SHIFT_Q=False)
        original = base.copy()
        for groups in (29, 55, 57, base["TOTAL_GROUPS"]):
            with self.subTest(groups=groups):
                cfg = make_cyclic(dict(base, TOTAL_GROUPS=groups))
                programs, waves = cfg["N_GROUP"], cfg["GROUPS_PER_PROGRAM"]
                self.assertEqual(programs, 28)
                self.assertTrue(cfg["CYCLIC_GROUPS"])
                # Check that the last wave has neither holes nor duplicate writers.
                visited = [wave * programs + pid for wave in range(waves) for pid in range(programs)
                           if wave < groups // programs or pid < groups % programs]
                self.assertEqual(visited, list(range(groups)))
        cyclic = make_cyclic(base)
        self.assertEqual((cyclic["FUSED_BLOCK_M"], cyclic["FUSED_BLOCK_N"]),
                         (base["BLOCK_M"], base["BLOCK_N"] // 2))
        self.assertEqual(base, original)

        for changes in (dict(TOTAL_GROUPS=28), dict(TOTAL_GROUPS=56), dict(SHIFT_Q=True),
                        dict(MASKED_M=True), dict(MASKED_N=True), dict(M_TILES=2), dict(N_TILES=2),
                        dict(BLOCK_N=48)):
            with self.subTest(changes=changes):
                self.assertIsNone(make_cyclic(dict(base, **changes)))
        max_groups = (2**31 - 1) // base["BLOCK_Q"]
        self.assertIsNotNone(make_cyclic(dict(base, TOTAL_GROUPS=max_groups)))
        self.assertIsNone(make_cyclic(dict(base, TOTAL_GROUPS=max_groups + 1)))

    def test_bmm_l2_bypass_requires_full_output_and_aligned_rows(self):
        streams = bmm_kernel._bmm_streams_past_l2
        capacity = 128 * 1024**2
        self.assertTrue(streams(2048, 256, 128, 64, 2, capacity))
        # Both inputs plus C exceed L2 even at the smaller batch.
        self.assertFalse(streams(2046, 256, 128, 64, 2, capacity))
        self.assertFalse(streams(2048, 256, 128, 64, 2, capacity + 1))
        for n, k, l2_bytes in ((129, 64, capacity), (128, 65, capacity), (128, 64, 0)):
            with self.subTest(n=n, k=k, l2_bytes=l2_bytes):
                self.assertFalse(streams(2048, 256, n, k, 2, l2_bytes))

    def test_specialised_config_generators(self):
        # Batches folded into the N direction of one mmad.
        batch, m, n, k = 1024, 8, 8, 64
        configs = bmm_kernel._get_npu_bmm_merged_configs(batch, m, n, k, 2)
        self.assertEqual(len(configs), 1)
        cfg = configs[0]
        self.assertEqual(cfg["TOTAL_GROUPS"], _cdiv(batch, cfg["G"]))
        self.assertTrue(1 <= cfg["PROGRAMS"] <= get_num_cube_cores())
        self.assertEqual(cfg["GROUPS_PER_PROGRAM"], _cdiv(cfg["TOTAL_GROUPS"], cfg["PROGRAMS"]))
        self.assertEqual(cfg["SHIFT_Q"], batch % cfg["G"] != 0)
        self.assertEqual(cfg["ROWS"] % MMAD_M_FRACTAL, 0)
        self.assertEqual(cfg["COLS"] % MMAD_K_FRACTAL, 0)

        # Batches folded into the M direction of one mmad.
        batch, m, n, k = 1024, 16, 16, 64
        configs = bmm_kernel._get_npu_bmm_batched_configs(batch, m, n, k, 2)
        self.assertEqual(len(configs), 1)
        cfg = configs[0]
        self.assertGreaterEqual(cfg["BLOCK_Q"], 2)
        self.assertEqual(cfg["TOTAL_GROUPS"], _cdiv(batch, cfg["BLOCK_Q"]))
        self.assertTrue(1 <= cfg["N_GROUP"] <= get_num_cube_cores())
        self.assertEqual(cfg["GROUPS_PER_PROGRAM"], _cdiv(cfg["TOTAL_GROUPS"], cfg["N_GROUP"]))
        self.assertEqual(cfg["MASKED_M"], cfg["M_TILES"] * cfg["BLOCK_M"] != m)
        self.assertEqual(cfg["MASKED_N"], cfg["N_TILES"] * cfg["BLOCK_N"] != n)
        self.assertEqual(cfg["SHIFT_Q"], batch % cfg["BLOCK_Q"] != 0)
        self.assertEqual(cfg["L1_COPIES"], L1_BUFFER_COPIES)
        self.assertIn(L0C_BUFFERING_KEY, cfg)

        # Too few batches, an unaligned K, a fractal-sized output, an N of one,
        # an L1 overflow and a one-batch group are all declined.
        for shape in [(64, 8, 8, 64), (1024, 8, 8, 63), (1024, 16, 8, 64), (1024, 8, 1, 64)]:
            self.assertEqual(bmm_kernel._get_npu_bmm_merged_configs(*shape, 2), [])
        for shape in [(1, 16, 16, 64), (1024, 16, 16, 63), (1024, 1024, 16, 1024), (100, 16, 16, 64)]:
            self.assertEqual(bmm_kernel._get_npu_bmm_batched_configs(*shape, 2), [])

    def test_dispatch_helpers(self):
        # A batch stride of zero is one matrix broadcast across the batch.
        for size, stride, expected in [((4, 8, 16), (128, 16, 1), True),
                                       ((4, 8, 16), (0, 16, 1), False),
                                       ((8, 16), (16, 1), False)]:
            self.assertEqual(bmm_kernel._carries_batch(_FakeNode(size, stride)), expected)

        s = sympy.Symbol("s0", integer=True, positive=True)
        for size1, size2, expected in [((4, 8, 16), (4, 16, 32), False),
                                       ((4, 1, 16), (4, 16, 32), True),
                                       ((4, 8, 1), (4, 1, 32), True),
                                       ((4, 8, 16), (4, 16, 1), True),
                                       ((4, s, 16), (4, 16, 32), False),
                                       ((8, 16), (16, 32), False)]:
            self.assertEqual(bmm_kernel._degenerate_axis(_FakeNode(size1), _FakeNode(size2)), expected)

        # One tile over the output: only splitting K can feed the cores.
        self.assertTrue(bmm_kernel._only_k_split_fills_cores(1, 256, 128, 8192))
        self.assertFalse(bmm_kernel._only_k_split_fills_cores(1, 256, 128, 8191))
        self.assertFalse(bmm_kernel._only_k_split_fills_cores(get_num_cube_cores(), 256, 128, 8192))
        self.assertTrue(bmm_kernel._only_k_split_fills_cores(2, 384, 128, 9000))

        mat1 = _FakeNode((4, 8, 16), (128, 16, 1))
        mat2 = _FakeNode((4, 16, 32), (512, 32, 1))
        layout = _FakeLayout((4, 8, 32), (256, 32, 1))
        zero = _FakeNode((4, 16, 32), (0, 32, 1))
        other = _FakeNode((4, 16, 32), (600, 32, 1))
        self.assertTrue(bmm_kernel.is_batch_stride_largest_or_zero(mat1, mat2, layout))
        # A batch stride of zero is allowed, any other stride is not.
        self.assertTrue(bmm_kernel.is_batch_stride_largest_or_zero(mat1, zero, layout))
        self.assertFalse(bmm_kernel.is_batch_stride_largest_or_zero(mat1, other, layout))

    def test_grids(self):
        meta = {"BLOCK_M": 32, "BLOCK_N": 32}
        for args, expected in [((4, 64, 64), (16, 1, 1)), ((2, 65, 33), (2 * 3 * 2, 1, 1))]:
            self.assertEqual(_call_grid(bmm_kernel.npu_bmm_grid, *args, meta, cdiv=_cdiv), expected)
        for grid_fn, meta in [(bmm_kernel.npu_bmm_tile_grid, {"TOTAL_TILES": 37}),
                              (bmm_kernel.npu_bmm_merged_grid, {"PROGRAMS": 28}),
                              (bmm_kernel.npu_bmm_batched_grid, {"N_GROUP": 7})]:
            expected = next(iter(meta.values()))
            self.assertEqual(_call_grid(grid_fn, 4, 64, 64, meta, cdiv=_cdiv), (expected, 1, 1))


class TestSharedBmm(TestUtils):
    def test_shared_bmm_bounds(self):
        with mock.patch("torch_npu._inductor.kernel.mm_common.get_num_cube_cores", return_value=28):
            self.assertFalse(use_shared_bmm(63, 1, 256, bool))
            self.assertTrue(use_shared_bmm(64, 1, 256, bool))
            self.assertFalse(use_shared_bmm(127, 32, 64, bool))
            self.assertTrue(use_shared_bmm(128, 32, 64, bool))
            self.assertFalse(use_shared_bmm(64, 1, 16, bool))

    def _check(self, fn, a, b, route="tl.dot("):
        torch._dynamo.reset()
        expected = fn(a, b)

        def select_shared(name, choices, inputs, layout, **kwargs):
            # Exercise the shared DSL independently of benchmark noise, but
            # check that all enabled implementations enter the same selector.
            self.assertEqual(name, "bmm")
            self.assertEqual(tuple(layout.size), tuple(expected.shape))
            self.assertTrue(any("npu_triton_bmm" in c.name for c in choices))
            if "ATEN" in config.max_autotune_gemm_backends:
                self.assertTrue(any(c.name in ("bmm", "bmm_dtype") for c in choices))
            shared = []
            for side, operand in zip(("a", "b"), inputs):
                candidates = [c for c in choices if f"npu_bmm_shared_{side}" in c.name]
                if operand.get_stride()[0] == 0:
                    self.assertGreaterEqual(len({c.description for c in candidates}), 2)
                    shared.extend(candidates)
                else:
                    self.assertFalse(candidates)
            self.assertTrue(shared)
            return shared[0].output_node(), None

        selector = select_shared if route == "tl.dot(" else bmm_kernel.autotune_select_algorithm
        with mock.patch.object(bmm_kernel, "autotune_select_algorithm", selector):
            actual, sources = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=False), a, b
            )
        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-3)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.stride(), expected.stride())
        code = "\n".join(sources)
        self.assertIn(route, code)
        self.assertNotIn("extern_kernels.mm", code)
        if route in ("tl.sum(", "triton_poi_"):
            self.assertNotIn("extern_kernels.bmm", code)
            self.assertNotIn("tl.dot(", code)
        if route != "tl.sum(":
            self.assertNotIn("tl.sum(", code)
        if route == "tl.dot(":
            self.assertIn("BLOCK_Q", code)
            self.assertNotIn("rm % M", code)
            self.assertNotIn("rn % N", code)
            self.assertNotIn("tl.minimum(rq", code)
            self.assertIn("tl.dot(a, b, acc=acc", code)
            self.assertNotIn("extern_kernels.bmm", code)
            if a.stride(0) == 0 and b.size(2) == 1:
                self.assertIn("b = tl.reshape(b, (BLOCK_Q, BLOCK_K))", code)
                self.assertIn("b = tl.trans(b)", code)
                self.assertNotIn("tl.permute(b,", code)
                if actual.dtype in (torch.float16, torch.bfloat16):
                    self.assertLess(code.index("acc = acc.to(OUT_DTYPE)"), code.index("acc = tl.reshape("))
        return actual

    @staticmethod
    def _input(*size):
        return torch.randn(size, device="npu", dtype=torch.float16) * 0.05

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="ATEN,TRITON", force_disable_caches=True)
    def test_shared_views_use_dot(self):
        def computed_weight(x, w):
            return torch.bmm(x, (w + 0.25).expand(x.size(0), -1, -1))

        # Dense, offset and transposed views must offer shared candidates.
        w = self._input(32, 48)
        self._check(torch.bmm, self._input(514, 1, 32)[1:], w.expand(513, -1, -1))
        self._check(torch.bmm, self._input(513, 3, 32), self._input(48, 32).t().expand(513, -1, -1))
        self._check(computed_weight, self._input(513, 1, 32), w)
        self._check(torch.bmm, w.t().expand(63, -1, -1), self._input(63, 32, 1), "tl.sum(")
        self._check(torch.bmm, w.t().expand(513, -1, -1), self._input(513, 32, 1))
        self._check(torch.bmm, self._input(5, 32).expand(513, -1, -1), w.expand(513, -1, -1))

    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="ATEN,TRITON", force_disable_caches=True)
    def test_unprofitable_shared_bmm_preserves_decomposition(self):
        # Enough output for Cube, but batch is small relative to the packed
        # axis. Transposing the product also swaps the two sharing directions.
        a = self._input(1, 1, 64).expand(64, -1, -1)
        b = self._input(64, 64, 256)
        self._check(torch.bmm, a, b, "tl.sum(")
        self._check(torch.bmm, b.transpose(1, 2), a.transpose(1, 2), "tl.sum(")

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="TRITON", force_disable_caches=True)
    def test_shared_affine_loads_and_epilogue(self):
        def projection(a, b):
            return torch.relu(torch.bmm(a, b) + b[:, :1, :])

        w = self._input(64, 128)
        x = self._input(513, 8, 128)
        self._check(projection, w.expand(513, -1, -1), self._input(513, 128, 1))
        self._check(projection, w.expand(513, -1, -1), x.transpose(1, 2))
        self._check(torch.bmm, x, w.t().expand(513, -1, -1))

    @config.patch(coordinate_descent_tuning=True, force_disable_caches=True)
    def test_shared_bmm_requires_triton_autotune(self):
        x = self._input(513, 1, 32)
        w = self._input(32, 48).expand(513, -1, -1)

        def fp32(a, b):
            return torch.bmm(a, b, out_dtype=torch.float32)

        # Both shapes qualify for shared tiles. With either gate off, the
        # reduction must happen in AOT, before shared lowering runs.
        with mock.patch.object(bmm_kernel, "_try_shared_bmm", wraps=bmm_kernel._try_shared_bmm) as shared:
            for enabled, backends in ((False, "ATEN,TRITON"), (True, "ATEN")):
                with config.patch(max_autotune=enabled, max_autotune_gemm_backends=backends):
                    self._check(torch.bmm, x, w, "tl.sum(")
                    self._check(fp32, w.transpose(1, 2), x.transpose(1, 2), "tl.sum(")
            shared.assert_not_called()

    @config.patch(coordinate_descent_tuning=True, max_autotune=False,
                  max_autotune_gemm=False, force_disable_caches=True)
    def test_shared_fallback_matches_gpu_decomposition(self):
        def fp32(a, b):
            return torch.bmm(a, b, out_dtype=torch.float32)

        x = self._input(41, 1, 32)
        w = self._input(32, 48).expand(41, -1, -1)
        for a, b in ((x, w), (w.transpose(1, 2), x.transpose(1, 2))):
            self._check(torch.bmm, a, b, "tl.sum(")
            self._check(fp32, a, b, "tl.sum(")
        # Batch sharing alone does not trigger a reduction when M and N exceed one.
        matrix = self._input(41, 3, 32)
        self._check(torch.bmm, matrix, w, "extern_kernels.bmm(")
        self._check(fp32, matrix, w, "extern_kernels.bmm_dtype(")
        # Upstream decomposes the K=1 outer product to a broadcast multiply.
        self._check(torch.bmm, self._input(41, 3, 1), self._input(1, 48).expand(41, -1, -1),
                    "triton_poi_")
        with config.patch(coordinate_descent_tuning=False):
            self._check(torch.bmm, x, w, "extern_kernels.bmm(")
            self._check(fp32, x, w, "extern_kernels.bmm_dtype(")
        # Same shape without batch sharing keeps the upstream reduction.
        self._check(torch.bmm, x, self._input(41, 32, 48), "tl.sum(")

    @config.patch(max_autotune=False, max_autotune_gemm=False, force_disable_caches=True)
    def test_matrix_axis_broadcast_is_not_shared(self):
        def projection(x, w):
            # Each batch has its own weight. Only the column axis is broadcast.
            return torch.bmm(x, (w + 0.25).expand(-1, -1, 48))

        with mock.patch.object(bmm_kernel, "_try_shared_bmm", return_value=None) as shared:
            self._check(projection, self._input(41, 3, 32), self._input(41, 32, 1),
                        "extern_kernels.bmm(")
            shared.assert_not_called()

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="ATEN,TRITON", force_disable_caches=True)
    def test_shared_transpose_with_fusible_consumer(self):
        def projection(x, w):
            b = (w + 0.25).expand(x.size(0), -1, -1).transpose(1, 2)
            return (torch.bmm(x, b) + 0.125).relu()

        # On a shared template miss only the NPU rule for a short K with
        # a fusible consumer can decompose the BMM in lowering.
        x = torch.randn(513, 1, 64, device="npu", dtype=torch.float32)
        w = torch.randn(48, 64, device="npu", dtype=torch.float32)
        self._check(projection, x, w)
        with mock.patch.object(bmm_kernel.npu_bmm_shared_b_template, "maybe_append_choice"):
            # Without a fusible consumer the ordinary Cube template handles it.
            self._check(torch.bmm, x, w.t().expand(x.size(0), -1, -1), "tl.dot(a, b, acc=acc")
            self._check(projection, x, w, "tl.sum(")
            with config.patch(coordinate_descent_tuning=False):
                self._check(projection, x, w, "tl.sum(")

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="ATEN,TRITON", force_disable_caches=True)
    def test_shared_bmm_accumulation(self):
        # Products at K positions 0, 512 and 513 are 2**24, -2**24 and -1.
        # Reducing the second half independently loses the final -1 in FP32.
        x = torch.ones(512, 1, 1024, device="npu", dtype=torch.float32)
        w = torch.zeros(1024, 64, device="npu", dtype=torch.float32)
        x[:, :, 0] = x[:, :, 512] = 4096
        w[0], w[512], w[513] = 4096, -4096, -1
        b = w.expand(512, -1, -1)
        for lhs, rhs in ((x, b), (b.transpose(1, 2), x.transpose(1, 2))):
            y = self._check(torch.bmm, lhs, rhs)
            self.assertEqual(y, -torch.ones_like(y), atol=0, rtol=0)

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="TRITON", force_disable_caches=True)
    def test_shared_views_use_strided_dot(self):
        for a, b in (
            (self._input(513, 4, 32)[:, :3], self._input(32, 48).expand(513, -1, -1)),
            (self._input(48, 32).expand(641, -1, -1), self._input(641, 33, 1)[:, :32]),
            # Both output axes are non-singleton. Also exercise all three tails.
            (self._input(19, 33).expand(641, -1, -1), self._input(641, 33, 9)),
            # Pack transposed B tiles along N.
            (self._input(19, 32).expand(641, -1, -1), self._input(641, 8, 32).transpose(1, 2)),
            # Multiple M and N tiles plus a partial batch group.
            (self._input(137, 35).expand(641, -1, -1), self._input(641, 35, 73)),
        ):
            with self.subTest(shape=(a.shape, b.shape)):
                self._check(torch.bmm, a, b)
        # mm_args packs a weight with no unit stride, so the regular BMM handles it.
        w = self._input(32, 96)[:, ::2].expand(513, -1, -1)
        self._check(torch.bmm, self._input(513, 1, 32), w, "tl.dot(a, b, acc=acc")

    @requires_ascend950
    @config.patch(coordinate_descent_tuning=True, max_autotune=True,
                  max_autotune_gemm_backends="TRITON", force_disable_caches=True)
    def test_shared_bmm_out_dtype(self):
        def fp32(a, b):
            return torch.bmm(a, b, out_dtype=torch.float32)

        # Keep the 256 x 256 projection, with a smaller batch for the eager reference.
        self._check(fp32, self._input(128, 1, 256), self._input(256, 256).expand(128, -1, -1))
        w = self._input(32, 48).expand(513, -1, -1)
        self._check(fp32, self._input(513, 1, 32), w)
        self._check(fp32, self._input(513, 4, 32)[:, :3], w)


if __name__ == "__main__":
    run_tests()
