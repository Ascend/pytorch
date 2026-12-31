# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Regression coverage for the select-lane rewrite guards and its dataflow.

``NPU_SELECT_EXTRACT_SLICE`` rewrites a stride-k select/slice load into a
contiguous full load plus a register-level ``extract_slice``. Widening the
inner slot is only sound while that slot carries no other real extent, and the
``extract_slice`` sizes must describe the loaded VALUE rather than the kernel
tile. Every fact both decisions need is captured at load() time:

  * ``addr_real_inner``   - the load address already has a real inner extent
    (IndexingOptions ``expand_shape``, or a CSE temporary's block shape),
  * foreign base axis     - the address minus the ``k*inner`` term references an
    axis that owns no tensor slot of this kernel's layouts,
  * ``value_axis_syms``   - the axes the loaded value varies over, unioned by
    ``_seed_load_axis_syms`` from the sympy address, the ``mask_vars`` terms and
    the ``other`` fill over the ``update_on_args`` dataflow,
  * ``mask_term_syms``    - the same, per mask term, so Case B can tell the
    replaced inner mask from the rest,
  * ``has_ptr_broadcast`` - ``indexing()`` emitted ``tl.broadcast_to`` on the
    address, which gives the pointer a real extent at every non-1 slot,
  * ``max_index``/``buffer_len`` - highest address the original affine index
    selects and the target buffer's static storage length, so the widened
    tail is only emitted when it stays inside the allocation (unknown/dynamic
    bounds fail closed).

None of these is recovered by parsing the generated kernel body. The first
block pins each predicate and each dataflow rule on its own; the second drives
``_maybe_rewrite_select_lane_load`` on a synthetic kernel to show every guard
is wired to the rewrite and that the unguarded path still emits the contiguous
``extract_slice`` load; the last block compiles and runs real graphs on NPU.
"""

import ast
import os
import re
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import sympy
import torch
import torch.nn.functional as F
from torch._inductor.codegen.triton import IndexingOptions, TritonKernel
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.utils._ordered_set import OrderedSet

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch_npu._inductor.triton_experimental.codegen import triton as npu_triton_codegen

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cann.extension import extract_slice
except ImportError:
    triton = None
    tl = None
    extract_slice = None

if triton is not None and extract_slice is not None:
    @triton.jit
    def _repro_temp_outer_mask_kernel(src, dst, WIDTH: tl.constexpr):
        row = tl.arange(0, 4)[:, None, None]
        col = tl.arange(0, 8)[None, :, None]
        mask = (row < 4) & ((col % 2) == 0)
        ptr = src + tl.broadcast_to(8 * row, [4, 8, 1])

        if WIDTH == 0:
            value = tl.load(ptr, mask, other=0.0)
        else:
            lane = tl.arange(0, 8)[None, None, :]
            loaded = tl.load(ptr + lane, mask, other=0.0)
            value = extract_slice(loaded, [0, 0, 0], [4, WIDTH, 1], [1, 1, 1])

        tl.store(dst + 8 * row + col, tl.broadcast_to(value, [4, 8, 1]))
else:
    _repro_temp_outer_mask_kernel = None

NPUTritonKernel = npu_triton_codegen.NPUTritonKernel

x0, x1, x2, y0, r0 = sympy.symbols("x0 x1 x2 y0 r0")


def _bare_kernel(**attrs):
    """An NPUTritonKernel carrying only the attributes the guards read."""
    kernel = object.__new__(NPUTritonKernel)
    kernel.cse = SimpleNamespace(varname_map={})
    kernel.range_trees = []
    for name, value in attrs.items():
        setattr(kernel, name, value)
    return kernel


def _target(lane, index, **facts):
    """A ``_npu_select_lane_loads`` entry as ``load()`` records it."""
    target = {
        "lane": lane,
        "index": index,
        "pointer": "in_ptr0",
        "addr_real_inner": False,
        "mask_terms": (),
        "value_axis_syms": frozenset(),
        "mask_term_syms": {},
        "has_ptr_broadcast": False,
        "ptr_expand_shape": (),
        # Unrelated guard fixtures use generous known bounds; bounds tests
        # override these explicitly.
        "max_index": 0,
        "buffer_len": 1 << 30,
    }
    target.update(facts)
    return target


def _cse_var(name, axis_syms, mask_vars=()):
    """An NPUTritonCSEVariable carrying only the fields the dataflow reads."""
    var = object.__new__(npu_triton_codegen.NPUTritonCSEVariable)
    var.name = name
    var.mask_vars = tuple(mask_vars)
    var._npu_axis_syms = axis_syms
    return var


class TestSelectLaneGuards(TestCase):
    # -- guard 1: CSE block shape / address inner extent ------------------
    def test_shape_inner_extent_is_one(self):
        cases = (
            (None, False),  # unknown shape must stay unsafe
            ((), True),  # 0-d tile
            ((1,), True),
            (("XBLOCK", 1), True),
            ((sympy.Integer(1),), True),
            (("XBLOCK",), False),
            (("XBLOCK", "4"), False),
        )
        for shape, expected in cases:
            with self.subTest(shape=shape):
                self.assertEqual(
                    NPUTritonKernel._shape_inner_extent_is_one(shape), expected
                )

    def test_addr_real_inner_reads_expand_shape(self):
        cases = (
            (("XBLOCK",), True),  # 1-d dense address: the inner slot IS XBLOCK
            (("XBLOCK", 1), False),
            (("XBLOCK", "4"), True),
        )
        kernel = _bare_kernel()
        for expand_shape, expected in cases:
            with self.subTest(expand_shape=expand_shape):
                options = SimpleNamespace(
                    expand_str="[XBLOCK, 1]", expand_shape=expand_shape
                )
                self.assertEqual(
                    kernel._select_lane_addr_has_real_inner(options, 2 * x0),
                    expected,
                )

    def test_addr_real_inner_reads_cse_shapes(self):
        tmp0 = sympy.Symbol("tmp0")
        options = SimpleNamespace(expand_str=None, expand_shape=None)
        cases = (
            (SimpleNamespace(shape=["XBLOCK", "4"]), True),
            (SimpleNamespace(shape=["XBLOCK", "1"]), False),
            (SimpleNamespace(shape=None), True),  # unknown shape -> unsafe
        )
        for var, expected in cases:
            with self.subTest(shape=getattr(var, "shape", None)):
                kernel = _bare_kernel(cse=SimpleNamespace(varname_map={"tmp0": var}))
                self.assertEqual(
                    kernel._select_lane_addr_has_real_inner(options, 2 * tmp0),
                    expected,
                )
        # A symbol that is not a CSE variable carries no block shape.
        kernel = _bare_kernel()
        self.assertFalse(kernel._select_lane_addr_has_real_inner(options, 2 * tmp0))

    # -- guard 2: foreign axis in the widened base address -----------------
    def test_base_index_has_foreign_axis(self):
        slots = {"x0", "x1"}
        cases = (
            (sympy.Integer(0), False),
            (128 * x0, False),
            (128 * x0 + 2 * x1, False),  # inner term still allowed
            (128 * x0 + 16 * y0, True),  # y0 owns no slot here
            (y0, True),
        )
        for base_index, expected in cases:
            with self.subTest(base_index=base_index):
                self.assertEqual(
                    NPUTritonKernel._select_lane_base_index_has_foreign_axis(
                        base_index, "x1", slots
                    ),
                    expected,
                )

    # -- guard 3: other mask terms with a real inner extent ----------------
    def test_mask_has_real_inner(self):
        kernel = _bare_kernel(
            range_trees=[SimpleNamespace(mask_name=lambda: "x0mask")],
            cse=SimpleNamespace(
                varname_map={"tmp1": SimpleNamespace(shape=["XBLOCK", "4"])}
            ),
        )
        has_real_inner = kernel._select_lane_mask_has_real_inner
        self.assertFalse(has_real_inner((), "x1", "x1mask"))
        self.assertFalse(has_real_inner(("x0mask",), "x1", "x1mask"))
        self.assertFalse(has_real_inner(("x1mask",), "x1", "x1mask"))
        self.assertFalse(
            has_real_inner(
                (SimpleNamespace(shape=["XBLOCK", "1"]),), "x1", "x1mask"
            )
        )
        self.assertTrue(has_real_inner(("tmp1",), "x1", "x1mask"))
        self.assertTrue(has_real_inner(("x1",), "x1", "x1mask"))

    # -- the recorded facts are what the rewrite reads ---------------------
    def test_recording_captures_guard_facts(self):
        kernel = object.__new__(NPUTritonKernel)
        kernel._npu_linearize = True
        kernel.inside_reduction = False
        kernel._npu_select_lane_loads = {}
        kernel.cse = SimpleNamespace(varname_map={})
        kernel.range_trees = []
        kernel.range_tree_nodes = {
            x0: SimpleNamespace(
                root=SimpleNamespace(is_reduction=False), length=sympy.Integer(4)
            )
        }
        kernel.args = SimpleNamespace(input=lambda name: f"in_ptr_{name}")
        result_var = _cse_var("tmp0", frozenset({"x0"}), mask_vars=("x0mask",))
        with (
            mock.patch.object(npu_triton_codegen.ncfg, "select_extract_slice", True),
            mock.patch.object(
                NPUTritonKernel,
                "_select_lane_static_buffer_length",
                staticmethod(lambda name: 32),
            ),
        ):
            kernel._maybe_record_select_lane_load(
                "in0",
                result_var,
                2 * x0,
                prepared_index=2 * x0,
                options=SimpleNamespace(
                    expand_str="[XBLOCK, 1]", expand_shape=("XBLOCK", "4")
                ),
                mask_term_syms={"x0mask": frozenset({"x0"})},
            )
        target = kernel._npu_select_lane_loads["tmp0"]
        self.assertEqual(target["lane"], 2)
        self.assertEqual(target["pointer"], "in_ptr_in0")
        self.assertTrue(target["addr_real_inner"])
        self.assertEqual(target["mask_terms"], ["x0mask"])
        # The dataflow facts the rewrite reads instead of the generated body.
        self.assertEqual(target["value_axis_syms"], frozenset({"x0"}))
        self.assertEqual(target["mask_term_syms"], {"x0mask": frozenset({"x0"})})
        self.assertTrue(target["has_ptr_broadcast"])
        self.assertEqual(target["ptr_expand_shape"], ("XBLOCK", "4"))
        self.assertEqual(target["max_index"], 6)
        self.assertEqual(target["buffer_len"], 32)

    # -- guard: nonzero offset residue and widened-read bounds -------------
    def _record_lane_target(
        self, index, *, x0_len=8, x1_len=8, buffer_len=2048
    ):
        kernel = object.__new__(NPUTritonKernel)
        kernel._npu_linearize = True
        kernel.inside_reduction = False
        kernel._npu_select_lane_loads = {}
        kernel.cse = SimpleNamespace(varname_map={})
        kernel.range_trees = []
        kernel.range_tree_nodes = {
            x0: SimpleNamespace(
                root=SimpleNamespace(is_reduction=False),
                length=sympy.sympify(x0_len),
            ),
            x1: SimpleNamespace(
                root=SimpleNamespace(is_reduction=False),
                length=sympy.sympify(x1_len),
            ),
        }
        kernel.args = SimpleNamespace(input=lambda name: f"in_ptr_{name}")
        result_var = _cse_var("tmp0", frozenset({"x0"}))
        with (
            mock.patch.object(npu_triton_codegen.ncfg, "select_extract_slice", True),
            mock.patch.object(
                NPUTritonKernel,
                "_select_lane_static_buffer_length",
                staticmethod(lambda name: buffer_len),
            ),
        ):
            kernel._maybe_record_select_lane_load(
                "in0",
                result_var,
                index,
                prepared_index=index,
                options=SimpleNamespace(expand_str=None, expand_shape=None),
            )
        return kernel._npu_select_lane_loads

    def test_select_lane_offset_guard_rejects_unsafe_residue(self):
        cases = (
            ("zero_offset", 2 * x0, True),
            ("aligned_odd_pair_offset", 2 * x0 + 1, True),
            ("aligned_even_row_offset", 2 * x0 + 8, True),
            ("aligned_odd_row_offset", 2 * x0 + 9, True),
            ("negative_constant_offset", 2 * x0 - 1, False),
            ("symbolic_mod_residue", 2 * x0 + sympy.Mod(x0, 2), False),
            ("symbolic_floor_residue", 2 * x0 + sympy.floor(x0 / 2), False),
            ("k4_nonzero_slice_offset", 4 * x0 + 1, False),
            ("k8_nonzero_slice_offset", 8 * x0 + 3, False),
            ("odd_outer_stride_with_slice_offset", 3 * x0 + 2 * x1 + 1, False),
            ("multi_leaf_zero_offset", 128 * x0 + 2 * x1, True),
            ("multi_leaf_aligned_odd_offset", 128 * x0 + 2 * x1 + 1, True),
            ("multi_leaf_negative_offset", 128 * x0 + 2 * x1 - 1, False),
        )
        for name, index, expected in cases:
            with self.subTest(name=name):
                targets = self._record_lane_target(index)
                self.assertEqual("tmp0" in targets, expected)

    def test_aligned_pair_reads_select_the_odd_column(self):
        index = 128 * x0 + 2 * x1 + 1
        targets = self._record_lane_target(index, x0_len=2, x1_len=64, buffer_len=256)
        target = targets["tmp0"]
        self.assertEqual(target["residue"], 1)
        self.assertEqual(target["slice_offset"], 1)
        self.assertEqual(target["max_index"], 254)
        target.update(pointer="in_ptr0", value_axis_syms=frozenset({"x0", "x1"}),
                      mask_terms=("x0mask",), mask_term_syms={"x0mask": frozenset({"x0"})})
        line = "tmp0 = tl.load(in_ptr0 + (2*x1 + 128*x0 + 1), x1mask, other=0.0)"
        kernel = self._rewrite_kernel([line], targets)
        kernel.overrides.extract_slice = mock.Mock(return_value="EXTRACT_SLICE")
        code = self._run_rewrite(kernel)
        self.assertIn("_es_sfull0", code)
        self.assertEqual(kernel.overrides.extract_slice.call_args.args[1], "[0, 1]")
        self.assertNotIn("128 * x0 + 1", code)
        # Boundary: buffer_len=256 (==), 257 (>), 255 (<).
        self.assertTrue(self._record_lane_target(index, x0_len=2, x1_len=64, buffer_len=257))
        self.assertFalse(self._record_lane_target(index, x0_len=2, x1_len=64, buffer_len=255))

    def test_aligned_2x2_window_offsets_stay_in_bounds(self):
        # 2x nearest2d backward (avg_pool2d([2, 2])) emits {0, 1, 8, 9} + 2*x1 + 16*x0
        # over a (2, 3, 8, 8) buffer (384 elements, x0_len=24, x1_len=4).
        # All 4 loads fit inside 384 when odd offsets read the aligned pair
        # starting at base_offset = residue - (residue % 2).
        for residue, expected_base_off, expected_slice_off, expected_max in (
            (0, 0, 0, 374),
            (1, 0, 1, 374),
            (8, 8, 0, 382),
            (9, 8, 1, 382),
        ):
            index = 16 * x0 + 2 * x1 + residue
            with self.subTest(residue=residue):
                targets = self._record_lane_target(
                    index, x0_len=24, x1_len=4, buffer_len=384
                )
                self.assertIn("tmp0", targets)
                target = targets["tmp0"]
                self.assertEqual(target["residue"], residue)
                self.assertEqual(target["slice_offset"], expected_slice_off)
                self.assertEqual(target["max_index"], expected_max)
                target.update(
                    pointer="in_ptr0",
                    value_axis_syms=frozenset({"x0", "x1"}),
                    mask_terms=("x0mask",),
                    mask_term_syms={"x0mask": frozenset({"x0"})},
                )
                line = f"tmp0 = tl.load(in_ptr0 + ({residue} + 2*x1 + 16*x0), x1mask, other=0.0)"
                kernel = self._rewrite_kernel([line], targets)
                kernel.overrides.extract_slice = mock.Mock(return_value="EXTRACT_SLICE")
                code = self._run_rewrite(kernel)
                self.assertIn("_es_sfull0", code)
                self.assertEqual(
                    kernel.overrides.extract_slice.call_args.args[1],
                    f"[0, {expected_slice_off}]",
                )
                if expected_base_off:
                    self.assertIn(f"16 * x0 + {expected_base_off}", code)
                    if expected_slice_off:
                        self.assertNotIn(f"16 * x0 + {residue}", code)
                else:
                    self.assertNotIn(f"16 * x0 + {residue}", code)
        # Boundary around 384 for the trailing window loads (+8, +9): 383 fails closed.
        for residue in (8, 9):
            index = 16 * x0 + 2 * x1 + residue
            self.assertFalse(
                self._record_lane_target(index, x0_len=24, x1_len=4, buffer_len=383)
            )
            self.assertTrue(
                self._record_lane_target(index, x0_len=24, x1_len=4, buffer_len=385)
            )

    def test_select_lane_recording_requires_static_bounds(self):
        # Unknown target buffer length fails closed.
        self.assertEqual(
            self._record_lane_target(2 * x0, buffer_len=None), {}
        )
        # Dynamic leaf extent fails closed.
        dynamic_len = sympy.Symbol("ks_dynamic", integer=True, positive=True)
        self.assertEqual(
            self._record_lane_target(2 * x0, x0_len=dynamic_len), {}
        )
        # Static bounds record both facts.
        targets = self._record_lane_target(2 * x0, x0_len=4, buffer_len=32)
        self.assertIn("tmp0", targets)
        self.assertEqual(targets["tmp0"]["max_index"], 6)
        self.assertEqual(targets["tmp0"]["buffer_len"], 32)

    def test_static_buffer_length_reads_layout_and_fails_closed(self):
        static_buf = SimpleNamespace(
            get_layout=lambda: SimpleNamespace(
                size=(5,), stride=(1,), offset=0
            )
        )
        dynamic_buf = SimpleNamespace(
            get_layout=lambda: SimpleNamespace(
                size=(sympy.Symbol("ks0"),), stride=(1,), offset=0
            )
        )
        graph = SimpleNamespace(
            scheduler=None,
            try_get_buffer=lambda name: {
                "static": static_buf,
                "base": static_buf,
                "dynamic": dynamic_buf,
            }.get(name),
        )
        with npu_triton_codegen.V.set_graph_handler(graph):
            self.assertEqual(
                NPUTritonKernel._select_lane_static_buffer_length("static"), 5
            )
            self.assertIsNone(
                NPUTritonKernel._select_lane_static_buffer_length("dynamic")
            )
            self.assertIsNone(
                NPUTritonKernel._select_lane_static_buffer_length("missing")
            )
            graph.scheduler = SimpleNamespace(
                mutation_real_name={"view": "base"}
            )
            self.assertEqual(
                NPUTritonKernel._select_lane_static_buffer_length("view"), 5
            )

    def test_select_lane_widened_bounds_guard_skips_rewrite(self):
        line_a = "tmp0 = tl.load(in_ptr0 + (8*x0), x0mask, other=0.0)"
        base_a = _target(
            8, 8 * x0,
            value_axis_syms=frozenset({"x0"}),
            mask_term_syms={"x0mask": frozenset({"x0"})},
            max_index=24,
        )
        line_b = "tmp0 = tl.load(in_ptr0 + (2*x1 + 128*x0), x1mask, other=0.0)"
        base_b = _target(
            2, 2 * x1 + 128 * x0,
            mask_terms=("x0mask",),
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={
                "x1mask": frozenset({"x1"}), "x0mask": frozenset({"x0"})
            },
            max_index=30,
        )
        for label, line, base, emitted in (
            ("A", line_a, base_a, "_es_lane0 = tl.arange(0, 8)"),
            ("B", line_b, base_b, "_es_sfull"),
        ):
            for buffer_len, rewritten in ((32, True), (31, False), (30, False)):
                with self.subTest(case=label, buffer_len=buffer_len):
                    target = dict(base, buffer_len=buffer_len)
                    kernel = self._rewrite_kernel([line], {"tmp0": target})
                    code = self._run_rewrite(kernel)
                    if rewritten:
                        self.assertIn(emitted, code)
                    else:
                        self.assertEqual(code, line)
            for missing in ({"max_index": None}, {"buffer_len": None}):
                with self.subTest(case=label, missing=sorted(missing)):
                    target = dict(base, **missing)
                    kernel = self._rewrite_kernel([line], {"tmp0": target})
                    self.assertEqual(self._run_rewrite(kernel), line)

    def test_indexing_capture_tracks_the_emitted_options(self):
        # The select-lane guards read the captured IndexingOptions. The
        # linearize tail below can wrap the address in a dense
        # ``tl.broadcast_to`` after ``load()`` captured
        # ``super().indexing()``'s result, so the capture must follow the
        # object that is actually emitted; otherwise the "address was
        # broadcast to a real inner block" guard reads a stale expand_str=None.
        index = 2 * x0
        upstream_result = IndexingOptions(
            "2*x0", OrderedSet(), None, False, index, expand_shape=("XBLOCK",)
        )
        kernel = object.__new__(NPUTritonKernel)
        kernel._npu_linearize = True
        kernel.range_trees = [SimpleNamespace(numel=4, is_reduction=False)]
        kernel.cse = SimpleNamespace(varname_map={})
        kernel._load_mask = "tmp0mask"
        kernel._npu_capture_prepared_load_index = True
        kernel._npu_prepared_load_options = None
        with (
            mock.patch.object(TritonKernel, "indexing", return_value=upstream_result),
            mock.patch.object(kernel, "filter_masks"),
            mock.patch.object(kernel, "dense_size_str", return_value="[XBLOCK]"),
            mock.patch.object(
                npu_triton_codegen,
                "_masked_index_needs_nonnegative_clamp",
                lambda *args, **kwargs: False,
            ),
            mock.patch.object(
                npu_triton_codegen.ncfg, "skip_redundant_broadcast", False
            ),
        ):
            emitted = kernel.indexing(index)

        self.assertIsNot(emitted, upstream_result)
        self.assertIn("tl.broadcast_to", emitted.index_str)
        self.assertIs(kernel._npu_prepared_load_options, emitted)
        # The stale object reports "no broadcast" (expand_str is None), the
        # emitted one carries the real dense inner block. Only the latter must
        # veto the rewrite.
        self.assertFalse(
            kernel._select_lane_addr_has_real_inner(upstream_result, index)
        )
        self.assertTrue(kernel._select_lane_addr_has_real_inner(emitted, index))

    # -- wiring: each guard actually stops the rewrite ---------------------
    def _rewrite_kernel(self, lines, targets):
        kernel = object.__new__(NPUTritonKernel)
        kernel.body = SimpleNamespace(_lines=list(lines))
        kernel.range_trees = [
            SimpleNamespace(
                is_reduction=False,
                var_tensor_dims={"x0": 0, "x1": 1},
                node_block_constexpr={"x0": "XBLOCK", "x1": "YBLOCK"},
                tree_node_mapping={},
                mask_name=lambda: "x0mask",
            )
        ]
        kernel.cse = SimpleNamespace(varname_map={})
        kernel._npu_select_lane_loads = targets
        kernel._npu_linearize = True
        kernel._linearize_applied = True
        kernel.inside_reduction = False
        kernel._npu_select_slice_done = False
        kernel.overrides = SimpleNamespace(extract_slice=lambda *args: "EXTRACT_SLICE")
        kernel.triton_tensor_ndim = lambda: 2
        kernel.indexing_size_str = lambda slot: ""
        kernel.index_to_str = lambda index: str(index)
        return kernel

    def _run_rewrite(self, kernel):
        with (
            mock.patch.object(npu_triton_codegen.ncfg, "select_extract_slice", True),
            mock.patch.object(
                npu_triton_codegen.ncfg, "select_extract_slice_strided", True
            ),
        ):
            kernel._maybe_rewrite_select_lane_load()
        return "\n".join(
            line for line in kernel.body._lines if isinstance(line, str)
        )

    def _case_a_kernel(self, addr_real_inner):
        # Use the per-node outer mask emitted by linearize mode; a coarse
        # ``xmask`` in a 2-slot kernel spans the inner slot too and must bail
        # out (tested separately below).
        line = "tmp0 = tl.load(in_ptr0 + (8*x0), x0mask, other=0.0)"
        target = _target(
            4, 8 * x0,
            addr_real_inner=addr_real_inner,
            value_axis_syms=frozenset({"x0"}),
            mask_term_syms={"x0mask": frozenset({"x0"})},
        )
        return self._rewrite_kernel([line], {"tmp0": target}), line

    def _case_b_kernel(self, addr_real_inner=False):
        line = "tmp0 = tl.load(in_ptr0 + (2*x1 + 128*x0), x1mask, other=0.0)"
        target = _target(
            2, 2 * x1 + 128 * x0,
            addr_real_inner=addr_real_inner,
            mask_terms=("x0mask",),
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={
                "x1mask": frozenset({"x1"}), "x0mask": frozenset({"x0"})
            },
        )
        return self._rewrite_kernel([line], {"tmp0": target}), line

    def test_select_lane_rewrite_fires_when_no_guard_trips(self):
        # Case A (select: inner axis broadcast away) widens the address.
        kernel, _ = self._case_a_kernel(addr_real_inner=False)
        code = self._run_rewrite(kernel)
        self.assertIn("_es_lane0 = tl.arange(0, 4)", code)
        self.assertIn("EXTRACT_SLICE", code)

        # Case B (x[:, ::k]) widens the inner arange to k*block and keeps a
        # tail-bounded mask.
        kernel, _ = self._case_b_kernel()
        code = self._run_rewrite(kernel)
        self.assertIn("_es_slane0 = tl.arange(0, 2*YBLOCK)", code)
        self.assertIn("2*x1numel", code)
        self.assertIn("_es_sfull0", code)
        self.assertIn("EXTRACT_SLICE", code)

    def test_addr_real_inner_guard_skips_rewrite(self):
        kernel, line = self._case_a_kernel(addr_real_inner=True)
        self.assertEqual(self._run_rewrite(kernel), line)

    def test_foreign_base_axis_guard_skips_rewrite(self):
        kernel, line = self._case_b_kernel()
        with mock.patch.object(
            NPUTritonKernel,
            "_select_lane_base_index_has_foreign_axis",
            return_value=True,
        ):
            self.assertEqual(self._run_rewrite(kernel), line)

    def test_foreign_mask_guard_skips_rewrite(self):
        kernel, line = self._case_b_kernel()
        with mock.patch.object(
            NPUTritonKernel,
            "_select_lane_mask_has_real_inner",
            return_value=True,
        ):
            self.assertEqual(self._run_rewrite(kernel), line)

    def test_keyword_mask_load_is_left_untouched(self):
        # Case B (strided slice: the address keeps the inner axis, so
        # direct_inner is True and the rewrite reaches the mask-token check
        # this pins). Upstream's own load emission always passes the mask
        # positionally (tl.load(ptr, mask, other=...)); a keyword ``mask=``
        # form is not a shape Inductor generates, so it is not a shape this
        # rewrite can vouch for. Recognizing and rewriting it would be a
        # post-generation AST edit of an unknown form: the rewrite must skip
        # the line entirely (fail safe) instead.
        line = "tmp0 = tl.load(in_ptr0 + (2*x1 + 128*x0), mask=x1mask, other=0.0)"
        target = _target(
            2, 2 * x1 + 128 * x0,
            mask_terms=("x0mask",),
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={"x1mask": frozenset({"x1"}), "x0mask": frozenset({"x0"})},
        )
        kernel = self._rewrite_kernel([line], {"tmp0": target})
        self.assertEqual(self._run_rewrite(kernel), line)

    # -- extract_slice sizes describe the VALUE, not the kernel tile -------
    def _rewrite_kernel_3d(self, lines, targets, *, extra_ptrs=(), range_tree_nodes=None, varname_map=None):
        kernel = self._rewrite_kernel(lines, targets)
        kernel.range_trees = [
            SimpleNamespace(
                is_reduction=False,
                prefix="x",
                var_tensor_dims={"x0": 0, "x1": 1, "x2": 2},
                node_block_constexpr={
                    "x0": "XBLOCK", "x1": "YBLOCK", "x2": "ZBLOCK",
                },
                tree_node_mapping={},
                mask_name=lambda: "xmask",
            )
        ]
        kernel.triton_tensor_ndim = lambda: 3
        if extra_ptrs:
            kernel.args = SimpleNamespace(
                input_buffers={f"buf{i}": p for i, p in enumerate(extra_ptrs)},
                output_buffers={},
                sizevars={},
            )
        if range_tree_nodes is not None:
            kernel.range_tree_nodes = range_tree_nodes
        if varname_map is not None:
            kernel.cse = SimpleNamespace(varname_map=varname_map)
        return kernel

    # -- the axis-sym dataflow that replaced the body-text slot analysis ----
    def test_axis_syms_transform_is_pointwise_union_and_fails_safe(self):
        transform = npu_triton_codegen._npu_axis_syms_transform
        a = _cse_var("tmp0", frozenset({"x0"}))
        b = _cse_var("tmp1", frozenset({"x1"}))
        top = _cse_var("tmp2", None)
        # Pointwise ops union their operands' facts.
        self.assertEqual(transform("add", (a, b), {}), frozenset({"x0", "x1"}))
        self.assertEqual(transform("where", (a, b, 0.0), {}), frozenset({"x0", "x1"}))
        self.assertEqual(transform("to_dtype", (a,), {"dtype": torch.float32}),
                         frozenset({"x0"}))
        # A literal is loop-invariant; ``constant`` is invariant by definition.
        self.assertEqual(transform("mul", (a, 2.0), {}), frozenset({"x0"}))
        self.assertEqual(transform("constant", (3.0, torch.float32), {}), frozenset())
        # One unknown operand poisons the result.
        self.assertIsNone(transform("add", (a, top), {}))
        # Ops that do not preserve the union rule are TOP.
        for name in ("reduction", "load", "masked", "sort", "indirect_indexing"):
            with self.subTest(op=name):
                self.assertIsNone(transform(name, (a,), {}))

    def test_axis_syms_from_sympy(self):
        kernel = _bare_kernel(
            range_tree_nodes={
                x0: SimpleNamespace(name="x0", root=SimpleNamespace(is_reduction=False)),
                x1: SimpleNamespace(name="x1", root=SimpleNamespace(is_reduction=False)),
                r0: SimpleNamespace(name="r0", root=SimpleNamespace(is_reduction=True)),
            },
            cse=SimpleNamespace(varname_map={"tmp0": _cse_var("tmp0", frozenset({"x1"}))}),
        )
        from_sympy = npu_triton_codegen._npu_axis_syms_from_sympy
        with npu_triton_codegen.V.set_kernel_handler(kernel):
            self.assertEqual(from_sympy(2 * x0), frozenset({"x0"}))
            self.assertEqual(from_sympy(2 * x0 + 128 * x1), frozenset({"x0", "x1"}))
            self.assertEqual(from_sympy(sympy.Integer(7)), frozenset())
            # A reduction leaf is TOP: this dataflow only places free slots.
            self.assertIsNone(from_sympy(2 * x0 + r0))
            # A tmp symbol inherits the CSE variable's own fact...
            self.assertEqual(
                from_sympy(2 * x0 + sympy.Symbol("tmp0")), frozenset({"x0", "x1"})
            )
            # ...and an unknown symbol that is neither node, size nor CSE is TOP.
            self.assertIsNone(from_sympy(2 * x0 + sympy.Symbol("mystery")))
            # A size symbol is loop-invariant, so it is dropped rather than
            # poisoning the fact. Build its name from the module's own prefix
            # table, which is what symbol_is_type matches on.
            size_name = (
                npu_triton_codegen.prefix_str[npu_triton_codegen.SymT.SIZE] + "0"
            )
            size_sym = sympy.Symbol(size_name, integer=True, positive=True)
            self.assertTrue(
                npu_triton_codegen.symbol_is_type(
                    size_sym, npu_triton_codegen._DIM_SYMT
                )
            )
            self.assertEqual(from_sympy(2 * x0 + size_sym), frozenset({"x0"}))

    def test_axis_syms_of_mask_term(self):
        of_mask_term = npu_triton_codegen._npu_axis_syms_of_mask_term
        kernel = _bare_kernel(
            range_trees=[
                SimpleNamespace(
                    prefix="x",
                    is_reduction=False,
                    var_tensor_dims={"x0": 0, "x1": 1},
                ),
                SimpleNamespace(
                    prefix="r0",
                    is_reduction=True,
                    var_tensor_dims={"r0": 2},
                ),
            ],
            range_tree_nodes={
                x0: SimpleNamespace(name="x0", root=SimpleNamespace(is_reduction=False)),
                r0: SimpleNamespace(name="r0", root=SimpleNamespace(is_reduction=True)),
            },
            cse=SimpleNamespace(
                varname_map={"tmp3": _cse_var("tmp3", frozenset({"x0", "x1"}))}
            ),
        )
        # A CSE temporary inherits its own fact (a 2-D loaded mask hands both
        # axes to the load that consumes it).
        self.assertEqual(of_mask_term(kernel, "tmp3"), frozenset({"x0", "x1"}))
        # A per-node mask is exactly that axis.
        self.assertEqual(of_mask_term(kernel, "x0mask"), frozenset({"x0"}))
        # A coarse tree mask is every axis of that tree that owns a slot.
        self.assertEqual(of_mask_term(kernel, "xmask"), frozenset({"x0", "x1"}))
        # Reduction node / tree, and anything unrecognised, are TOP.
        self.assertIsNone(of_mask_term(kernel, "r0mask"))
        self.assertIsNone(of_mask_term(kernel, "opaque_mask"))
        self.assertIsNone(of_mask_term(kernel, "not_a_mask"))
        self.assertIsNone(of_mask_term(kernel, None))

    def test_seed_load_axis_syms_unions_address_mask_and_other(self):
        kernel = _bare_kernel(
            range_trees=[
                SimpleNamespace(
                    prefix="x", is_reduction=False,
                    var_tensor_dims={"x0": 0, "x1": 1},
                )
            ],
            range_tree_nodes={
                x0: SimpleNamespace(name="x0", root=SimpleNamespace(is_reduction=False)),
                x1: SimpleNamespace(name="x1", root=SimpleNamespace(is_reduction=False)),
            },
            cse=SimpleNamespace(varname_map={}),
            _load_other=None,
        )
        with npu_triton_codegen.V.set_kernel_handler(kernel):
            # Address only.
            var = _cse_var("tmp0", None, mask_vars=())
            kernel._seed_load_axis_syms(var, 8 * x0, 8 * x0)
            self.assertEqual(var._npu_axis_syms, frozenset({"x0"}))

            # Address + a mask term carrying the other axis.
            kernel.cse.varname_map["tmpm"] = _cse_var("tmpm", frozenset({"x1"}))
            var = _cse_var("tmp1", None, mask_vars=("tmpm",))
            facts = kernel._seed_load_axis_syms(var, 8 * x0, 8 * x0)
            self.assertEqual(var._npu_axis_syms, frozenset({"x0", "x1"}))
            self.assertEqual(facts, {"tmpm": frozenset({"x1"})})

            # A non-float ``other`` fill is still a literal: invariant.
            kernel._load_other = float("-inf")
            var = _cse_var("tmp2", None, mask_vars=("x0mask",))
            kernel._seed_load_axis_syms(var, 8 * x0, 8 * x0)
            self.assertEqual(var._npu_axis_syms, frozenset({"x0"}))

            # An ``other`` fill that is itself an unknown value poisons it.
            kernel._load_other = _cse_var("tmpf", None)
            var = _cse_var("tmp3", None, mask_vars=())
            kernel._seed_load_axis_syms(var, 8 * x0, 8 * x0)
            self.assertIsNone(var._npu_axis_syms)

            # So does an unknown mask term.
            kernel._load_other = None
            var = _cse_var("tmp4", None, mask_vars=("opaque_mask",))
            facts = kernel._seed_load_axis_syms(var, 8 * x0, 8 * x0)
            self.assertIsNone(var._npu_axis_syms)
            self.assertEqual(facts, {"opaque_mask": None})

    def test_cse_proxy_masked_preserves_seeded_axis_syms(self):
        # ``CSEProxy`` does not override ``masked``, so ``ops.masked(...)`` runs
        # ``NPUTritonKernelOverrides.masked`` and then ``do_cse`` calls
        # ``csevar.update_on_args("masked", ...)``. That follow-up call must
        # preserve the axis-sym fact already seeded by ``masked()`` rather than
        # clobbering it with TOP.
        import contextlib
        from torch._inductor.codegen.common import CSE, CSEProxy
        from torch._inductor.utils import IndentedBuffer
        from torch.utils._sympy.value_ranges import ValueRanges
        from torch_npu._inductor.triton_experimental import config as ncfg

        def make_var(name, dtype, axis_syms):
            var = npu_triton_codegen.NPUTritonCSEVariable(
                name, ValueRanges.unknown(), dtype, ("XBLOCK",)
            )
            var._npu_axis_syms = axis_syms
            return var

        def run_masked_via_proxy(target, body_syms):
            mask = make_var("tmp_mask", torch.bool, frozenset({"x0"}))
            body_result = make_var("tmp_body", torch.float32, body_syms)
            node = SimpleNamespace(target=target, args=("buffer", "input0"))
            output = SimpleNamespace(args=(node,))
            body = mock.Mock(
                return_value=body_result,
                graph=mock.Mock(find_nodes=mock.Mock(return_value=[output])),
            )
            kernel = _bare_kernel(
                cse=CSE(name_prefix="tmp"),
                compute=IndentedBuffer(),
                is_combo_kernel=False,
                current_node=None,
                mask_loads=mock.Mock(
                    return_value=contextlib.nullcontext(mask)
                ),
            )
            proxy = CSEProxy(kernel, npu_triton_codegen.NPUTritonKernelOverrides)
            graph = SimpleNamespace(
                is_unspec_arg=lambda _: False,
                get_current_device_or_throw=lambda: torch.device("npu"),
            )
            update_names = []
            orig_update = npu_triton_codegen.NPUTritonCSEVariable.update_on_args

            def record_update(var_self, name, args, kwargs):
                update_names.append(name)
                return orig_update(var_self, name, args, kwargs)

            with (
                npu_triton_codegen.V.set_kernel_handler(kernel),
                npu_triton_codegen.V.set_ops_handler(proxy),
                npu_triton_codegen.V.set_graph_handler(graph),
                mock.patch.object(
                    npu_triton_codegen.NPUTritonCSEVariable,
                    "update_on_args",
                    record_update,
                ),
            ):
                via_proxy = proxy.masked(mask, body, 0.0)
            self.assertIn("masked", update_names)
            return via_proxy, body_result

        # Direct masked-load body (need_where=False) and explicit where body
        # (need_where=True) both preserve the union of mask and body facts.
        for target in ("load", "add"):
            with self.subTest(target=target):
                via_proxy, body_result = run_masked_via_proxy(
                    target, frozenset({"x1"})
                )
                if target == "load":
                    self.assertIs(via_proxy, body_result)
                self.assertEqual(
                    via_proxy._npu_axis_syms, frozenset({"x0", "x1"})
                )

        # An unknown (TOP) body result still fails safe to None through CSEProxy.
        via_proxy_top, _ = run_masked_via_proxy("load", None)
        self.assertIsNone(via_proxy_top._npu_axis_syms)

        # When both consumers are disabled, masked delegates to upstream where
        # and stays fail-safe TOP.
        with (
            torch._inductor.config.patch(
                {"test_configs.runtime_triton_shape_assert": False}
            ),
            ncfg.patch(select_extract_slice=False),
        ):
            via_proxy_off, _ = run_masked_via_proxy("add", frozenset({"x1"}))
            self.assertIsNone(via_proxy_off._npu_axis_syms)

    def test_axis_slots_expand_through_tree_node_mapping(self):
        # A fused axis owns no slot of its own; linearize records its split in
        # tree_node_mapping, so it must expand to the children's slots.
        kernel = _bare_kernel(
            range_trees=[
                SimpleNamespace(tree_node_mapping={"x0": x1 * 8 + x2}),
            ]
        )
        slot_of_name = {"x1": 0, "x2": 1}
        self.assertEqual(
            kernel._select_lane_axis_slots("x1", slot_of_name), frozenset({0})
        )
        self.assertEqual(
            kernel._select_lane_axis_slots("x0", slot_of_name), frozenset({0, 1})
        )
        # An axis that is neither a slot owner nor a mapped fusion is TOP.
        self.assertIsNone(kernel._select_lane_axis_slots("y0", slot_of_name))
        # A mapping onto an unplaceable child is TOP too.
        kernel.range_trees = [SimpleNamespace(tree_node_mapping={"x0": y0 * 8 + x2})]
        self.assertIsNone(kernel._select_lane_axis_slots("x0", slot_of_name))

    def test_spanned_slots_adds_the_pointer_broadcast_slots(self):
        kernel = _bare_kernel(range_trees=[SimpleNamespace(tree_node_mapping={})])
        slot_of_name = {"x0": 0, "x1": 1, "x2": 2}
        spanned = kernel._select_lane_spanned_slots

        # Axis facts alone.
        self.assertEqual(
            spanned({"value_axis_syms": frozenset({"x0"})}, 3, slot_of_name),
            frozenset({0}),
        )
        # An unknown fact fails safe.
        self.assertIsNone(spanned({"value_axis_syms": None}, 3, slot_of_name))
        # append_broadcast widens every non-1 slot of expand_shape, even where
        # the address itself does not vary.
        self.assertEqual(
            spanned(
                {
                    "value_axis_syms": frozenset({"x0"}),
                    "has_ptr_broadcast": True,
                    "ptr_expand_shape": ("XBLOCK", "YBLOCK", "1"),
                },
                3,
                slot_of_name,
            ),
            frozenset({0, 1}),
        )
        # A recorded shape of the wrong rank cannot be placed -> fail safe.
        self.assertIsNone(
            spanned(
                {
                    "value_axis_syms": frozenset({"x0"}),
                    "has_ptr_broadcast": True,
                    "ptr_expand_shape": ("XBLOCK", "1"),
                },
                3,
                slot_of_name,
            )
        )

    def test_other_mask_spans_inner_reads_the_recorded_term_facts(self):
        kernel = _bare_kernel(range_trees=[SimpleNamespace(tree_node_mapping={})])
        slot_of_name = {"x0": 0, "x1": 1}
        spans = kernel._select_lane_other_mask_spans_inner
        # The replaced inner mask is exempt; an outer term is fine.
        self.assertFalse(
            spans(
                {"mask_term_syms": {"x1mask": frozenset({"x1"}),
                                    "x0mask": frozenset({"x0"})}},
                1, "x1mask", slot_of_name,
            )
        )
        # Another term carrying the inner axis collides with the widened lane.
        self.assertTrue(
            spans(
                {"mask_term_syms": {"tmp2": frozenset({"x1"})}},
                1, "x1mask", slot_of_name,
            )
        )
        # So does an unknown term.
        self.assertTrue(
            spans({"mask_term_syms": {"tmp2": None}}, 1, "x1mask", slot_of_name)
        )

    def _sizes_of(self, kernel):
        """Run the rewrite with a capturing ``extract_slice`` and return the
        sizes list it was asked for."""
        seen = []

        def capture(x, offsets, sizes, strides):
            seen.append((sizes, strides))
            return "EXTRACT_SLICE"

        kernel.overrides = SimpleNamespace(extract_slice=capture)
        self._run_rewrite(kernel)
        return seen

    def test_case_b_sizes_follow_the_loaded_value(self):
        # Address carries x0 -> the value spans slot 0, which keeps its block.
        kernel, _ = self._case_b_kernel()
        self.assertEqual(self._sizes_of(kernel), [("[XBLOCK, YBLOCK]", "[1, 2]")])

        # Neither the address nor the mask mentions x0: the load is one element
        # wide on slot 0 and a later broadcast reaches the tile shape. Asking
        # extract_slice for XBLOCK rows there would read past the value.
        line = "tmp0 = tl.load(in_ptr0 + (2*x1), x1mask, other=0.0)"
        inner_only = _target(
            2, 2 * x1,
            value_axis_syms=frozenset({"x1"}),
            mask_term_syms={"x1mask": frozenset({"x1"})},
        )
        kernel = self._rewrite_kernel([line], {"tmp0": inner_only})
        self.assertEqual(self._sizes_of(kernel), [("[1, YBLOCK]", "[1, 2]")])

        # A temporary mask carrying only the outer axis spans slot 0, so the
        # value is XBLOCK wide there even though the address never mentions x0.
        outer_mask = _target(
            2, 2 * x1,
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={
                "x1mask": frozenset({"x1"}), "tmp0mask": frozenset({"x0"})
            },
        )
        kernel = self._rewrite_kernel(
            ["tmp1 = tl.load(in_ptr0 + (2*x1), tmp0mask & x1mask, other=0.0)"],
            {"tmp1": outer_mask},
        )
        self.assertEqual(self._sizes_of(kernel), [("[XBLOCK, YBLOCK]", "[1, 2]")])

        # A mask term other than the replaced inner one that spans the inner
        # slot (a derived predicate over x1, or a coarse xmask) collides with
        # the k*-wide lane mask -> bail out.
        for term_syms in (
            {"x1mask": frozenset({"x1"}), "tmp0mask": frozenset({"x1"})},
            {"x1mask": frozenset({"x1"}), "xmask": frozenset({"x0", "x1"})},
            {"x1mask": frozenset({"x1"}), "tmp0mask": None},
        ):
            with self.subTest(mask_term_syms=sorted(term_syms)):
                bad = _target(
                    2, 2 * x1,
                    value_axis_syms=frozenset({"x0", "x1"}),
                    mask_term_syms=term_syms,
                )
                bad_line = (
                    "tmp1 = tl.load(in_ptr0 + (2*x1), tmp0mask & x1mask, other=0.0)"
                )
                kernel = self._rewrite_kernel([bad_line], {"tmp1": bad})
                self.assertEqual(self._run_rewrite(kernel), bad_line)

        # Case B rebuilds the pointer from base + lane, so an address the
        # indexing() stage broadcast (append_broadcast) must bail out.
        bcast_line = (
            "tmp0 = tl.load(in_ptr0 + tl.broadcast_to(2*x1, [XBLOCK, YBLOCK]), "
            "x1mask, other=0.0)"
        )
        bcast = _target(
            2, 2 * x1,
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={"x1mask": frozenset({"x1"})},
            has_ptr_broadcast=True,
            ptr_expand_shape=("XBLOCK", "YBLOCK"),
        )
        kernel = self._rewrite_kernel([bcast_line], {"tmp0": bcast})
        self.assertEqual(self._run_rewrite(kernel), bcast_line)

    def test_case_a_sizes_follow_the_loaded_value(self):
        # Three slots so a select (inner axis absent) can still leave a middle
        # slot unspanned: the value's fact names x0 only.
        line = "tmp0 = tl.load(in_ptr0 + (8*x0), x0mask, other=0.0)"
        target = _target(
            4, 8 * x0,
            value_axis_syms=frozenset({"x0"}),
            mask_term_syms={"x0mask": frozenset({"x0"})},
        )
        kernel = self._rewrite_kernel_3d([line], {"tmp0": target})
        self.assertEqual(
            self._sizes_of(kernel), [("[XBLOCK, 1, 1]", "[1, 1, 1]")]
        )

    def test_case_a_temporary_outer_mask_preserves_outer_extent(self):
        # Regression for Blinkblade's review finding: a temporary mask carries
        # outer axis x1 without naming ``x1mask``; the loaded value is YBLOCK
        # wide on slot 1, so extract_slice must keep [XBLOCK, YBLOCK, 1] rather
        # than truncating slot 1 to width 1. Each case below is the fact
        # ``load()`` records for one of the three structural sources.
        cases = {
            # 1) indexing() broadcast the address to [XBLOCK, YBLOCK, 1].
            "ptr_broadcast": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0"}),
                mask_term_syms={"tmp_mask": frozenset({"x0"})},
                has_ptr_broadcast=True,
                ptr_expand_shape=("XBLOCK", "YBLOCK", "1"),
            ),
            # 2) a temporary mask over x1, with no x1mask anywhere.
            "temporary_mask": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0", "x1"}),
                mask_term_syms={"tmp_mask": frozenset({"x0", "x1"})},
            ),
            # 3) a loaded 2-D mask tensor: its own seeded fact carries x1.
            "loaded_mask": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0", "x1"}),
                mask_term_syms={
                    "tmp_mask": frozenset({"x0", "x1"}),
                    "x0mask": frozenset({"x0"}),
                },
            ),
        }
        line = "tmp0 = tl.load(in_ptr0 + (8*x0), tmp_mask, other=0.0)"
        for name, target in cases.items():
            with self.subTest(source=name):
                kernel = self._rewrite_kernel_3d([line], {"tmp0": target})
                self.assertEqual(
                    self._sizes_of(kernel), [("[XBLOCK, YBLOCK, 1]", "[1, 1, 1]")]
                )

        # A dynamic size symbol in the address (PR #49824 alignment) is
        # loop-invariant, so it neither adds a slot nor poisons the fact.
        ks0 = sympy.Symbol("ks0")
        dyn = _target(
            8, 8 * x0 + ks0,
            value_axis_syms=frozenset({"x0"}),
            mask_term_syms={"x0mask": frozenset({"x0"})},
        )
        kernel = self._rewrite_kernel_3d(
            ["tmp0 = tl.load(in_ptr0 + (8*x0 + ks0), x0mask, other=0.0)"],
            {"tmp0": dyn},
        )
        self.assertEqual(
            self._sizes_of(kernel), [("[XBLOCK, 1, 1]", "[1, 1, 1]")]
        )

    def test_case_a_unsafe_mask_broadcast_or_address_skips_rewrite(self):
        line = "tmp0 = tl.load(in_ptr0 + (8*x0), tmp_mask, other=0.0)"
        unsafe = {
            # 1) the value spans the inner slot x2 (temporary mask over x2):
            #    appending the lane vector there would collide.
            "mask_spans_inner": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0", "x2"}),
                mask_term_syms={"tmp_mask": frozenset({"x0", "x2"})},
            ),
            # 2) a coarse tree mask spans every slot, inner included.
            "coarse_tree_mask": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0", "x1", "x2"}),
                mask_term_syms={"xmask": frozenset({"x0", "x1", "x2"})},
            ),
            # 3) the pointer broadcast reaches the inner block.
            "ptr_broadcast_inner": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0"}),
                mask_term_syms={"x0mask": frozenset({"x0"})},
                has_ptr_broadcast=True,
                ptr_expand_shape=("XBLOCK", "YBLOCK", "ZBLOCK"),
            ),
            # 4) an unknown mask term poisoned the value's fact (TOP).
            "unknown_mask": _target(
                8, 8 * x0,
                value_axis_syms=None,
                mask_term_syms={"opaque_mask": None},
            ),
            # 5) a foreign axis that owns no tensor slot of this kernel.
            "foreign_axis": _target(
                8, 8 * x0 + y0,
                value_axis_syms=frozenset({"x0", "y0"}),
                mask_term_syms={"x0mask": frozenset({"x0"})},
            ),
            # 6) a recorded pointer shape of the wrong rank cannot be placed.
            "ptr_shape_rank_mismatch": _target(
                8, 8 * x0,
                value_axis_syms=frozenset({"x0"}),
                mask_term_syms={"x0mask": frozenset({"x0"})},
                has_ptr_broadcast=True,
                ptr_expand_shape=("XBLOCK", "1"),
            ),
        }
        for name, target in unsafe.items():
            with self.subTest(case=name):
                kernel = self._rewrite_kernel_3d([line], {"tmp0": target})
                self.assertEqual(self._run_rewrite(kernel), line)

    # -- end to end: the safe path keeps the optimization ------------------
    def test_safe_path_rewrites_a_real_graph(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        def fn(t):
            return t[:, ::2] + 1.0

        x = torch.randn(64, 256, device="npu")
        compiled = torch.compile(fn, options={"npu_backend": "triton_experimental"})
        actual, codes = run_and_get_code(compiled, x)
        source = "\n".join(codes)
        self.assertIn("extract_slice(", source)
        self.assertIn("_es_sfull", source)
        torch.testing.assert_close(actual, fn(x))

    def test_strided_slice_k4_k8_are_numerically_correct(self):
        # Regression for the stride>2 extract_slice mis-lowering: 3.2.x came
        # back with the contiguous lanes, so a k=4/8 slice silently read the
        # wrong elements. Where the backend honours the stride the widened
        # rewrite must stay correct; where it does not, the plain stride-k
        # gather must be used. Either way the values must match eager.
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        from torch_npu._inductor.triton_experimental.compat import (
            IS_TRITON_36_PLUS,
        )

        for k in (4, 8):
            with self.subTest(k=k):
                def fn(t, k=k):
                    return t[:, ::k] + 1.0

                x = torch.arange(8 * 64, dtype=torch.float32, device="npu").reshape(8, 64)
                compiled = torch.compile(
                    fn, options={"npu_backend": "triton_experimental"}
                )
                actual, codes = run_and_get_code(compiled, x)
                source = "\n".join(codes)
                # An empty capture must fail here, not pass the "rewrite off" branch vacuously.
                self.assertTrue(source, "run_and_get_code captured no source")
                # The rewrite is only allowed where the backend honours stride>2.
                if IS_TRITON_36_PLUS:
                    self.assertIn("_es_sfull", source)
                else:
                    self.assertNotIn("_es_sfull", source)
                torch.testing.assert_close(actual, fn(x))

    def test_broadcast_mask_reduction_matches_eager(self):
        # A masked reduction broadcasts the mask over the outer axis, so the
        # mask load's address and mask both omit it and the loaded value is one
        # row. Sizing extract_slice from the kernel tile instead read past that
        # row, so every output row but the first held foreign data. The shape /
        # dtype assert configs are what the OpInfo suite runs with and what
        # puts this load on the rewritten path.
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        def fn(t, mask):
            return torch.masked.sum(t, dim=-1, mask=mask)

        t = torch.arange(1, 13, dtype=torch.int32, device="npu").reshape(3, 2, 1, 2)
        mask = torch.tensor(
            [[[True, False]], [[False, True]]], device="npu"
        ).reshape(2, 1, 2)
        expected = fn(t, mask)
        with torch._inductor.config.patch(
            {
                "test_configs.runtime_triton_dtype_assert": True,
                "test_configs.runtime_triton_shape_assert": True,
            }
        ):
            compiled = torch.compile(
                fn, options={"npu_backend": "triton_experimental"}
            )
            actual = compiled(t, mask)
        self.assertEqual(actual.cpu().tolist(), expected.cpu().tolist())


    def test_broadcast_mask_norm_matches_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        def fn(t, mask):
            return torch.masked.norm(t, 2.0, dim=-1, mask=mask)

        t = torch.arange(1, 13, dtype=torch.float32, device="npu").reshape(3, 2, 1, 2)
        mask = torch.tensor([[[[True, False]], [[True, True]]]], device="npu")
        expected = fn(t, mask)
        with torch._inductor.config.patch(
            {
                "test_configs.runtime_triton_dtype_assert": True,
                "test_configs.runtime_triton_shape_assert": True,
            }
        ):
            compiled = torch.compile(
                fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
            )
            actual = compiled(t, mask)
        torch.testing.assert_close(actual.cpu(), expected.cpu())

    def test_temporary_outer_mask_extract_slice_executes_correctly(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        # NOT a capability gate: the rewrite emits ``extract_slice``, so an NPU
        # environment whose triton-ascend cannot provide it is a real gap in
        # the optimization, not a case to skip over. Fail loudly instead.
        self.assertIsNotNone(
            _repro_temp_outer_mask_kernel,
            "triton.language.extra.cann.extension.extract_slice is missing; "
            "the select-lane rewrite it emits cannot run in this environment",
        )

        # Verify the rewrite computes width 8 (not 1) for slot 1 when a
        # temporary mask carries the outer axis, and execute the resulting
        # extract_slice geometry on NPU against the unrewritten load.
        lines = [
            "tmp_mask = (x0 < 4) & ((x1 % 2) == 0)",
            "tmp0 = tl.load(in_ptr0 + tl.broadcast_to(8*x0, [4, 8, 1]), tmp_mask, other=0.0)",
        ]
        target = _target(
            8, 8 * x0,
            value_axis_syms=frozenset({"x0", "x1"}),
            mask_term_syms={"tmp_mask": frozenset({"x0", "x1"})},
        )
        kernel = self._rewrite_kernel_3d(lines, {"tmp0": target})
        kernel.range_trees[0].node_block_constexpr = {
            "x0": "4", "x1": "8", "x2": "1",
        }
        seen = self._sizes_of(kernel)
        self.assertEqual(seen, [("[4, 8, 1]", "[1, 1, 1]")])
        emitted_width = ast.literal_eval(seen[0][0])[1]

        src = torch.arange(1, 33, dtype=torch.float32, device="npu")
        ref = torch.empty((4, 8), dtype=torch.float32, device="npu")
        out = torch.empty((4, 8), dtype=torch.float32, device="npu")
        _repro_temp_outer_mask_kernel[(1,)](src, ref, 0)
        _repro_temp_outer_mask_kernel[(1,)](src, out, emitted_width)
        expected = torch.tensor(
            [[row, 0.0] * 4 for row in (1.0, 9.0, 17.0, 25.0)]
        )
        self.assertEqual(ref.cpu().tolist(), expected.tolist())
        self.assertEqual(out.cpu().tolist(), expected.tolist())

    def test_padded_selected_broadcast_matches_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        def fn(a, b):
            s = a[:, 0].view(4, 1, 1).expand(4, 6, 8)
            p = F.pad(s, (0, 0, 1, 1), value=0.0)
            return p + b

        a = torch.arange(1, 33, dtype=torch.float32, device="npu").reshape(4, 8)
        b = torch.zeros((4, 8, 8), dtype=torch.float32, device="npu")
        expected = fn(a, b)
        compiled = torch.compile(
            fn, options={"npu_backend": "triton_experimental"}
        )
        actual = compiled(a, b)
        torch.testing.assert_close(actual.cpu(), expected.cpu())

    def test_row_independent_weight_load_slices_to_unit_issue_6369(self):
        """A row-independent load must not ask ``extract_slice`` for the row tile.

        Issue #6369: in an rms_norm + grouped ``amax`` graph the weight load's
        address carries no ``x1`` term, so the tile it loads is broadcast along
        ``x1`` (extent 1), yet the rewrite asked ``extract_slice`` for
        ``real_block_x1`` rows. With a 2-row x1 tile the odd lanes read past the
        tile and returned undefined values (8188 of 16384 outputs wrong, all on
        odd rows). The sizes must follow the loaded value: keep an axis only
        when the value really spans it.

        The oracle does not read the literal text of the load line. It parses
        each rewritten ``tl.load`` call with balanced parentheses (calls may be
        folded over several lines) and expands the CSE temporaries used by the
        address, the mask terms and ``other``, so an axis carried indirectly by
        a mask still counts as spanned, matching the ``value_axis_syms``
        contract the production rewrite implements. Loads are then classified
        as x1-varying or row-independent, and each row-independent load must
        differ from an x1-varying one in exactly one slot -- the x1 slot -- and
        take ``1`` there. The test also requires both classes to exist, so the
        issue shape silently dropping out of coverage fails here instead of
        passing vacuously.
        """
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        B, D, G = 32, 1024, 2

        def fn(x, weight):
            y = F.rms_norm(x, (D,), weight)
            return y.view(B, D // G, G).abs().amax(dim=-1) * 2

        torch.manual_seed(0)
        x = torch.randn(B, D, device="npu", dtype=torch.bfloat16)
        w = torch.randn(D, device="npu", dtype=torch.bfloat16)
        expected = fn(x, w).float()

        with torch._inductor.config.patch(
            {
                "split_reductions": False,
                "triton.nested_reduction": False,
                "loop_ordering_after_fusion": True,
                "triton.persistent_reductions": False,
                "triton.cooperative_reductions": False,
            }
        ):
            compiled = torch.compile(
                fn, options={"npu_backend": "triton_experimental"}
            )
            actual, codes = run_and_get_code(compiled, x, w)
        torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)

        source = "\n".join(codes)

        def _call_args(open_paren):
            """Text between the parentheses opening at ``open_paren``."""
            depth = 0
            for idx in range(open_paren, len(source)):
                if source[idx] == "(":
                    depth += 1
                elif source[idx] == ")":
                    depth -= 1
                    if depth == 0:
                        return source[open_paren + 1:idx]
            self.fail("unbalanced parenthesis in the generated kernel")

        def _split_top_level(args):
            parts, depth, start = [], 0, 0
            for idx, ch in enumerate(args):
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == "," and depth == 0:
                    parts.append(args[start:idx])
                    start = idx + 1
            parts.append(args[start:])
            return [part.strip() for part in parts]

        # Single-line CSE definitions: addresses and mask terms may be hoisted
        # into a temporary, so the axis facts must be resolved through them.
        defs = dict(re.findall(r"^[ \t]*(\w+) = (.+)$", source, re.MULTILINE))

        def _axes(text, depth=0):
            axes = set(
                re.findall(
                    r"(?<![A-Za-z0-9_])([xyz]\d+)(?:offset|index)?(?![A-Za-z0-9_])",
                    text,
                )
            )
            if depth >= 5:
                return axes
            names = set(
                re.findall(r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)(?![A-Za-z0-9_(])", text)
            )
            for name in names:
                if name in defs:
                    axes |= _axes(defs[name], depth + 1)
            return axes

        loads = {}
        for match in re.finditer(r"(_es_sfull\d+) = tl\.load\(", source):
            loads[match.group(1)] = _call_args(match.end() - 1)
        slices = {}
        for match in re.finditer(r"extract_slice\((_es_sfull\d+),", source):
            args = _split_top_level(_call_args(source.index("(", match.start())))
            sizes = [tok.strip() for tok in args[2].strip("[]").split(",")]
            slices[match.group(1)] = sizes

        self.assertTrue(
            slices,
            "the select-lane rewrite did not fire; the graph no longer covers "
            "the issue #6369 shape",
        )
        self.assertEqual(
            set(loads), set(slices), "every rewritten load must still be a tl.load"
        )

        unit_loads, x1_loads = {}, {}
        for var, sizes in slices.items():
            target = x1_loads if "x1" in _axes(loads[var]) else unit_loads
            target[var] = sizes
        self.assertTrue(
            unit_loads,
            "no row-independent load was rewritten; the issue #6369 half of the "
            "coverage is gone",
        )
        self.assertTrue(
            x1_loads,
            "no rewritten load references x1; the x1-varying half of the coverage "
            "is gone",
        )

        def _diffs(left, right):
            if len(left) != len(right):
                return None
            return [i for i, (a, b) in enumerate(zip(left, right)) if a != b]

        for var, sizes in unit_loads.items():
            matched = False
            for real_sizes in x1_loads.values():
                diffs = _diffs(sizes, real_sizes)
                if diffs is None or len(diffs) != 1:
                    continue
                # The row-independent load differs only in the x1 slot, and that
                # slot must be unit: any other answer means the rewrite asked
                # extract_slice for the row tile again.
                if sizes[diffs[0]] == "1":
                    matched = True
                    break
            self.assertTrue(
                matched,
                f"{var} sizes {sizes} do not differ from an x1-varying load's "
                f"sizes {list(x1_loads.values())} only by unitizing the x1 slot",
            )


if __name__ == "__main__":
    run_tests()
