# Copyright (c) 2026 Huawei Technologies Co., Ltd
"""Targeted regression tests for degenerate constant-index scalar loads.

Covers:
1. ``_npu_numel_is_one`` literal fast path without an active graph handler and
   guard-aware symbolic parity between ``_npu_kernel_is_degenerate`` and the
   constant overrides.
2. ``_npu_format_masked_load_other`` (explicit ``False``, ``0``, non-zero
   fills, and ``None``) plus negative controls on the variable-bound kernel
   source validators.
3. Unmasked constant-index loads in degenerate reduction kernels (pointwise
   extents all 1, non-unit reduction axis) with variable-bound rank-0 shape
   assertions traced from the target load variable.
4. Masked constant-index loads in degenerate reduction and pointwise kernels
   emitting masked ``tl.load`` directly (no unmasked OOB load, no ``[1]``
   broadcast) for both scalar and vector masks, with variable-bound mask,
   ``other``, and shape assertions.
5. Non-degenerate masked constant-index loads remaining unaffected.

Importing the production Inductor backend mutates process-global registry
state, so each case executes in a fresh subprocess.
"""

import contextlib
import os
import re
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F

import torch_npu  # noqa: F401


def _split_triton_kernels(source):
    starts = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^def (triton_\w+)\(", source, re.M)
    ]
    kernels = []
    for idx, (pos, name) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(source)
        kernels.append((name, source[pos:end]))
    return kernels


_UNMASKED_CONST_LOAD_RE = re.compile(
    r"^\s*(tmp\d+)\s*=\s*\(?tl\.load\(\s*\w+\s*\+\s*(?:\((-?\d+)\)|(-?\d+))\s*\)",
    re.M,
)

_MASKED_SCALAR_CONST_LOAD_RE = re.compile(
    r"^\s*(tmp\d+)\s*=\s*\(?tl\.load\(\s*\w+\s*\+\s*(?:\((-?\d+)\)|(-?\d+))\s*,\s*"
    r"([^,]+?)\s*,\s*other=([^,)]+)\)",
    re.M,
)

_MASKED_VECTOR_CONST_LOAD_RE = re.compile(
    r"^\s*(tmp\d+)\s*=\s*\(?tl\.load\(\s*\w+\s*\+\s*(?:\(\s*tl\.full\(\s*"
    r"([^,]+?)\.shape\s*,\s*(-?\d+)\s*,\s*tl\.int(?:32|64)\s*\)\s*\)|"
    r"tl\.full\(\s*([^,]+?)\.shape\s*,\s*(-?\d+)\s*,\s*tl\.int(?:32|64)\s*\))\s*,\s*"
    r"([^,]+?)\s*,\s*other=([^,)]+)\)",
    re.M,
)

_ASSIGN_RE = re.compile(r"^\s*(tmp\d+)\s*=\s*(.+)$", re.M)


def _extract_shape_assert_expr(body, var_name):
    """Return the normalized shape-assertion expression for ``var_name``, or None."""
    pat = re.compile(
        rf"^\s*tl\.static_assert\((.*?\b{re.escape(var_name)}\.shape\b.*)\)\s*$",
        re.M,
    )
    m = pat.search(body)
    if m is None:
        return None
    return m.group(1).replace(f"{var_name}.shape", "<VAR>.shape")


def _find_unmasked_const_loads(body):
    return [
        (var_name, off_p or off_b)
        for var_name, off_p, off_b in _UNMASKED_CONST_LOAD_RE.findall(body)
    ]


def _collect_scalar_consumers(body, var_name, *, max_hops=2):
    """Collect ``var_name`` and its bounded non-broadcast consumers (up to ``max_hops``)."""
    assigns = _ASSIGN_RE.findall(body)
    seen = {var_name}
    ordered = [var_name]
    frontier = [var_name]
    for _ in range(max_hops):
        next_frontier = []
        for cur in frontier:
            cur_pat = re.compile(rf"\b{re.escape(cur)}\b")
            for lhs, rhs in assigns:
                if lhs in seen:
                    continue
                if "tl.broadcast_to(" in rhs or "tl.full(" in rhs:
                    continue
                if cur_pat.search(rhs):
                    seen.add(lhs)
                    ordered.append(lhs)
                    next_frontier.append(lhs)
        if not next_frontier:
            break
        frontier = next_frontier
    return ordered


def _assert_unmasked_const_loads_rank0(testcase, body):
    loads = _find_unmasked_const_loads(body)
    testcase.assertTrue(
        loads,
        f"expected unmasked constant-index scalar load:\n{body}",
    )
    rank0_bound_loads = []
    for var_name, _offset in loads:
        testcase.assertNotRegex(
            body,
            rf"tl\.broadcast_to\({re.escape(var_name)},\s*\[1\]\)",
            f"unexpected [1] scalar broadcast for {var_name}:\n{body}",
        )
        # Upstream emits shape asserts on compute ops rather than tl.load
        # lines in loads/body. If the load itself carries a shape assert, it
        # must be rank-0; otherwise a <=2-hop non-broadcast consumer must carry
        # a shape assert (which is rank-0 for scalar ops like running_mean * 0.9,
        # or higher-rank when directly fused into a 2D reduction expression like
        # normalized_x * weight). Across the kernel, at least one scalar load
        # must bind to an actual rank-0 shape assert.
        own_assert = _extract_shape_assert_expr(body, var_name)
        if own_assert is not None:
            testcase.assertEqual(
                own_assert,
                "len(<VAR>.shape) == 0",
                f"unmasked constant load {var_name} asserted non-zero rank "
                f"{own_assert!r}:\n{body}",
            )
            rank0_bound_loads.append(var_name)
            continue
        consumers = _collect_scalar_consumers(body, var_name, max_hops=2)[1:]
        consumer_asserts = [
            expr
            for candidate in consumers
            if (expr := _extract_shape_assert_expr(body, candidate)) is not None
        ]
        testcase.assertTrue(
            consumer_asserts,
            f"missing shape assert bound to {var_name} or its <=2-hop "
            f"non-broadcast consumers {consumers}:\n{body}",
        )
        if "len(<VAR>.shape) == 0" in consumer_asserts:
            rank0_bound_loads.append(var_name)
    testcase.assertTrue(
        rank0_bound_loads,
        f"expected at least one unmasked constant load in {[v for v, _ in loads]} "
        f"to bind a rank-0 shape assert:\n{body}",
    )
    return loads


def _assert_masked_const_loads_safe(
    testcase,
    body,
    *,
    expected_other,
    expect_vector_mask,
    shape_assert,
    expected_offsets=None,
):
    unmasked = _find_unmasked_const_loads(body)
    testcase.assertEqual(
        unmasked,
        [],
        f"found unmasked constant-index tl.load (OOB risk): {unmasked}\n{body}",
    )
    if expect_vector_mask:
        matches = [
            (var_name, sb1 or sb2, off1 or off2, mask_expr, other_expr)
            for var_name, sb1, off1, sb2, off2, mask_expr, other_expr in _MASKED_VECTOR_CONST_LOAD_RE.findall(
                body
            )
        ]
    else:
        matches = [
            (var_name, off1 or off2, mask_expr, other_expr)
            for var_name, off1, off2, mask_expr, other_expr in _MASKED_SCALAR_CONST_LOAD_RE.findall(
                body
            )
        ]
    testcase.assertTrue(
        matches,
        f"expected masked constant-index tl.load "
        f"(vector={expect_vector_mask}, other={expected_other}):\n{body}",
    )

    seen_offsets = set()
    for match in matches:
        if expect_vector_mask:
            var_name, shape_base, offset_s, mask_expr, other_expr = match
            expected_base = (
                mask_expr.strip()
                if mask_expr.strip().isidentifier()
                else f"({mask_expr.strip()})"
            )
            testcase.assertEqual(
                shape_base.strip(),
                expected_base,
                f"pointer broadcast shape {shape_base!r} does not match "
                f"mask {mask_expr!r} for {var_name}:\n{body}",
            )
        else:
            var_name, offset_s, mask_expr, other_expr = match
        seen_offsets.add(int(offset_s))
        testcase.assertEqual(
            other_expr.strip(),
            expected_other,
            f"unexpected other={other_expr!r} (expected {expected_other!r}) "
            f"for {var_name}:\n{body}",
        )
        testcase.assertNotRegex(
            body,
            rf"tl\.broadcast_to\({re.escape(var_name)},\s*\[1\]\)",
            f"masked constant load {var_name} emitted [1] broadcast:\n{body}",
        )
        if shape_assert:
            var_shape_assert = _extract_shape_assert_expr(body, var_name)
            if expect_vector_mask:
                mask_id = mask_expr.strip()
                testcase.assertIsNotNone(
                    var_shape_assert,
                    f"missing vector shape assert bound to {var_name}:\n{body}",
                )
                testcase.assertNotEqual(
                    var_shape_assert,
                    "len(<VAR>.shape) == 0",
                    f"vector-masked load {var_name} asserted rank 0:\n{body}",
                )
                if mask_id.isidentifier():
                    mask_shape_assert = _extract_shape_assert_expr(body, mask_id)
                    testcase.assertEqual(
                        var_shape_assert,
                        mask_shape_assert,
                        f"masked load {var_name} shape assert "
                        f"{var_shape_assert!r} != mask {mask_id} shape assert "
                        f"{mask_shape_assert!r}:\n{body}",
                    )
            else:
                if var_shape_assert is None:
                    # Inner tl.load inside ops.masked(need_where=True) only
                    # receives a dtype assert directly; verify a bounded
                    # non-broadcast compute consumer carries the rank-0 assert.
                    bound_consumers = _collect_scalar_consumers(
                        body, var_name, max_hops=2
                    )[1:]
                    has_consumer_rank0 = any(
                        _extract_shape_assert_expr(body, c)
                        == "len(<VAR>.shape) == 0"
                        for c in bound_consumers
                    )
                    testcase.assertTrue(
                        has_consumer_rank0,
                        f"missing rank-0 shape assert bound to {var_name} or "
                        f"its <=2-hop non-broadcast consumers {bound_consumers}:\n{body}",
                    )
                else:
                    testcase.assertEqual(
                        var_shape_assert,
                        "len(<VAR>.shape) == 0",
                        f"unexpected shape assert bound to {var_name} "
                        f"(got {var_shape_assert!r}):\n{body}",
                    )

    if expected_offsets is not None:
        testcase.assertTrue(
            set(expected_offsets).issubset(seen_offsets),
            f"expected offsets {sorted(expected_offsets)} in masked loads, "
            f"got {sorted(seen_offsets)}:\n{body}",
        )
    return matches


def _isolated_cases():
    class _IsolatedCases(unittest.TestCase):
        def _compile(self, fn, args, *, shape_assert=True, fullgraph=True):
            import torch._dynamo.config as dynamo_config
            from torch._dynamo import reset
            from torch._inductor import config as inductor_config
            from torch._inductor.utils import run_and_get_code

            reset()
            self.addCleanup(reset)
            with contextlib.ExitStack() as stack:
                if hasattr(dynamo_config, "implicit_fallbacks"):
                    stack.enter_context(
                        dynamo_config.patch(implicit_fallbacks=False)
                    )
                if hasattr(inductor_config, "implicit_fallbacks"):
                    stack.enter_context(
                        inductor_config.patch(implicit_fallbacks=False)
                    )
                stack.enter_context(
                    inductor_config.patch(
                        {
                            "force_disable_caches": True,
                            "test_configs.runtime_triton_shape_assert": shape_assert,
                            "test_configs.runtime_triton_dtype_assert": shape_assert,
                        }
                    )
                )
                compiled = torch.compile(
                    fn,
                    fullgraph=fullgraph,
                    options={"npu_backend": "triton_experimental"},
                )
                out, codes = run_and_get_code(compiled, *args)
            if isinstance(codes, str):
                codes = [codes]
            return out, "\n".join(codes)

        def test_numel_is_one_literal_fast_path_without_graph(self):
            import sympy
            from torch._dynamo.source import ConstantSource
            from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                _npu_numel_is_one,
            )

            self.assertTrue(_npu_numel_is_one(1))
            self.assertTrue(_npu_numel_is_one(sympy.Integer(1)))
            self.assertFalse(_npu_numel_is_one(0))
            self.assertFalse(_npu_numel_is_one(8))
            self.assertFalse(_npu_numel_is_one(sympy.Integer(64)))

            # Without an active V.graph handler, symbolic extents fail closed.
            se = ShapeEnv()
            sym = se.create_symbol(
                8, ConstantSource("y_nograph"), dynamic_dim=DimDynamic.DYNAMIC
            )
            self.assertFalse(_npu_numel_is_one(sym))

        def test_degenerate_predicate_symbolic_guard_and_constant_parity(self):
            from types import SimpleNamespace

            import sympy
            from torch._dynamo.source import ConstantSource
            from torch._inductor.sizevars import SizeVarAllocator
            from torch._inductor.virtualized import V
            from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                NPUTritonKernelOverrides,
                _npu_kernel_is_degenerate,
                _npu_wide_int_constant,
            )

            se = ShapeEnv()
            sym_one = se.create_symbol(
                1,
                ConstantSource("x_unit"),
                dynamic_dim=DimDynamic.DYNAMIC,
                do_not_specialize_zero_one=True,
            )
            self.assertTrue(bool(se.evaluate_expr(sympy.Eq(sym_one, 1))))
            self.assertFalse(bool(sym_one == 1))
            sym_other = se.create_symbol(
                8,
                ConstantSource("x_dyn"),
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            sv = SizeVarAllocator(se)

            def make_tree(numel, is_reduction, tensor_dim=0):
                return SimpleNamespace(
                    numel=numel,
                    is_reduction=is_reduction,
                    tensor_dim=tensor_dim,
                )

            class _FakeCSE:
                def generate(self, _buf, expr, *, dtype=None, shape=None, **_kw):
                    return SimpleNamespace(expr=expr, dtype=dtype, shape=shape)

            def make_kernel(pw_numels, rd_numels):
                return SimpleNamespace(
                    range_trees=[make_tree(n, False, 0) for n in pw_numels]
                    + [make_tree(n, True, 1) for n in rd_numels],
                    triton_tensor_ndim=lambda: 2,
                    cse=_FakeCSE(),
                    compute=[],
                    _npu_int64_exempt=False,
                    _npu_has_wide_i64_const=False,
                )

            cases = [
                ([sympy.Integer(1)], [sympy.Integer(64)], True),
                ([sym_one], [sympy.Integer(64)], True),
                ([sympy.Integer(8)], [sympy.Integer(64)], False),
                ([sym_other], [sympy.Integer(64)], False),
            ]
            graph = SimpleNamespace(sizevars=sv)
            with V.set_graph_handler(graph):
                for pw, rd, expected in cases:
                    kernel = make_kernel(pw, rd)
                    self.assertEqual(_npu_kernel_is_degenerate(kernel), expected)
                    with V.set_kernel_handler(kernel):
                        const_var = NPUTritonKernelOverrides.constant(
                            1.0, torch.float32
                        )
                        wide_var = _npu_wide_int_constant(2**40)
                    if expected:
                        self.assertEqual(const_var.shape, ())
                        self.assertEqual(wide_var.shape, ())
                    else:
                        self.assertIsInstance(const_var, str)
                        self.assertIn("tl.full([1, 1],", const_var)
                        self.assertEqual(wide_var.shape, (1, 1))

        def test_masked_load_other_formatting_and_validator_negative_controls(self):
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                _npu_format_masked_load_other,
            )

            self.assertEqual(
                _npu_format_masked_load_other(False, torch.bool), "False"
            )
            self.assertEqual(
                _npu_format_masked_load_other(True, torch.bool), "True"
            )
            self.assertEqual(
                _npu_format_masked_load_other(0, torch.bool), "False"
            )
            self.assertEqual(
                _npu_format_masked_load_other(None, torch.bool), "False"
            )
            self.assertEqual(
                _npu_format_masked_load_other(0, torch.int32), "0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(0.0, torch.int32), "0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(False, torch.int32), "0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(7, torch.int64), "7"
            )
            self.assertEqual(
                _npu_format_masked_load_other(None, torch.int32), "0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(0, torch.float32), "0.0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(0.0, torch.float16), "0.0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(5.0, torch.float32), "5.0"
            )
            self.assertEqual(
                _npu_format_masked_load_other(None, torch.float32), "0.0"
            )
            self.assertIn(
                "-inf",
                _npu_format_masked_load_other(float("-inf"), torch.float32),
            )

            # Negative control 1: unrelated tmp99 rank-0 assert must NOT satisfy
            # a missing rank-0 assert on tmp11 or its direct consumer tmp12.
            bad_bn_body = (
                "    tmp99 = tl.full([], 1.0, tl.float32)\n"
                "    tl.static_assert(len(tmp99.shape) == 0)\n"
                "    tmp11 = tl.load(in_ptr0 + (0))\n"
                "    tmp12 = tmp11 * tmp99\n"
            )
            with self.assertRaises(AssertionError):
                _assert_unmasked_const_loads_rank0(self, bad_bn_body)

            # Negative control 2: unmasked OOB load followed by tl.where (the
            # prior unsafe emission) must be rejected even if tl.where exists.
            bad_oob_body = (
                "    tmp6 = tl.load(in_ptr0 + (-1))\n"
                "    tmp7 = tl.where(tmp5, tmp6, 5.0)\n"
                "    tl.static_assert(len(tmp7.shape) == 0)\n"
            )
            with self.assertRaises(AssertionError):
                _assert_masked_const_loads_safe(
                    self,
                    bad_oob_body,
                    expected_other="5.0",
                    expect_vector_mask=False,
                    shape_assert=True,
                )

            # Negative control 3: vector-masked load missing its variable-bound
            # vector shape assertion must fail when shape_assert=True.
            bad_vec_shape_body = (
                "    tl.static_assert((len(tmp3.shape) == 1) and (tmp3.shape[0] == real_block_r0_0))\n"
                "    tmp4 = tl.load(in_ptr0 + (tl.full(tmp3.shape, 0, tl.int32)), tmp3, other=5.0)\n"
                "    tl.static_assert(len(tmp99.shape) == 0)\n"
            )
            with self.assertRaises(AssertionError):
                _assert_masked_const_loads_safe(
                    self,
                    bad_vec_shape_body,
                    expected_other="5.0",
                    expect_vector_mask=True,
                    shape_assert=True,
                )

            # Negative control 4: wrong other value must fail.
            bad_other_body = (
                "    tmp6 = (tl.load(in_ptr0 + (-1), tmp5, other=True) != 0)\n"
                "    tl.static_assert(len(tmp6.shape) == 0)\n"
            )
            with self.assertRaises(AssertionError):
                _assert_masked_const_loads_safe(
                    self,
                    bad_other_body,
                    expected_other="False",
                    expect_vector_mask=False,
                    shape_assert=True,
                )

            # Negative control 5: masked scalar load missing rank-0 assert on
            # both itself and its <=2-hop consumer must fail even if tmp99 has one.
            bad_masked_rank0_body = (
                "    tmp99 = tl.full([], 2.0, tl.float32)\n"
                "    tl.static_assert(len(tmp99.shape) == 0)\n"
                "    tmp6 = tl.load(in_ptr0 + (-1), tmp5, other=0.0)\n"
                "    tmp8 = tmp6 * tmp99\n"
            )
            with self.assertRaises(AssertionError):
                _assert_masked_const_loads_safe(
                    self,
                    bad_masked_rank0_body,
                    expected_other="0.0",
                    expect_vector_mask=False,
                    shape_assert=True,
                )

            # Positive control (BN mixed scalar + 2D consumers): tmp8 binds a
            # rank-0 consumer while tmp26 feeds a 2D reduction expression whose
            # consumer carries a 2D shape assert.
            ok_mixed_bn_body = (
                "    tmp8 = tl.load(in_ptr1 + (0))\n"
                "    tmp9 = tl.full([], 0.9, tl.float32)\n"
                "    tmp10 = tmp8 * tmp9\n"
                "    tl.static_assert(len(tmp10.shape) == 0)\n"
                "    tmp26 = tl.load(in_ptr2 + (0))\n"
                "    tmp27 = tmp25 * tmp26\n"
                "    tl.static_assert(((len(tmp27.shape) == 2) and (tmp27.shape[0] == R0_BLOCK)) and (tmp27.shape[1] == 1))\n"
            )
            _assert_unmasked_const_loads_rank0(self, ok_mixed_bn_body)

            # Positive control (2-hop non-broadcast consumer): rank-0 assert on
            # a 2-hop non-broadcast consumer must pass.
            ok_2hop_bn_body = (
                "    tmp26 = tl.load(in_ptr0 + (0))\n"
                "    tmp27 = tmp26.to(tl.float32)\n"
                "    tmp28 = tmp27 * 0.1\n"
                "    tl.static_assert(len(tmp28.shape) == 0)\n"
            )
            _assert_unmasked_const_loads_rank0(self, ok_2hop_bn_body)

            # Negative control 6: rank-0 assert across a broadcast_to node,
            # beyond the 2-hop bound, or with zero rank-0 bound loads must fail.
            bad_bcast_hop_body = (
                "    tmp26 = tl.load(in_ptr0 + (0))\n"
                "    tmp27 = tl.broadcast_to(tmp26, [8])\n"
                "    tmp28 = tmp27 * 0.1\n"
                "    tl.static_assert(len(tmp28.shape) == 0)\n"
            )
            with self.assertRaises(AssertionError):
                _assert_unmasked_const_loads_rank0(self, bad_bcast_hop_body)

            bad_3hop_body = (
                "    tmp26 = tl.load(in_ptr0 + (0))\n"
                "    tmp27 = tmp26.to(tl.float32)\n"
                "    tmp28 = tmp27 + 1.0\n"
                "    tmp29 = tmp28 * 0.1\n"
                "    tl.static_assert(len(tmp29.shape) == 0)\n"
            )
            with self.assertRaises(AssertionError):
                _assert_unmasked_const_loads_rank0(self, bad_3hop_body)

            bad_no_rank0_any_body = (
                "    tmp26 = tl.load(in_ptr2 + (0))\n"
                "    tmp27 = tmp25 * tmp26\n"
                "    tl.static_assert(((len(tmp27.shape) == 2) and (tmp27.shape[0] == R0_BLOCK)) and (tmp27.shape[1] == 1))\n"
            )
            with self.assertRaises(AssertionError):
                _assert_unmasked_const_loads_rank0(self, bad_no_rank0_any_body)

            # Version-guard control: _npu_load_degenerate_masked_constant must
            # only forward allow_reduction_invariant_indexing when supported.
            import unittest.mock as mock
            from types import SimpleNamespace
            import sympy
            from torch_npu._inductor.triton_experimental.codegen import (
                triton as npu_triton,
            )

            for supported in (False, True):
                seen_kwargs = []

                def _fake_indexing(_index, **kwargs):
                    seen_kwargs.append(kwargs)
                    return None

                stub = SimpleNamespace(
                    _npu_linearize=True,
                    _load_mask=SimpleNamespace(mask_axioms=()),
                    range_trees=[],
                    triton_tensor_ndim=lambda: 0,
                    indexing=_fake_indexing,
                )
                with (
                    mock.patch.object(
                        npu_triton,
                        "_SUPPORTS_REDUCTION_INVARIANT_INDEXING",
                        supported,
                    ),
                    mock.patch.object(
                        npu_triton,
                        "should_unwrap_unspec_arg",
                        return_value=False,
                    ),
                ):
                    npu_triton.NPUTritonKernel._npu_load_degenerate_masked_constant(
                        stub, "buf0", sympy.Integer(0)
                    )
                self.assertEqual(len(seen_kwargs), 1)
                self.assertEqual(seen_kwargs[0].get("block_ptr"), True)
                self.assertEqual(
                    "allow_reduction_invariant_indexing" in seen_kwargs[0],
                    supported,
                )

        def test_degenerate_bn_reduction_unmasked_scalar_load_shape_assert(self):
            for dtype in (torch.float32, torch.float16):
                torch.manual_seed(7)
                # C=1 with r0_numel=64 keeps a genuine x=1, r>1 reduction loop
                # whose reduction broadcast precedes the epilogue scalar loads.
                x = torch.randn(4, 1, 4, 4, device="npu", dtype=dtype)
                weight = torch.randn(1, device="npu", dtype=dtype)
                bias = torch.randn(1, device="npu", dtype=dtype)
                running_mean = torch.zeros(1, device="npu", dtype=dtype)
                running_var = torch.ones(1, device="npu", dtype=dtype)

                ref_mean = running_mean.clone()
                ref_var = running_var.clone()
                expected = F.batch_norm(
                    x, ref_mean, ref_var, weight, bias, training=True
                )

                def fn(t, rm, rv, w, b):
                    return F.batch_norm(t, rm, rv, w, b, training=True)

                actual, source = self._compile(
                    fn,
                    (x, running_mean, running_var, weight, bias),
                    shape_assert=True,
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(running_mean, ref_mean)
                torch.testing.assert_close(running_var, ref_var)

                deg_red_bodies = [
                    body
                    for _kname, body in _split_triton_kernels(source)
                    if "r0_numel" in body
                    and re.search(r"^\s*xnumel\s*=\s*1\b", body, re.M)
                ]
                self.assertTrue(
                    deg_red_bodies,
                    f"expected degenerate x=1 reduction kernel:\n{source[:3000]}",
                )
                for body in deg_red_bodies:
                    _assert_unmasked_const_loads_rank0(self, body)

        def test_degenerate_reduction_masked_constant_load_preserves_mask(self):
            for pad_width, expect_vector in ((1, False), (16, True)):
                for shape_assert in (False, True):
                    # 1. Float32 non-zero fill (5.0) on size-1 tensor:
                    # pad_width=1 exercises scalar-masked loads; pad_width=16
                    # exercises vector-masked constant-index loads.
                    x_f32 = torch.tensor(
                        [10.0], device="npu", dtype=torch.float32
                    )

                    def pad_sum_f32(t, pw=pad_width):
                        return F.pad(t, (pw, pw), value=5.0).sum()

                    expected_f32 = pad_sum_f32(x_f32)
                    actual_f32, source_f32 = self._compile(
                        pad_sum_f32, (x_f32,), shape_assert=shape_assert
                    )
                    torch.testing.assert_close(
                        actual_f32, expected_f32, atol=0, rtol=0
                    )
                    bodies_f32 = _split_triton_kernels(source_f32)
                    self.assertTrue(bodies_f32)
                    for _kname, body in bodies_f32:
                        _assert_masked_const_loads_safe(
                            self,
                            body,
                            expected_other="5.0",
                            expect_vector_mask=expect_vector,
                            shape_assert=shape_assert,
                        )

                    # 2. Bool explicit other=False (must NOT fall back to True).
                    if shape_assert or not expect_vector:
                        x_bool = torch.tensor(
                            [True], device="npu", dtype=torch.bool
                        )

                        def pad_sum_bool_false(t, pw=pad_width):
                            return F.pad(t, (pw, pw), value=False).sum()

                        expected_bf = pad_sum_bool_false(x_bool)
                        actual_bf, source_bf = self._compile(
                            pad_sum_bool_false,
                            (x_bool,),
                            shape_assert=shape_assert,
                        )
                        torch.testing.assert_close(
                            actual_bf, expected_bf, atol=0, rtol=0
                        )
                        for _kname, body in _split_triton_kernels(source_bf):
                            _assert_masked_const_loads_safe(
                                self,
                                body,
                                expected_other="False",
                                expect_vector_mask=expect_vector,
                                shape_assert=shape_assert,
                            )

                    # 3. Int32 explicit other=0.
                    if shape_assert or not expect_vector:
                        x_i32 = torch.tensor(
                            [7], device="npu", dtype=torch.int32
                        )

                        def pad_sum_i32_zero(t, pw=pad_width):
                            return F.pad(t, (pw, pw), value=0).sum()

                        expected_i32 = pad_sum_i32_zero(x_i32)
                        actual_i32, source_i32 = self._compile(
                            pad_sum_i32_zero,
                            (x_i32,),
                            shape_assert=shape_assert,
                        )
                        torch.testing.assert_close(
                            actual_i32, expected_i32, atol=0, rtol=0
                        )
                        for _kname, body in _split_triton_kernels(source_i32):
                            _assert_masked_const_loads_safe(
                                self,
                                body,
                                expected_other="0",
                                expect_vector_mask=expect_vector,
                                shape_assert=shape_assert,
                            )

            # 4. Size-2 tensor unrolled pad_width=1 guarantees genuine negative
            # and past-end OOB constant offsets (-1, 2) alongside valid (0, 1).
            for shape_assert in (False, True):
                x2 = torch.tensor(
                    [10.0, 20.0], device="npu", dtype=torch.float32
                )

                def pad_sum_len2(t):
                    return F.pad(t, (1, 1), value=5.0).sum()

                expected_2 = pad_sum_len2(x2)
                actual_2, source_2 = self._compile(
                    pad_sum_len2, (x2,), shape_assert=shape_assert
                )
                torch.testing.assert_close(
                    actual_2, expected_2, atol=0, rtol=0
                )
                for _kname, body in _split_triton_kernels(source_2):
                    _assert_masked_const_loads_safe(
                        self,
                        body,
                        expected_other="5.0",
                        expect_vector_mask=False,
                        shape_assert=shape_assert,
                        expected_offsets=(-1, 0, 1, 2),
                    )

            # 5. _load_other=None path: fusing (t * 2.0) inside F.pad sets
            # need_where=True in ops.masked so the inner load receives
            # _load_other=None and must still emit a masked OOB-safe load.
            for shape_assert in (False, True):
                x2 = torch.tensor(
                    [10.0, 20.0], device="npu", dtype=torch.float32
                )

                def fused_pad_sum(t):
                    return F.pad(t * 2.0, (1, 1), value=5.0).sum()

                expected_fused = fused_pad_sum(x2)
                actual_fused, source_fused = self._compile(
                    fused_pad_sum, (x2,), shape_assert=shape_assert
                )
                torch.testing.assert_close(
                    actual_fused, expected_fused, atol=0, rtol=0
                )
                for _kname, body in _split_triton_kernels(source_fused):
                    _assert_masked_const_loads_safe(
                        self,
                        body,
                        expected_other="0.0",
                        expect_vector_mask=False,
                        shape_assert=shape_assert,
                        expected_offsets=(-1, 0, 1, 2),
                    )

        def test_degenerate_pointwise_masked_constant_load_preserves_mask(self):
            for shape_assert in (False, True):
                # Adding 1.0 fuses the [:1] slice into a genuine xnumel=1
                # degenerate pointwise kernel whose padded load offset is -1.
                x = torch.tensor(
                    [10.0, 20.0], device="npu", dtype=torch.float32
                )

                def pad_slice_deg(t):
                    return F.pad(t, (1, 0), value=5.0)[:1] + 1.0

                expected = pad_slice_deg(x)
                actual, source = self._compile(
                    pad_slice_deg, (x,), shape_assert=shape_assert
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                bodies = _split_triton_kernels(source)
                self.assertTrue(bodies)
                for _kname, body in bodies:
                    self.assertRegex(
                        body,
                        re.compile(r"^\s*xnumel\s*=\s*1\b", re.M),
                        f"expected degenerate xnumel=1 pointwise kernel:\n{body}",
                    )
                    _assert_masked_const_loads_safe(
                        self,
                        body,
                        expected_other="5.0",
                        expect_vector_mask=False,
                        shape_assert=shape_assert,
                        expected_offsets=(-1,),
                    )

        def test_non_degenerate_masked_constant_load_unaffected(self):
            # Non-degenerate kernel (xnumel > 1) keeps the upstream masked
            # scalar load broadcast + tl.where path and passes shape asserts.
            def diff4(t):
                return torch.diff(t, n=4)

            eager_input = torch.randn(
                5, dtype=torch.float32, device="npu"
            ).requires_grad_()
            compiled_input = eager_input.detach().clone().requires_grad_()
            expected = torch.autograd.grad(
                diff4(eager_input).sum(), eager_input
            )[0]

            from torch._dynamo import reset
            from torch._inductor import config as inductor_config
            from torch._inductor.utils import run_and_get_code

            reset()
            self.addCleanup(reset)
            with inductor_config.patch(
                {
                    "force_disable_caches": True,
                    "test_configs.runtime_triton_shape_assert": True,
                    "test_configs.runtime_triton_dtype_assert": True,
                }
            ):
                compiled = torch.compile(
                    diff4,
                    fullgraph=True,
                    options={"npu_backend": "triton_experimental"},
                )
                actual, codes = run_and_get_code(
                    lambda t: torch.autograd.grad(compiled(t).sum(), t)[0],
                    compiled_input,
                )
            torch.testing.assert_close(actual, expected)
            source = "\n".join(codes) if not isinstance(codes, str) else codes
            self.assertIn("+ (0))", source)
            self.assertIn("tl.where(", source)

    return _IsolatedCases


def _run_isolated_case(case_name):
    cases = _isolated_cases()
    suite = unittest.TestSuite([cases(case_name)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        if result.testsRun > 0 and len(result.skipped) == result.testsRun:
            return 77
        return 0
    if result.errors:
        return 2
    return 1


def _assert_isolated_case(testcase, case_name, timeout=600):
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--isolated-case",
        case_name,
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    details = (
        f"isolated case {case_name} exited with {completed.returncode}\n"
        f"command: {command}\n"
        f"output:\n{completed.stdout}"
    )
    if completed.returncode == 77:
        testcase.skipTest(details)
    if completed.returncode == 1:
        testcase.fail(details)
    if completed.returncode != 0:
        raise RuntimeError(details)


class TestDegeneratePredicateCpu(unittest.TestCase):
    def test_numel_is_one_literal_fast_path_without_graph(self):
        _assert_isolated_case(
            self, "test_numel_is_one_literal_fast_path_without_graph", timeout=180
        )

    def test_degenerate_predicate_symbolic_guard_and_constant_parity(self):
        _assert_isolated_case(
            self,
            "test_degenerate_predicate_symbolic_guard_and_constant_parity",
            timeout=180,
        )

    def test_masked_load_other_formatting_and_validator_negative_controls(self):
        _assert_isolated_case(
            self,
            "test_masked_load_other_formatting_and_validator_negative_controls",
            timeout=180,
        )


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestDegenerateScalarLoadNpu(unittest.TestCase):
    def test_degenerate_bn_reduction_unmasked_scalar_load_shape_assert(self):
        _assert_isolated_case(
            self,
            "test_degenerate_bn_reduction_unmasked_scalar_load_shape_assert",
            timeout=600,
        )

    def test_degenerate_reduction_masked_constant_load_preserves_mask(self):
        _assert_isolated_case(
            self,
            "test_degenerate_reduction_masked_constant_load_preserves_mask",
            timeout=600,
        )

    def test_degenerate_pointwise_masked_constant_load_preserves_mask(self):
        _assert_isolated_case(
            self,
            "test_degenerate_pointwise_masked_constant_load_preserves_mask",
            timeout=600,
        )

    def test_non_degenerate_masked_constant_load_unaffected(self):
        _assert_isolated_case(
            self,
            "test_non_degenerate_masked_constant_load_unaffected",
            timeout=600,
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated-case":
        raise SystemExit(_run_isolated_case(sys.argv[2]))
    unittest.main()
