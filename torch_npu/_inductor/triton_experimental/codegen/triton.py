# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Copyright (c) 2013 the respective contributors
#
# Licensed under the Apache-2.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/pytorch/pytorch/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import contextlib
import contextvars
import functools
import inspect
import logging
import math
import struct
from typing import (
    Any,
    Dict,
    Optional,
    cast,
)

import sympy
import torch
from torch._dynamo.utils import counters
from torch._inductor import config, dependencies, ir
from torch._inductor.codegen.common import (
    ArgName,
    ConstexprArg,
    CSEVariable,
    DeferredLine,
    SizeArg,
)
from torch._inductor.codegen.multi_kernel import MultiKernel
from torch._inductor.codegen.simd import (
    IterationRangesEntry,
    IterationRangesRoot,
    constant_repr,
)
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
    SIMDKernelFeatures,
)
from torch._inductor.codegen.triton import (
    BlockPtrOptions,
    IndexingOptions,
    TritonCSEVariable,
    TritonKernel,
    TritonKernelOverrides,
    TritonScheduling,
    TritonSymbols,
    get_bounds_index_expr,
    is_sympy_integer_like,
    is_welford_reduction,
    log,
    maybe_upcast_float32,
    should_unwrap_unspec_arg,
    texpr,
    triton_acc_type,
)
try:
    from torch._inductor.codegen.triton import (
        ARG_REDUCTION_TYPES,
        PLAIN_REDUCTION_TYPES,
    )
except ImportError:
    # Landed upstream together with the scalar-accumulator feature; older
    # torch has neither constant, and the narrow-int gate in
    # _npu_dense_int_sum_reduction short-circuits on
    # config.triton.scalar_accumulators before the property (and these
    # readers) can run. The arg-reduce fallback keeps the real member pair
    # (not ()) so the row-state arm and the sentinel-consumer walk stay
    # consistent on old lines; real codegen never arms there (the
    # use_scalar_accumulators gate short-circuits first).
    ARG_REDUCTION_TYPES = ("argmax", "argmin")
    PLAIN_REDUCTION_TYPES = ()
try:
    from torch._inductor.codegen.triton import _materialize_trunc_to_float_expr
except ImportError:
    def _materialize_trunc_to_float_expr(expr, dtype):
        return expr
try:
    from torch._inductor.codegen.triton import _simplify_index_with_mask_axioms
except ImportError:
    _simplify_index_with_mask_axioms = None
_SUPPORTS_REDUCTION_INVARIANT_INDEXING = (
    "allow_reduction_invariant_indexing"
    in inspect.signature(TritonKernel.indexing).parameters
)
from torch._inductor.codegen.wrapper import SymbolicCallArg
from torch._inductor.runtime.hints import DeviceProperties, ReductionHint
from torch._inductor.utils import (
    IndentedBuffer,
    DelayReplaceLine,
    Placeholder,
    prefix_is_reduction,
    sympy_subs,
    upcast_compute_type,
)
try:
    from torch._inductor.utils import DeferredLineBase
except ImportError:  # older layout keeps it beside IndentedBuffer
    from torch.utils._indented_buffer import DeferredLineBase
from torch._inductor.virtualized import V, ops
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.symbol import SymT, prefix_str, symbol_is_type

from .. import config as ncfg, device_props
from ..persistent_reduction_limits import (
    MAX_SOFTMAX_MULTI_KERNEL_WIDTH,
    PERSISTENT_REDUCTION_MAX_BUFFERS,
    PERSISTENT_REDUCTION_MIN_BUFFERS,
    persistent_reduction_rblock,
    persistent_reduction_ub_bytes,
)
from .provable_clamp import _masked_index_needs_nonnegative_clamp
from ..compat import IS_TRITON_36_PLUS
from ..reduction_index_alias import (
    ReductionIndexAssignmentLine,
    ReductionIndexAssignmentState,
    attach_reduction_index_aliases,
    build_reduction_index_aliases,
    make_reduction_loop_pass,
    render_reduction_index_aliases,
    superseded_reduction_index_names,
    validate_reduction_index_alias_scope,
)


# Set while staged/sub-parent kernels are constructed (see
# NPUTritonScheduling.codegen_staged_reduction): forces _npu_linearize off for
# those kernels, overriding BOTH the module flag and the int64
# force_linearize path (a staged kernel that ends up linearized would run the
# group-dispatch prologue without the _apply_linearize pre_loop hoist ->
# NameError on the <x>_blocks variables).
#
# A ContextVar, not a module global: kernel body codegen is synchronous per
# graph, but one process can drive several torch.compile() calls from
# different threads, so a plain global would leak the staged mode into an
# unrelated kernel compiled concurrently by another thread. ContextVar values
# are per-thread/per-task, so each staged call sees its own scope and restores
# it with the token (nested staged calls included).
_npu_force_nonlinearize: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "_npu_force_nonlinearize", default=False
)


def _npu_check_staged_linearize(force_linearize: bool) -> None:
    """Fail closed when a staged kernel needs the int64 linearize path.

    Staged/sub-parent codegen never runs _apply_linearize, so the linearized
    structure is unavailable there. The non-linearized structure is only
    validated below 2^31 elements: past that point its index math
    (``xoffset = pid.to(i64) * XBLOCK``) upcasts every arange tile via mixed
    broadcast, which doubles UB usage (observed 507034) and produces wrong
    results. There is no independent guarantee or test coverage for staged +
    int64, so refuse to compile instead of emitting a warning and continuing
    on a path known to be unsafe.
    """
    if force_linearize and _npu_force_nonlinearize.get():
        raise NotImplementedError(
            "staged/sub-parent reduction with int64 index dtype is not "
            "supported: the staged kernel cannot use the linearize structure "
            "(its codegen never runs _apply_linearize), and the "
            "non-linearize structure is only validated below 2^31 elements. "
            "Reduce the reduction numel below 2^31, or avoid the staged "
            "reduction path for this graph."
        )


def _npu_inductor_backend() -> str:
    """The NPU Inductor backend currently selected in this process.

    ``torch_npu._inductor._get_backend()`` re-reads
    ``TORCHINDUCTOR_NPU_BACKEND`` on every call, so a lazy import keeps the
    codegen patches usable before ``torch_npu._inductor`` finishes loading and
    avoids an import cycle at module import time.
    """
    import torch_npu._inductor as _npu_inductor

    return _npu_inductor._get_backend()


_te_log = logging.getLogger(__name__)

# fp64 arguments demoted to fp32 pointers / intermediate f64 computation demoted
# to fp32, keyed by (kernel name, source hash, demoted argument set, intermediate
# flag) so each affected kernel warns once per process instead of per compile.
_warned_fp64_args = set()


def _mark_demoted_fp64():
    """Flag the current kernel as doing fp64 math that codegen demoted to fp32."""
    try:
        kernel = getattr(V, "kernel", None)
    except Exception:
        return
    if kernel is not None:
        kernel._npu_demoted_fp64_ops = True


def _fp64_downcast_message(downcast_args, kernel_name, has_demoted_fp64_ops=False):
    items = downcast_args or {}
    ptrs = sorted(k for k, v in items.items() if v == "*fp64")
    scalars = sorted(k for k, v in items.items() if v == "fp64")
    parts = []
    if ptrs:
        parts.append(
            "fp64 pointer argument(s) %s are emitted with fp32 pointers because "
            "the NPU has no fp64 load; this kernel computes in fp32 and f64 "
            "results lose precision" % ", ".join(ptrs)
        )
    if scalars:
        parts.append(
            "fp64 scalar argument(s) %s are demoted to fp32 because the NPU has "
            "no fp64 compute; f64 results lose precision" % ", ".join(scalars)
        )
    if has_demoted_fp64_ops:
        # A kernel that already declares fp64/*fp64 arguments must not claim
        # they are 32-bit; only a purely internal f64 demotion is invisible in
        # the signature.
        suffix = "" if (ptrs or scalars) else (
            " although the declared arguments are 32-bit"
        )
        parts.append(
            "intermediate f64 computation was demoted to fp32%s; that f64 "
            "intermediate loses precision" % suffix
        )
    if not parts:
        return None
    return "triton_experimental: kernel %s: %s" % (kernel_name, "; ".join(parts))


def _warn_fp64_downcast(downcast_args, kernel_name, has_demoted_fp64_ops=False,
                        kernel_hash=None):
    """Emit the fp64->fp32 warning once per (kernel, source, args, kind).

    Kept separate from :func:`_check_fp64_downcast` so the runtime reload
    path (``npu_triton_heuristics.cached_autotune``) can report the demotion
    when an FX graph cache hit skips codegen; ``strict_fp64`` stays a
    compile-time failure.
    """
    msg = _fp64_downcast_message(downcast_args, kernel_name, has_demoted_fp64_ops)
    if msg is None:
        return
    key = (
        kernel_name,
        kernel_hash,
        tuple(sorted((k, v) for k, v in (downcast_args or {}).items()
                     if v in ("fp64", "*fp64"))),
        bool(has_demoted_fp64_ops),
    )
    if key in _warned_fp64_args:
        return
    _warned_fp64_args.add(key)
    _te_log.warning(msg)


def _check_fp64_downcast(downcast_args, kernel_name, has_demoted_fp64_ops=False,
                         warn=True, kernel_hash=None):
    """Report a kernel-level fp64->fp32 demotion; strict mode makes it fatal.

    ``downcast_args`` lists demoted signature pointers and scalars.  f64 that
    never reaches the signature (an in-kernel ``to(float64)`` with fp32 inputs
    and outputs) is carried by ``has_demoted_fp64_ops``, set by the cast/constant
    overrides via :func:`_mark_demoted_fp64`.

    ``kernel_hash`` participates in the warn-once key: after
    ``torch._dynamo.reset()`` a different kernel can reuse the same
    descriptive name (e.g. two ``sum`` kernels of different shapes are both
    ``triton_unk_fused_sum_0``), and without it the second one would be
    silently swallowed.  Codegen passes the source hash; runtime reloads pass
    the generated module path via ``cached_autotune``.
    """
    msg = _fp64_downcast_message(downcast_args, kernel_name, has_demoted_fp64_ops)
    if msg is None:
        return
    if ncfg.strict_fp64:
        raise RuntimeError(
            msg + "; set config.strict_fp64=False to accept the downgrade"
        )
    if not warn:
        return
    _warn_fp64_downcast(
        downcast_args, kernel_name, has_demoted_fp64_ops, kernel_hash=kernel_hash
    )


_original_check_shape = None
_original_check_dtype = None


def _npu_i64_scalar_inputs_known(node) -> bool:
    """Reject floating SizeArgs before signature emission can introduce fp64."""
    children = getattr(node, "snodes", None)
    if children:
        return all(_npu_i64_scalar_inputs_known(child) for child in children)
    try:
        symbols = node.node.get_free_symbol_uses()
    except (AttributeError, RuntimeError):
        return False
    return symbols is not None and all(
        isinstance(symbol, sympy.Symbol)
        and not symbol_is_type(symbol, (SymT.UNBACKED_FLOAT, SymT.FLOAT))
        for symbol in symbols
    )


def _npu_native_i64_admitted(kernel) -> bool:
    """Single source of truth for native-i64 admission.

    The scheduling entry that stamps ``_npu_int64_exempt`` and the signature
    emission that keeps ``*i64`` must agree: whenever they are expressed
    separately they drift, and a kernel ends up with an i64 signature and an
    int32 body. Reductions stay demoted, so the gate is pointwise-only. The
    ``getattr`` keeps this usable before the flag exists, so the two sides can
    land in either order.
    """
    if getattr(kernel, "inside_reduction", True):
        return False
    if getattr(ncfg, "enable_native_i64", False):
        return True
    # Ascend950 scalar pointwise kernels with only int64 buffers use native
    # i64. Establish this before emitting loads and dtype assertions, not after
    # the body has already been generated with the demoted dtype map.
    #
    # Historical results from !51724: on >= Ascend950 (A5), scalar (xnumel == 1) pure-*i64 pointwise kernels
    # (e.g. BatchNorm num_batches_tracked += 1) execute natively on *i64
    # without downcasting to *i32. Exempting them eliminates 4 shadow-buffer
    # alloc/cast/writeback ops per counter update (200+ launches per step
    # across BatchNorm CNNs), measured at 2.00x (mobilenetv2) and 2.18x
    # (densenet121) E2E speedup.
    numels = getattr(kernel, "numels", None)
    if not numels or not all(v == 1 for v in numels.values()) or not device_props.is_a5():
        return False
    features = getattr(kernel, "features", None)
    scheduler_nodes = getattr(features, "scheduler_nodes", None)
    if not callable(scheduler_nodes):
        return False
    try:
        nodes = tuple(scheduler_nodes())
    except (TypeError, RuntimeError, AttributeError):
        return False

    names = set()
    for node in nodes:
        rw = getattr(node, "read_writes", None)
        reads = getattr(rw, "reads", None)
        writes = getattr(rw, "writes", None)
        if reads is None or writes is None or not _npu_i64_scalar_inputs_known(node):
            return False
        for dep in (*reads, *writes):
            if isinstance(dep, dependencies.WeakDep):
                continue  # Ordering only, no kernel pointer.
            if not isinstance(dep, (dependencies.MemoryDep, dependencies.StarDep)):
                return False
            names.add(dep.name)
    # GraphLowering.get_dtype resolves mutation aliases and reinterpret views.
    try:
        return bool(names) and all(V.graph.get_dtype(name) == torch.int64 for name in names)
    except (KeyError, RuntimeError, AttributeError, TypeError):
        return False


def _shape_assert_condition(name, shape):
    checks = [f"len({name}.shape) == {len(shape)}"]
    checks.extend(f"{name}.shape[{axis}] == {dim}" for axis, dim in enumerate(shape))
    condition = checks[0]
    for check in checks[1:]:
        condition = f"({condition}) and ({check})"
    return condition


def _npu_check_shape(buffer, var, shape):
    if (
        shape is not None
        and config.test_configs.runtime_triton_shape_assert
        and isinstance(V.kernel, NPUTritonKernel)
    ):
        V.kernel.codegen_shape_assert(buffer, var, shape)
    else:
        _original_check_shape(buffer, var, shape)


def _patch_npu_shape_assert():
    from torch._inductor.codegen import common

    global _original_check_shape
    if _original_check_shape is None:
        _original_check_shape = common.check_shape
        common.check_shape = _npu_check_shape


def _npu_check_dtype(buffer, var, dtype):
    if dtype == torch.float64 and isinstance(V.kernel, NPUTritonKernel):
        dtype = torch.float32
    if (
        dtype == torch.int64
        and config.test_configs.runtime_triton_dtype_assert
        and isinstance(V.kernel, NPUTritonKernel)
        and V.kernel._npu_int64_exempt
    ):
        # The global Triton type map still demotes int64 for ordinary kernels,
        # so upstream would emit `== tl.int32` here and let a wrongly demoted
        # variable pass. Deliberately NOT filtered on ``var.dtype``: upstream
        # sets ``var.dtype`` from the same ``dtype`` argument via
        # ``CSE.generate`` -> ``newvar``, so the two can only disagree when
        # ``CSEProxy._default`` re-cse's an operand that an override already
        # materialized with a demoted dtype -- exactly the wrong demotion this
        # assertion is meant to catch. Asserting unconditionally in an exempt
        # kernel is what makes the check honest.
        buffer.writeline(f"tl.static_assert({var}.dtype == tl.int64)")
    else:
        _original_check_dtype(buffer, var, dtype)


def _patch_npu_dtype_assert():
    from torch._inductor.codegen import common

    global _original_check_dtype
    if _original_check_dtype is None:
        _original_check_dtype = common.check_dtype
        common.check_dtype = _npu_check_dtype


def _npu_parse_generated_line(line: str):
    indent = line[: len(line) - len(line.lstrip())]
    try:
        statements = ast.parse(line.strip()).body
    except SyntaxError:
        return None
    return (indent, statements[0]) if len(statements) == 1 else None


def _npu_qualified_name(node):
    if isinstance(node, ast.Name):
        return node.id
    base = _npu_qualified_name(node.value) if isinstance(node, ast.Attribute) else None
    return f"{base}.{node.attr}" if base is not None else None


def _npu_is_call(node, name: str) -> bool:
    return isinstance(node, ast.Call) and _npu_qualified_name(node.func) == name


def _npu_assignment_parts(statement):
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(
        statement.targets[0], ast.Name
    ):
        return statement.targets[0].id, statement.value
    return None


def _npu_render_generated_line(indent: str, statement) -> str:
    return f"{indent}{ast.unparse(ast.fix_missing_locations(statement))}"


def _npu_replace_raw_line(raw, line: str, rewritten: str):
    if rewritten == line:
        return raw
    return rewritten if isinstance(raw, str) else raw._new_line(rewritten) if hasattr(
        raw, "_new_line"
    ) else raw


def _npu_parse_tl_load_assignment(line: str):
    parsed = _npu_parse_generated_line(line)
    if parsed is None:
        return None
    indent, stmt = parsed
    assignment = _npu_assignment_parts(stmt)
    if assignment is None:
        return None
    target, value = assignment
    load = value
    while isinstance(load, ast.Call) and isinstance(
        load.func, ast.Attribute
    ) and load.func.attr == "to":
        load = load.func.value
    return (indent, target, value, load) if _npu_is_call(load, "tl.load") and load.args else None


def _npu_ast_has_name(node, name: str) -> bool:
    return any(isinstance(item, ast.Name) and item.id == name for item in ast.walk(node))


def _npu_ast_replace_name(node, old: str, new: str):
    class ReplaceName(ast.NodeTransformer):
        def visit_Name(self, item):
            if item.id == old:
                return ast.copy_location(ast.Name(id=new, ctx=item.ctx), item)
            return item

    return ReplaceName().visit(node)


def _is_flat_rloop_header(stripped: str, prefix: str) -> bool:
    """True if `stripped` is a flat reduction-loop header for `prefix`
    (upstream ``range(0,`` / ``tl.range(0,`` or native rsplit ``range(<prefix>_lo,``)."""
    return (
        stripped.startswith(f"for {prefix}offset in range(0,")
        or stripped.startswith(f"for {prefix}offset in tl.range(0,")
        or stripped.startswith(f"for {prefix}offset in range({prefix}_lo,")
    )


def _npu_rewrite_bool_vector_comparisons(lines):
    """Rewrite boolean ``a > b`` into ``a & ~b`` for CANN.

    Triton's NaN propagation lowering compares two ``tl.int1`` vectors. CANN
    9.2 rejects that as vector ``vugt``; for boolean values the comparison is
    exactly ``a and not b``.
    """
    bool_names = set()
    out = []
    for raw in lines:
        line = raw if isinstance(raw, str) else getattr(raw, "line", None)
        parsed = _npu_parse_generated_line(line) if isinstance(line, str) else None
        if parsed is None:
            out.append(raw)
            continue
        original_line = line
        indent, statement = parsed
        assignment = _npu_assignment_parts(statement)
        if assignment is not None:
            lhs, value = assignment
            if isinstance(value, ast.Compare) and len(value.ops) == 1 and isinstance(value.ops[0], ast.NotEq):
                bool_names.add(lhs)
            if (
                isinstance(value, ast.Compare)
                and len(value.ops) == 1
                and isinstance(value.ops[0], ast.Gt)
                and isinstance(value.left, ast.Name)
                and len(value.comparators) == 1
                and isinstance(value.comparators[0], ast.Name)
                and value.left.id in bool_names
                and value.comparators[0].id in bool_names
            ):
                value = ast.BinOp(
                    left=value.left,
                    op=ast.BitAnd(),
                    right=ast.UnaryOp(op=ast.Invert(), operand=value.comparators[0]),
                )
                statement.value = value
                ast.fix_missing_locations(statement)
                line = _npu_render_generated_line(indent, statement)
        out.append(_npu_replace_raw_line(raw, original_line, line))
    return out

def _npu_scalar_odometer_axis_names(kernel, tree):
    """Free x-tree axis names that should be SCALAR odometer axes, not register
    tile dims.

    The greedy tiler gives each free axis tile = min(size, rem); once the
    contiguous head fills the budget, every axis behind it gets tile==1. Those
    still emit as ``tl.arange(0,1)[...]`` register dims, inflating the tile rank
    (T5 transpose add -> rank-4 [1,1,y0,x3]) which BiShengIR can't collapse -> UB
    blowup + ~40x (4969us vs 116us rank-2). A tile-1 axis carries no width, so it
    belongs on the odometer as a scalar offset (real_block==1); since these are
    the strided axes it costs no bandwidth. Gated by scalar_odometer_axes: with
    >=2 free axes, walk most-contiguous-first under scalar_odo_budget; any axis
    whose tile hint is 1 (and all after it) becomes scalar; the head is never
    collapsed.
    """
    if not ncfg.scalar_odometer_axes:
        return set()
    if tree.is_reduction or getattr(kernel, "no_x_dim", False):
        return set()
    # Inside a reduction the free X-tree axes carry an input-stride priority chain
    # (xblock_priority_denom); the same tile-1 rank pathology applies, so collapse
    # here too. Safe: the divisor-ordered walk only collapses a trailing suffix, and
    # the priority denom references only higher-priority axes.
    _in_reduction = getattr(kernel, "inside_reduction", False)
    if _in_reduction and not ncfg.scalar_odo_in_reduction:
        return set()
    free_nodes = [n for n in tree.nodes.values()
                  if n.name not in getattr(tree, "tree_node_mapping", {})]
    if len(free_nodes) < 2:
        return set()

    def _divisor_hint(n):
        if isinstance(n.divisor, (int, sympy.Integer)):
            return int(n.divisor)
        try:
            return int(V.graph.sizevars.optimization_hint(n.divisor))
        except Exception:
            return 1 << 30

    def _size_hint(n):
        if isinstance(n.length, (int, sympy.Integer)):
            return int(n.length)
        try:
            h = int(V.graph.sizevars.optimization_hint(n.length))
            return h if h > 0 else None
        except Exception:
            return None

    try:
        budget = ncfg.scalar_odo_budget
    except ValueError:
        budget = 1024
    if budget < 1:
        budget = 1

    ordered = sorted(free_nodes, key=_divisor_hint)  # most-contiguous first
    scalar = set()
    rem = budget
    collapsed = False
    for idx, node in enumerate(ordered):
        s = _size_hint(node)
        if collapsed:
            # Budget exhausted: this and later axes tile 1 under the fixed budget.
            # But a real size hint > 1 means autotune can find an XBLOCK giving it a
            # non-unit tile, so don't pre-classify it as scalar; let the greedy path
            # handle tile = min(size_hint, remainder).
            if isinstance(s, int) and s > 1:
                continue
            scalar.add(node.name)
            continue
        if s is None:
            # Unknown size eats the remaining budget; nothing collapses on it.
            rem = 1
            collapsed = rem <= 1 and idx + 1 < len(ordered)
            continue
        tile = s if s < rem else rem
        # Head axis is never collapsed even if its own size is 1 (degenerate).
        if idx > 0 and tile <= 1:
            # Same guard: a non-trivial size hint means autotune can find an
            # XBLOCK where this axis gets a real tile. Skip scalar classification.
            if isinstance(s, int) and s > 1:
                rem = rem // tile if tile > 0 else 1
                if rem <= 1:
                    collapsed = True
                continue
            scalar.add(node.name)
            continue
        rem = rem // tile if tile > 0 else 1
        if rem <= 1:
            collapsed = True
    return scalar


def _npu_flat_roffset_expr(loop_nodes):
    """Rebuild the flat reduction offset removed with the ``for roffset`` header.

    The linearized body keeps references to the upstream loop variable
    (notably ``triton_helpers.welford_reduce(..., roffset == 0)``) while the
    loop header is replaced by nested per-tile loops. Rebind ``roffset`` to
    the flattened tile offset so ``roffset == 0`` still means "first tile of
    the reduction".
    """
    parts = []
    for index, (name, _slot, _tile, _numel) in enumerate(loop_nodes):
        stride = " * ".join(node[3] for node in loop_nodes[index + 1:])
        parts.append(f"{name}inner * {stride}" if stride else f"{name}inner")
    return " + ".join(parts) if parts else "0"


def _npu_rewrite_promoted_rtree_body(kernel, real_sizes, real_ndim):
    """Rewrite the assembled reduction body for promoted r-trees. Per tree: turn
    the flat ``for r0_offset ...`` loop into full-residency aranges (each free
    r-node N gets ``N = tl.arange(0, real_block_N)[slot]`` + ``Nmask``, combined
    ``r0_mask``), hoist the real_block_N constexpr defs before the group loop, and
    reshape-collapse each ``tl.sum(_acc, dim)`` so the r-slots merge to one axis.
    Handles only the fully-resident case (guaranteed by the promotability gate)."""
    sv = V.graph.sizevars
    for tree in kernel.range_trees:
        if not tree.is_reduction:
            continue
        ordered_names = kernel._npu_rtree_promoted.get(tree.prefix)
        if not ordered_names:
            continue
        prefix = tree.prefix  # e.g. "r0_"
        name_to_node = {n.name: n for n in tree.nodes.values()}
        vtd = getattr(tree, "var_tensor_dims", {}) or {}

        # Per-node real_block constexpr defs + arange/mask body lines.
        # Slot broadcast: ``[None, ..., :, ..., None]`` with ``:`` at the
        # node's tensor_dim slot, one entry per real_ndim.
        def _slot_bcast(slot):
            parts = ["None"] * real_ndim
            if 0 <= slot < real_ndim:
                parts[slot] = ":"
            return "[" + ", ".join(parts) + "]"

        r_slots = sorted(vtd[nm] for nm in ordered_names if nm in vtd)
        dynamic = kernel._npu_rtree_dynamic.get(prefix, False)
        tiles = kernel._npu_rtree_tile
        node_dyn = getattr(kernel, "_npu_rtree_node_dynamic", {})
        # Derive dynamic r-node tiles from the reduction block (R0_BLOCK) so
        # autotune explores the reduction tile (mirrors X-axis real_block = XBLOCK
        # // d). Guarded to "r0_" and rtree_real_block_autotune; else use the hint
        # literal in _npu_rtree_tile.
        r_block_name = f"{prefix.upper()}BLOCK"  # "r0_" -> "R0_BLOCK"
        autotune_tiles = (
            dynamic and prefix == "r0_"
            and ncfg.rtree_real_block_autotune
        )
        # Resident (static-length) nodes consume their full length from the
        # R0_BLOCK budget; dynamic nodes share R0_BLOCK // static_prod.
        static_prod = 1
        for _nm in ordered_names:
            if not (dynamic and node_dyn.get(_nm, True)):
                static_prod *= int(sv.optimization_hint(name_to_node[_nm].length))
        # Per dynamic node, build an R0_BLOCK-derived constexpr tile, allocated
        # INNER-FIRST (divisor ascending) so an outer node's denominator can
        # reference an inner {nm}_blk; clamped to the length hint and floored at 1.
        dyn_blk_expr = {}     # nm -> RHS expression (no "nm_blk : tl.constexpr =")
        if autotune_tiles:
            def _rdiv(n):
                d = name_to_node[n].divisor
                return (int(d) if isinstance(d, (int, sympy.Integer))
                        else int(sv.optimization_hint(d)))
            dyn_names = [nm for nm in ordered_names if node_dyn.get(nm, True)]
            inner_first = sorted(dyn_names, key=_rdiv)  # ascending divisor
            denom_terms = [str(static_prod)] if static_prod > 1 else []
            for nm in inner_first:
                lh = int(sv.optimization_hint(name_to_node[nm].length))
                denom = "*".join(denom_terms) if denom_terms else "1"
                budget = (f"({r_block_name} // ({denom}))" if denom != "1"
                          else r_block_name)
                e = f"({budget}) if ({budget}) <= {lh} else {lh}"
                e = f"({e}) if ({e}) > 0 else 1"
                dyn_blk_expr[nm] = e
                denom_terms.append(f"{nm}_blk")
        static_defs = []     # real_block_{nm} defs (literal lengths)
        dyn_defs = []        # {nm}_blk defs, emitted inner-first (forward refs)
        arange_lines = []    # static nodes: N = tl.arange(...)[slot]; Nmask = ...
        loop_nodes = []      # dynamic nodes: (nm, slot, tile, "{nm}numel")
        mask_terms = []
        blk_node_names = []  # LHS names of blk_defs (for the hoist anchor search)
        # Per-node static/dynamic split: a static-length node is fully resident
        # (arange, no loop) even in a dynamic tree; only symbolic-length nodes get a
        # tile-loop. ordered_names is divisor-descending (loop_nodes outer-first).
        for nm in ordered_names:
            node = name_to_node[nm]
            slot = vtd[nm]
            is_node_dyn = dynamic and node_dyn.get(nm, True)
            if is_node_dyn:
                # Constexpr tile width + accumulation loop covering the full length,
                # masked per tile. Bound is the runtime {nm}numel arg for a symbolic
                # node, or the literal length for a static over-cap node we tile.
                tile = int(tiles[nm])
                blk_node_names.append(f"{nm}_blk")
                bound = str(int(node.length)) if isinstance(node.length, (int, sympy.Integer)) else f"{nm}numel"
                loop_nodes.append((nm, slot, tile, bound))
                mask_terms.append(f"{nm}mask")
            else:
                length = int(sv.optimization_hint(node.length))
                static_defs.append(f"real_block_{nm} : tl.constexpr = {length}")
                blk_node_names.append(f"real_block_{nm}")
                bcast = _slot_bcast(slot)
                arange_lines.append(
                    f"{nm} = tl.arange(0, real_block_{nm}){bcast}"
                )
                arange_lines.append(f"{nm}mask = {nm} < {length}")
                mask_terms.append(f"{nm}mask")
        # Emit dynamic _blk defs INNER-FIRST so chained denominators resolve;
        # fall back to the hint literal when autotune-derivation is disabled.
        if autotune_tiles:
            dyn_defs.extend(f"{nm}_blk : tl.constexpr = {dyn_blk_expr[nm]}" for nm in inner_first)
        else:
            dyn_defs.extend(f"{nm}_blk : tl.constexpr = {int(tiles[nm])}" for nm in ordered_names if dynamic and node_dyn.get(nm, True))  # noqa: B950
        # Static real_block defs reference only literals; dynamic defs reference
        # static_prod (literal) + inner dyn names — so dyn inner-first then any.
        blk_defs = dyn_defs + static_defs
        combined_mask = " & ".join(mask_terms)

        # Collapsed shape for the reshape before tl.sum: fold the contiguous r-slot
        # run into one product term IN PLACE (row-major reshape reinterprets memory,
        # so the fold must sit at the real slot order). r-slots are contiguous (gate)
        # but may sit anywhere — front or back. Walk slots in order, emit the
        # r-product at the first r-slot and each kept token at its own position.
        first_r = min(r_slots)
        last_r = max(r_slots)
        r_tokens = [real_sizes[s] for s in r_slots]
        r_product_tok = "*".join(r_tokens) if r_tokens else "1"
        collapsed_tokens = []
        for s in range(real_ndim):
            if s < first_r or s > last_r:
                collapsed_tokens.append(real_sizes[s])
            elif s == first_r:
                collapsed_tokens.append(r_product_tok)
            # first_r < s <= last_r: r-slot already folded into the product.
        # Reduction axis after collapse = the position of the folded r-run,
        # which is the count of kept slots preceding it. Since r-slots are
        # contiguous starting at first_r, every slot < first_r is a kept slot.
        collapsed_dim = first_r
        collapsed_shape = "[" + ", ".join(collapsed_tokens) + "]"
        # Post-sum resize: re-insert a singleton at EACH r-slot so the
        # result rank matches the kept-axis stores (x0 index is rank real_ndim).
        resize_parts = [":"] * real_ndim
        for s in r_slots:
            resize_parts[s] = "None"
        # The summed tensor has rank (len(keep_tokens)) — re-expand only the
        # r-slots as None; kept slots stay ':'.
        post_resize = "[" + ", ".join(resize_parts) + "]"

        # Per-slot block token (matches the accumulator tl.full shape): each free
        # r-node's tile token at its slot, and the KEPT axes' real block extent
        # (a live x-axis is XBLOCK, not 1 -- only fully-reduced outputs are 1).
        # Consumed by the load-ptr re-alignment pass (promoted_rtree_shape_fix).
        slot_block_tokens = [str(real_sizes[s]) for s in range(real_ndim)]
        for nm in ordered_names:
            if nm in vtd and 0 <= vtd[nm] < real_ndim:
                is_dyn = dynamic and node_dyn.get(nm, True)
                slot_block_tokens[vtd[nm]] = f"{nm}_blk" if is_dyn else f"real_block_{nm}"

        # The promoted loop prologue owns every surviving reduction leaf.  Mark
        # the original range-tree assignments as superseded through their
        # structured identities; deferred emission will remove them without
        # inspecting the assignment source.
        reduction_passes = kernel._reduction_loop_passes_for_prefix(prefix)
        superseded_indices = set(ordered_names)
        for reduction_pass in reduction_passes:
            superseded_indices.update(
                superseded_reduction_index_names(reduction_pass, ())
            )
        kernel._npu_reduction_index_assignment_state.suppress_assignments(
            prefix, superseded_indices
        )
        _npu_apply_promoted_rtree_lines(
            kernel, prefix, blk_defs, blk_node_names, arange_lines,
            combined_mask, collapsed_shape, collapsed_dim, post_resize,
            r_slots, real_ndim, ordered_names,
            dynamic=dynamic, loop_nodes=loop_nodes, slot_bcast=_slot_bcast,
            real_sizes=real_sizes, slot_block_tokens=slot_block_tokens,
        )

def _npu_narrow_leaf_mask(mask, drop_names):
    """Remove selected names from a plain ``&`` mask, reusing kept atom nodes.

    Return ``None`` for unsupported expressions, no change, or an empty mask.
    """
    atoms = []

    def split(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return split(node.left) and split(node.right)
        if isinstance(node, ast.Name):
            atoms.append(node)
            return True
        return False

    if not split(mask):
        return None
    kept = [atom for atom in atoms if atom.id not in drop_names]
    if not kept or len(kept) == len(atoms):
        return None
    narrowed = kept[0]
    for atom in kept[1:]:
        narrowed = ast.BinOp(left=narrowed, op=ast.BitAnd(), right=atom)
    return narrowed


def _npu_preserve_mixed_leaf_mul_where(lines, leaf_names):
    leaf_names = tuple(leaf_names)
    dependencies = {}
    rewritten = []
    # Reduction-only kernels (promoted r-tree, no x dim) never define the coarse
    # ``xmask``; emitting ``& xmask`` in the broadcast guard would produce
    # NameError('xmask is not defined') in the generated kernel. Only reference
    # it when the lines actually define it.
    has_xmask = any(
        (line if isinstance(line, str) else getattr(line, "line", None) or "")
        .lstrip()
        .startswith("xmask =")
        for line in lines
    )

    def value_dependencies(value):
        source = value
        for item in ast.walk(value):
            if _npu_is_call(item, "tl.load") and item.args:
                source = item.args[0]
                break
        names = {
            item.id for item in ast.walk(source) if isinstance(item, ast.Name)
        }
        result = set(names).intersection(leaf_names)
        for name in names:
            result.update(dependencies.get(name, ()))
        return result

    for raw in lines:
        line = raw if isinstance(raw, str) else getattr(raw, "line", None)
        parsed = _npu_parse_generated_line(line) if isinstance(line, str) else None
        if parsed is None:
            rewritten.append(raw)
            continue
        indent, statement = parsed
        assignment = _npu_assignment_parts(statement)
        if assignment is None:
            rewritten.append(raw)
            continue
        lhs, value = assignment
        deps = value_dependencies(value)
        mul = (
            value
            if isinstance(raw, str)
            and isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Mult)
            and isinstance(value.left, ast.Name)
            and isinstance(value.right, ast.Name)
            else None
        )
        if mul is not None:
            left, right = mul.left.id, mul.right.id
            left_deps = dependencies.get(left, set())
            right_deps = dependencies.get(right, set())
            if left_deps and right_deps and left_deps != right_deps:
                if left_deps < right_deps:
                    narrow, missing = left, right_deps - left_deps
                elif right_deps < left_deps:
                    narrow, missing = right, left_deps - right_deps
                else:
                    narrow, missing = None, set()
                if narrow is not None:
                    mask_terms = [
                        f"{leaf}mask" for leaf in leaf_names if leaf in missing
                    ]
                    if has_xmask:
                        mask_terms.append("xmask")
                    if not mask_terms:
                        # No usable bound term (missing leaves not in leaf_names
                        # and no xmask): skip the guard rather than emit
                        # ``tl.where(, narrow, 0.0)``.
                        dependencies[lhs] = deps
                        rewritten.append(raw)
                        continue
                    mask = " & ".join(mask_terms)
                    guarded = f"{lhs}_broadcast_guard"
                    rewritten.append(
                        f"{indent}{guarded} = tl.where({mask}, {narrow}, 0.0)"
                    )
                    if left == narrow:
                        mul.left = ast.copy_location(
                            ast.Name(id=guarded, ctx=ast.Load()), mul.left
                        )
                    else:
                        mul.right = ast.copy_location(
                            ast.Name(id=guarded, ctx=ast.Load()), mul.right
                        )
                    raw = _npu_render_generated_line(indent, statement)
        dependencies[lhs] = deps
        rewritten.append(raw)
    return rewritten


def _npu_apply_promoted_rtree_lines(
    kernel, prefix, blk_defs, blk_node_names, arange_lines,
    combined_mask, collapsed_shape, collapsed_dim, post_resize,
    r_slots, real_ndim, leaf_names,
    dynamic=False, loop_nodes=None, slot_bcast=None,
    real_sizes=None, slot_block_tokens=None,
):
    """In-place edit of kernel.body._lines for one promoted r-tree. Static mode:
    replace the flat ``for r0_offset`` loop with loop-free per-node aranges.
    Dynamic mode: replace it with nested tile loops (one accumulation loop per free
    r-node, each indexing a constexpr {nm}_blk tile); the accumulator persists and
    the reshape-collapse + sum runs once after the loops close."""
    loop_nodes = loop_nodes or []
    n_levels = len(loop_nodes)
    # Extra indent for the now-deeper innermost-loop body vs the flat-loop body.
    body_extra_indent = "    " * (n_levels - 1) if dynamic and n_levels else ""
    old_lines = kernel.body._lines

    # The pass list is kernel state, not a property of the promoted-r-tree
    # shape.  Read it here so callers cannot accidentally pass stale metadata
    # after another reduction body has been flushed.
    reduction_passes = tuple(kernel._reduction_loop_passes_for_prefix(prefix))
    pass_index = 0

    new_lines = []
    inserted_defs = False   # hoist block constexpr defs before the group loop
    inside_rloop = False
    rloop_indent = ""

    def _rewrite_reduction_store_shape(raw):
        line = raw if isinstance(raw, str) else getattr(raw, "line", None)
        parsed = _npu_parse_generated_line(line) if isinstance(line, str) else None
        if parsed is None:
            return raw
        indent, statement = parsed
        store = next(
            (item for item in ast.walk(statement) if _npu_is_call(item, "tl.store")),
            None,
        )
        if store is None:
            return raw
        changed = False
        # Value side (pre-existing): the reduction value's broadcast_to still
        # carries pre-promotion slot sizes; r-slots collapse to 1.
        broadcast = next(
            (
                item
                for item in ast.walk(store)
                if isinstance(item, ast.Call)
                and isinstance(item.func, ast.Attribute)
                and item.func.attr == "broadcast_to"
                and len(item.args) == real_ndim
            ),
            None,
        )
        if broadcast is None:
            # Stale pre-promotion rank: upstream store codegen appends
            # ``.broadcast_to(<value.shape>)`` using the CSE shape captured BEFORE
            # r-tree promotion, so the arg count can be smaller than real_ndim
            # (e.g. ``(XBLOCK, 1)`` against a rank-3 promoted value) and Triton
            # rejects the store ("Cannot broadcast, rank mismatch"). Rebuild the
            # args: r-slots forced to 1, the remaining slots take the old non-1
            # args in order; also pad the base ``tl.full`` shape list so the
            # broadcast input rank matches (Triton requires equal ranks).
            cand = next(
                (
                    item
                    for item in ast.walk(store)
                    if isinstance(item, ast.Call)
                    and isinstance(item.func, ast.Attribute)
                    and item.func.attr == "broadcast_to"
                ),
                None,
            )
            if cand is None or len(cand.args) >= real_ndim:
                return raw
            old_non1 = [
                a
                for a in cand.args
                if not (isinstance(a, ast.Constant) and str(a.value) == "1")
            ]
            free_slots = [s for s in range(real_ndim) if s not in r_slots]
            if len(old_non1) != len(free_slots):
                return raw
            broadcast = cand
            new_args = []
            for s in range(real_ndim):
                if s in r_slots:
                    new_args.append(
                        ast.copy_location(ast.Constant(value=1), broadcast)
                    )
                else:
                    new_args.append(old_non1.pop(0))
            broadcast.args[:] = new_args
            base = broadcast.func.value
            if (
                isinstance(base, ast.Call)
                and base.args
                and isinstance(base.args[0], ast.List)
                and len(base.args[0].elts) < real_ndim
            ):
                elts = base.args[0].elts
                while len(elts) < real_ndim:
                    elts.insert(
                        0, ast.copy_location(ast.Constant(value=1), base.args[0])
                    )
            changed = True
        if broadcast is not None:
            for slot in r_slots:
                if 0 <= slot < len(broadcast.args):
                    broadcast.args[slot] = ast.copy_location(
                        ast.Constant(value=1), broadcast.args[slot]
                    )
            changed = True
        # Offset side (promoted_rtree_shape_fix): the store offset was emitted at
        # pre-promotion rank (``tl.full([1,..], 0, dt).broadcast_to(XBLOCK, 1)``)
        # while the value is now rank real_ndim -- triton-ascend rejects the rank
        # mismatch. Rewrite the full's rank prefix to [1]*real_ndim and the
        # broadcast target to per-slot (r-slots "1", kept slots their real block
        # extent), mirroring the value-side collapse.
        if ncfg.promoted_rtree_shape_fix and real_sizes is not None:
            target_tokens = [
                "1" if s in r_slots else str(real_sizes[s])
                for s in range(real_ndim)
            ]
            for bcast in ast.walk(store):
                if not (
                    isinstance(bcast, ast.Call)
                    and isinstance(bcast.func, ast.Attribute)
                    and bcast.func.attr == "broadcast_to"
                    and len(bcast.args) < real_ndim
                ):
                    continue
                inner = bcast.func.value
                if not (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "full"
                    and inner.args
                    and isinstance(inner.args[0], (ast.List, ast.Tuple))
                    and len(inner.args[0].elts) < real_ndim
                ):
                    continue
                first = (
                    inner.args[0].elts[0] if inner.args[0].elts else inner.args[0]
                )
                inner.args[0].elts = [
                    ast.copy_location(ast.Constant(value=1), first)
                    for _ in range(real_ndim)
                ]
                bcast.args = [
                    ast.copy_location(ast.parse(tok, mode="eval").body, bcast)
                    for tok in target_tokens
                ]
                changed = True
        if not changed:
            return raw
        rewritten = _npu_render_generated_line(indent, statement)
        return _npu_replace_raw_line(raw, line, rewritten)

    def _fix_masked_load_ptr(raw):
        """Load partial r-node indices with a narrow mask, then broadcast the value.

        BiSheng infers a load's extent from its index even after index broadcast.
        Narrowing the mask changes uncovered pad lanes; per-node coverage in
        ``_record_reduction_load_padinfo`` keeps their accumulator guard active.
        """
        if not (ncfg.promoted_rtree_shape_fix and slot_block_tokens):
            return raw
        line = raw if isinstance(raw, str) else getattr(raw, "line", None)
        parsed = _npu_parse_generated_line(line) if isinstance(line, str) else None
        if parsed is None:
            return raw
        indent, statement = parsed
        load = next(
            (item for item in ast.walk(statement) if _npu_is_call(item, "tl.load")),
            None,
        )
        if load is None or not load.args:
            return raw
        ptr = load.args[0]
        mask = load.args[1] if len(load.args) > 1 else None
        # Upstream emits an unmasked load (``None``) for an index it proved
        # in-bounds, which happens for some tile sizes only -- (13, 17) but not
        # (3, 4) or (5, 7). Such a load still needs its value broadcast; there is
        # just no mask to narrow.
        maskless = mask is None or isinstance(mask, ast.Constant)
        if maskless:
            nodes = set(leaf_names)
        else:
            mask_names = {n.id for n in ast.walk(mask) if isinstance(n, ast.Name)}
            # Only loads the rtree rewrite touched: mask built from r-node masks.
            nodes = {nm for nm in leaf_names if f"{nm}mask" in mask_names}
        if not nodes:
            return raw
        if not (
            isinstance(ptr, ast.BinOp)
            and isinstance(ptr.op, ast.Add)
            and isinstance(ptr.left, ast.Name)
        ):
            return raw
        idx_names = {n.id for n in ast.walk(ptr.right) if isinstance(n, ast.Name)}
        if nodes <= idx_names:
            return raw  # index already covers every free r-node (full block)
        assignment = _npu_assignment_parts(statement)
        if assignment is None:
            return raw
        _, value = assignment
        if not any(item is load for item in ast.walk(value)):
            return raw
        # Narrow the mask back to the r-nodes this index covers. Only the
        # {leaf}mask atoms of the uncovered nodes are removed; every other atom
        # (xmask, another leaf) is kept as its original node, and an unrecognized
        # mask structure leaves the line untouched.
        covered = nodes & idx_names
        if not covered:
            # Index touches no r-node at all: a scalar load, not a bar. Leave it.
            return raw
        narrowed_mask = None
        if not maskless:
            narrowed_mask = _npu_narrow_leaf_mask(
                mask, {f"{nm}mask" for nm in leaf_names if nm not in covered}
            )
            if narrowed_mask is None:
                return raw
        target = ast.List(
            elts=[ast.parse(tok, mode="eval").body for tok in slot_block_tokens],
            ctx=ast.Load(),
        )
        bcast = ast.Call(
            func=ast.Attribute(
                value=ast.Name(id="tl", ctx=ast.Load()),
                attr="broadcast_to",
                ctx=ast.Load(),
            ),
            args=[value, target],
            keywords=[],
        )
        if narrowed_mask is not None:
            load.args[1] = narrowed_mask
        ast.copy_location(bcast, value)
        statement.value = bcast
        ast.fix_missing_locations(statement)
        rewritten = _npu_render_generated_line(indent, statement)
        return _npu_replace_raw_line(raw, line, rewritten)

    def _reduction_assignment(statement):
        assignment = _npu_assignment_parts(statement)
        if assignment is None:
            return None
        result, value = assignment
        call = value.value if isinstance(value, ast.Subscript) else value
        if not isinstance(call, ast.Call) or len(call.args) != 2 or call.keywords:
            return None
        function = _npu_qualified_name(call.func)
        if function not in {
            "tl.sum", "tl.max", "tl.min", "tl.prod", "tl.xor_sum"
        } and not (function and function.startswith("triton_helpers.")):
            return None
        if not (
            isinstance(call.args[0], ast.Name)
            and isinstance(call.args[1], ast.Constant)
            and isinstance(call.args[1].value, int)
        ):
            return None
        return result, function, call.args[0].id

    for raw in old_lines:
        line = raw if isinstance(raw, str) else None
        if line is None:
            # Non-str deferred line (e.g. DelayReplaceLine). Inside the flat r-loop
            # we're eliminating, its indent follows the body (static: dedent 4;
            # dynamic: indent 4*(n_levels-1)) and its r0_mask -> combined mask.
            if inside_rloop:
                # The online-softmax flush pair renders POST-LOOP: the consuming
                # pass runs in its own loop and needs the FINAL accumulator
                # state, so sweeping these lines into the nested tile loops
                # leaves them defined inside one loop and consumed in another
                # -- bisheng rejects the cross-scope use (the #5146 CI red).
                # Emit them unswept at their own prefix and close the r-loop;
                # a following pass's flat header re-opens its own scope.
                if (
                    isinstance(raw, _NPUDeferredLine)
                    and getattr(raw, "_is_post_loop_flush", False)
                ):
                    inside_rloop = False
                    new_lines.append(raw)
                    continue
                rep = raw
                if dynamic:
                    if body_extra_indent and hasattr(rep, "with_prefix"):
                        rep = rep.with_prefix(body_extra_indent)
                else:
                    # Dedent by 4 via slicing (DeferredLineBase.__getitem__).
                    cur = rep.line
                    if len(cur) - len(cur.lstrip()) >= 4:
                        rep = rep[4:]
                # Rewrite the r-mask term inside the deferred line text.
                if f"{prefix}mask & xmask" in rep.line:
                    rep = rep._new_line(rep.line.replace(
                        f"{prefix}mask & xmask", f"({combined_mask}) & xmask"
                    ))
                elif f"{prefix}mask" in rep.line:
                    rep = rep._new_line(rep.line.replace(
                        f"{prefix}mask", f"({combined_mask})"
                    ))
                new_lines.append(rep)
            else:
                new_lines.append(raw)
            continue
        stripped = line.strip()
        indent = line[:len(line) - len(stripped)] if stripped else ""
        parsed = _npu_parse_generated_line(line) if stripped else None
        statement = parsed[1] if parsed is not None else None

        # Hoist block constexpr defs before their first use: the group loop is in
        # the header (not kernel.body), so anchor on the first body line
        # referencing a block token (the accumulator tl.full) and insert above it.
        if not inserted_defs and any(
            bn in stripped for bn in blk_node_names
        ):
            new_lines.extend(f"{indent}{d}" for d in blk_defs)
            inserted_defs = True

        # Drop the stale ``rbase = tl.arange(0, R0_BLOCK)...`` and
        # ``r0_base = ...`` / ``rbase = r0_base`` / ``rnumel`` / ``RBLOCK``
        # scaffolding — the tile aranges / loops replace it.
        if (
            stripped.startswith("rbase = tl.arange")
            or stripped.startswith(f"{prefix}base = tl.arange")
            or stripped == f"rbase = {prefix}base"
            or stripped.startswith("rnumel = ")
            or stripped.startswith("RBLOCK: tl.constexpr")
            or stripped.startswith("RBLOCK : tl.constexpr")
        ):
            continue

        # Detect / remove the flat r-loop header; emit aranges (static) or the
        # nested tile-loop headers + per-tile aranges (dynamic) in its place.
        if not inside_rloop and _is_flat_rloop_header(stripped, prefix):
            if pass_index >= len(reduction_passes):
                raise RuntimeError(
                    f"missing reduction-pass metadata for {prefix} "
                    f"scope {pass_index}"
                )
            reduction_pass = reduction_passes[pass_index]
            pass_index += 1
            inside_rloop = True
            rloop_indent = indent
            if dynamic:
                # Nested loop headers, outer-first (loop_nodes is divisor-descending).
                # Only symbolic-length nodes get loops; static nodes emit as
                # fully-resident aranges at the innermost level.
                inner_indent = indent
                _rsplit_axis = (
                    getattr(kernel, "npu_rsplit_axis", None)
                    if getattr(kernel, "npu_rsplit_partial", False)
                    else None
                )
                for (nm, slot, tile, numel) in loop_nodes:
                    if nm == _rsplit_axis:
                        _lo, _hi = f"{nm}_lo", f"{nm}_hi"
                    else:
                        _lo, _hi = "0", str(numel)
                    new_lines.append(
                        f"{inner_indent}for {nm}inner in range({_lo}, {_hi}, {nm}_blk):"
                    )
                    inner_indent += "    "
                # Per-tile dynamic index + mask at the innermost level.
                for (nm, slot, tile, numel) in loop_nodes:
                    bcast = slot_bcast(slot) if slot_bcast else ""
                    new_lines.append(
                        f"{inner_indent}{nm} = {nm}inner + tl.arange(0, {nm}_blk){bcast}"
                    )
                    _mask_hi = f"{nm}_hi" if nm == _rsplit_axis else str(numel)
                    new_lines.append(f"{inner_indent}{nm}mask = {nm} < {_mask_hi}")
                # Static (fully-resident) node aranges — same innermost level so
                # the combined mask + reshape below see every node in scope.
                new_lines.extend(f"{inner_indent}{al}" for al in arange_lines)
                new_lines.extend(
                    render_reduction_index_aliases(
                        reduction_pass, kernel.index_to_str, inner_indent
                    )
                )
                new_lines.append(
                    f"{inner_indent}roffset = {_npu_flat_roffset_expr(loop_nodes)}"
                )
            else:
                new_lines.extend(f"{indent}{al}" for al in arange_lines)
                new_lines.extend(
                    render_reduction_index_aliases(
                        reduction_pass, kernel.index_to_str, indent
                    )
                )
                new_lines.append(f"{indent}roffset = 0")
            continue

        if inside_rloop:
            cur_indent = line[:len(line) - len(line.lstrip())] if stripped else None
            # The online_softmax_reduce flush is emitted by the
            # disable_reduction teardown at the flat-loop body level; in the
            # promoted form the tile loops nest deeper, so the indent test
            # below cannot see the boundary. A multi-pass fusion (e.g. two
            # prepare_softmax_online outputs sharing one promoted tree) has
            # MORE passes after this flush with the identical tile
            # structure -- keep the loops open so the next pass continues
            # in scope (the flush is only semantically post-loop after the
            # LAST pass).
            if (
                stripped
                and "online_softmax_reduce" in stripped
                and pass_index >= len(reduction_passes)
            ):
                inside_rloop = False
            if stripped and len(cur_indent) <= len(rloop_indent):
                inside_rloop = False
                # fall through to normal handling for this line
            else:
                # Inside loop body. static -> dedent by 4 (loop removed);
                # dynamic -> indent by 4*(n_levels-1) (body sinks to innermost).
                if not stripped:
                    new_lines.append(line)
                    continue
                body_indent = (cur_indent + body_extra_indent) if dynamic else (cur_indent[4:] if len(cur_indent) >= 4 else cur_indent)  # noqa: B950
                # Drop flat-loop scaffolding. Original range-tree index
                # assignments are ReductionIndexAssignmentLine objects and are suppressed
                # by structured identity before this rewrite.
                if (
                    stripped.startswith(f"{prefix}index = ")
                    or stripped.startswith(f"{prefix}mask = ")
                    or stripped.startswith("roffset = ")
                    or stripped.startswith("rindex = ")
                ):
                    # Per-pass scaffolding appears once per pass; each pass's
                    # metadata is consumed by its own redeclared header at
                    # the drop below. Consuming here too would over-count 4x
                    # for kernels whose scaffolding is plain strings (the
                    # welford/mean-var multi-pass family -- the #5146 batch
                    # norm CI red).
                    continue
                if stripped.startswith(f"for {prefix}offset in"):
                    pass_index += 1
                    continue
                # Rewrite the accumulate guard mask r0_mask -> combined mask.
                body = stripped
                if f"{prefix}mask & xmask" in body:
                    body = body.replace(
                        f"{prefix}mask & xmask",
                        f"({combined_mask}) & xmask",
                    )
                elif f"{prefix}mask" in body:
                    body = body.replace(prefix + "mask", f"({combined_mask})")
                new_lines.append(f"{body_indent}{body}")
                continue

        # Outside the r-loop now. Rewrite tl.sum / reduction lines: reshape-
        # collapse then resize. Matches ``X = tl.sum(ACC, D)[SLICE]``.
        reduction = (
            _reduction_assignment(statement)
            if not inside_rloop and statement is not None
            else None
        )
        if reduction is not None:
            res, fn, acc = reduction
            rshp = f"{acc}_rc"
            new_lines.append(
                f"{indent}{rshp} = tl.reshape({acc}, {collapsed_shape})"
            )
            new_lines.append(
                f"{indent}{res} = {fn}({rshp}, {collapsed_dim}){post_resize}"
            )
            continue

        new_lines.append(line)

    if pass_index != len(reduction_passes):
        unused = [
            reduction_pass.scope_id
            for reduction_pass in reduction_passes[pass_index:]
        ]
        raise RuntimeError(
            f"reduction-pass metadata for {prefix} has no emitted loop: {unused}"
        )

    new_lines = [_rewrite_reduction_store_shape(raw) for raw in new_lines]
    new_lines = [_fix_masked_load_ptr(raw) for raw in new_lines]
    kernel.body._lines = _npu_preserve_mixed_leaf_mul_where(
        new_lines, leaf_names
    )


# NPU does not require 32-aligned tile sizes; relax the upstream heuristic
# so that candidate 2D tilings with non-32-aligned y-dim are not rejected.
from torch._inductor.codegen.simd import CandidateTiling as _CandidateTiling


@staticmethod
def _npu_is_good_size(s):
    from torch._inductor.virtualized import V
    s = V.graph.sizevars.optimization_hint(s)
    return s >= 2

_CandidateTiling.is_good_size = _npu_is_good_size

# NPU does not support tl.float64/tl.int64 in compute. Patch the sympy printer
# so that Float constants and ToFloat casts use tl.float32 instead of tl.float64.
from torch._inductor.codegen.triton import TritonPrinter as _TritonPrinter


def _npu_print_Float(self, expr):
    return f"tl.full([], {expr}, tl.float32)"

def _npu_print_ToFloat(self, expr):
    assert len(expr.args) == 1
    from sympy.printing.precedence import PRECEDENCE
    s = self.parenthesize(expr.args[0], PRECEDENCE["Atom"] - 0.5)
    return f"{s}.to(tl.float32)"

_TritonPrinter._print_Float = _npu_print_Float
_TritonPrinter._print_ToFloat = _npu_print_ToFloat


# Variant C int64 widening, structural (replaces the old re.sub text rewrite).
# NpuWiden(x) is an unevaluated marker whose ONLY meaning is printer-level: it
# renders as "x.to(tl.int64)" (same trick as ToFloat above). The cast is
# attached to axis factors inside pointer-arithmetic expressions at the sympy
# level (NPUTritonKernel.index_to_str), so no rendered-text matching is
# involved and composite terms (c*x0*x1, FloorDiv(x, k)*c) widen correctly.
class NpuWiden(sympy.Function):
    @classmethod
    def eval(cls, arg):
        return None  # stay unevaluated; survives Add/Mul rebalancing


def _npu_print_NpuWiden(self, expr):
    # Parenthesize anything that is not an atom (same idiom as ToFloat); for
    # the plain monomial case the atom renders bare, byte-identical to the
    # old regex output ("268435456*x1.to(tl.int64)").
    from sympy.printing.precedence import PRECEDENCE
    s = self.parenthesize(expr.args[0], PRECEDENCE["Atom"] - 0.5)
    return f"{s}.to(tl.int64)"


_TritonPrinter._print_NpuWiden = _npu_print_NpuWiden


# R3 hardening: the numel-level gate (select_index_dtype ->
# can_use_32bit_indexing) only checks total numel and buffer storage sizes,
# so address expressions carrying large index-arithmetic constants (upstream
# #186057: model integer math, unfold/flatten offset algebra — constants NOT
# reflected in any buffer's storage) can overflow int32 in a kernel the gate
# typed as int32. Widening is cheap (perf-waived) and shape-independent, so
# arm it on any static proximity hint instead of trying to prove overflow:
# an integer literal of magnitude >= 2^30 anywhere in the expression
# (addend, stride coefficient or mod/div base) can bust 2^31 once combined
# with an axis extent of the same order; a STATIC axis within a whisker of
# int32_max busts with even a small constant addend. Ordinary strides and
# offsets sit far below both thresholds.
_NPU_INT32_ARM_LITERAL = 2**30


def _npu_should_widen_address(index_dtype: str, expr: sympy.Expr, range_tree_nodes) -> bool:
    """Whether index_to_str widens this address expression's axis factors:
    int64-typed kernels always; int32-typed kernels only on an #186057-class
    hint (conservative arm — a false positive costs the waived i64 address
    tax, never correctness).

    Two hints: (a) any integer literal >= 2^30 (fast path); (b) an
    expression-level bound — substitute every axis symbol with its max lane
    value and evaluate against the trace-time hint (the upstream
    #186057/d630a2d direction, vendored as a boolean gate). Arm when the
    WHOLE expression can bust int32, which closes the dynamic
    near-max-axis + small-constant corner the literal/axis heuristics
    missed. Non-monotone terms (ModularIndexing) make a point substitution
    unsound as a maximum, so their presence arms unconditionally; no hint
    (unbacked) or any evaluation failure arms too — every tie breaks toward
    the fail-safe direction. A different runtime shape recompiles through
    the ordinary shape guards with a fresh hint, so the decision is
    re-evaluated per instance."""
    if index_dtype == "tl.int64":
        return True
    if any(abs(int(lit)) >= _NPU_INT32_ARM_LITERAL for lit in expr.atoms(sympy.Integer)):
        return True
    if expr.has(ModularIndexing):
        return True
    subs = {}
    for sym in expr.free_symbols:
        node = range_tree_nodes.get(sym)
        if node is not None:
            subs[sym] = node.length - 1
    if not subs:
        return False
    try:
        bound_expr = expr.subs(subs)
        if isinstance(bound_expr, (int, sympy.Integer)):
            bound = int(bound_expr)
        else:
            bound = int(V.graph.sizevars.guarding_hint_or_throw(bound_expr))
        return abs(bound) > 2**31 - 1
    except Exception:
        return True


# Tensor-dimension symbol kinds: any tensor actually indexed by a running kernel
# has every dim >= 1, so an expression built only from these is >= 1.
_DIM_SYMT = (SymT.SIZE, SymT.PRECOMPUTED_SIZE, SymT.UNBACKED_INT)
_ONE = sympy.Integer(1)
# Inductor index strides use torch's own Max (torch.utils._sympy.functions.Max),
# which is a DISTINCT class from sympy.Max — `isinstance(node, sympy.Max)` and
# `expr.has(sympy.Max)` both miss it, even though the printer renders it as Max.
from torch.utils._sympy.functions import Max as _TorchMax


def _drop_size_clamp(expr):
    """Drop PyTorch's ``Max(1, dim)`` stride clamp from an index expression.

    Core clamps each contiguous stride dim by Max(1, dim); for a dynamic-shape conv
    the Triton printer (no ``max``) expands Max(1, ks0) into long repeated index
    arithmetic (dcgan load kernels). Max(1, e) is always just e here (every indexed
    dim >= 1), so dropping it yields the clean stride inductor already emits for the
    store side.
    """
    if not isinstance(expr, sympy.Expr) or not expr.has(_TorchMax):
        return expr

    def _is_clamp(node):
        return (
            isinstance(node, _TorchMax)
            and len(node.args) == 2
            and _ONE in node.args
        )

    def _replace(node):
        other = [a for a in node.args if a != _ONE]
        if len(other) != 1:
            return node
        e = other[0]
        syms = e.free_symbols
        # Only drop when e is provably >= 1: a non-empty set of dimension symbols.
        if syms and all(symbol_is_type(s, _DIM_SYMT) for s in syms):
            return e
        return node

    return expr.replace(_is_clamp, _replace)

# NPU: skip broadcast_to when all broadcast dims are 1 (degenerate/scalar kernel).
# Broadcasting a scalar to [1] creates a block-type value that can't be stored
# via a scalar pointer, causing "Value argument cannot be block type" errors.
_orig_codegen_broadcast_and_reshape = BlockPtrOptions.codegen_broadcast_and_reshape

# Version-compatible forwarding: upstream PR #165541 (2025-12) added a required
# ``for_store`` parameter to ``codegen_broadcast_and_reshape``; older versions do
# not accept it.  Inspect the upstream signature once at import time and forward
# only the keyword arguments the upstream function actually accepts, so the
# wrapper works with both pre- and post-#165541 PyTorch versions without
# hard-coding parameter names.  Unknown kwargs are intentionally dropped
# rather than rejected: a future upstream parameter rename would degrade to
# default semantics silently, so revisit this filter on any upstream
# signature change.
_orig_codegen_params = set(inspect.signature(_orig_codegen_broadcast_and_reshape).parameters)

def _npu_codegen_broadcast_and_reshape(
    self, value, initial_shape, final_shape, allow_implicit, **kwargs
):
    if all(V.graph.sizevars.statically_known_equals(d, 1) for d in self.broadcast_shape):
        return value
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in _orig_codegen_params}
    return _orig_codegen_broadcast_and_reshape(
        self, value, initial_shape, final_shape, allow_implicit, **filtered_kwargs
    )

BlockPtrOptions.codegen_broadcast_and_reshape = _npu_codegen_broadcast_and_reshape

def _rewrite_last_load_line(buffer, transform):
    """Apply ``transform`` to the last non-empty line of ``buffer`` (a plain string
    or a DelayReplaceLine wrapper, whose source is at ``.line``). ``transform``
    returns the new text or None to leave it. Returns True if it substituted."""
    lines = getattr(buffer, "_lines", None)
    if not lines:
        return False
    idx = len(lines) - 1
    while idx >= 0:
        candidate = lines[idx]
        if isinstance(candidate, str) and candidate.strip() == "":
            idx -= 1
            continue
        break
    if idx < 0:
        return False
    candidate = lines[idx]
    if isinstance(candidate, str):
        line = candidate

        def write_back(new):
            lines[idx] = new
    elif hasattr(candidate, "line") and isinstance(candidate.line, str):
        line = candidate.line

        def write_back(new):
            candidate.line = new
    else:
        return False
    new_line = transform(line)
    if new_line is None or new_line == line:
        return False
    write_back(new_line)
    return True


def _apply_to_first_buffer(transform, buffers):
    """super().load() may have written to self.loads, self.compute, or
    self.body depending on indexing/reduction context.  Try each until one
    line is rewritten."""
    for buf in buffers:
        if _rewrite_last_load_line(buf, transform):
            return


# Without a user `other=`, inductor emits `other=0.0` for mask semantics, which on
# NPU forces a Vector pre-fill of the whole tile before MTE2, serializing movement
# behind compute. `care_padding=False` releases that when the region is unused.
def _care_padding_transform(line):
    parsed = _npu_parse_generated_line(line)
    if parsed is None:
        return None
    indent, statement = parsed
    load = next(
        (item for item in ast.walk(statement) if _npu_is_call(item, "tl.load")),
        None,
    )
    if load is None or any(keyword.arg == "care_padding" for keyword in load.keywords):
        return None
    other = next(
        (keyword for keyword in load.keywords if keyword.arg == "other"), None
    )
    if (
        other is None
        or not isinstance(other.value, ast.Constant)
        or not isinstance(other.value.value, float)
        or other.value.value != 0.0
    ):
        return None
    load.keywords.append(
        ast.keyword(arg="care_padding", value=ast.Constant(value=False))
    )
    return _npu_render_generated_line(indent, statement)


# Upstream appends ``.to(tl.int1)`` to every bool-pointee ``tl.load`` (triton#2151).
# On Ascend the packed-i1 ``trunc i8 -> i1`` path overshoots masked tail addresses
# -> "ub address out of bounds". Rewriting to ``!= 0`` keeps the value bool but
# lowers via icmp instead of the packed-i1 trunc.
def _int1_cast_transform(line):
    """Rewrite ``tl.load(...).to(tl.int1)`` to ``(tl.load(...) != 0)``."""
    parsed = _npu_parse_generated_line(line)
    if parsed is None:
        return None
    indent, statement = parsed

    target = None
    for item in ast.walk(statement):
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and item.func.attr == "to"
            and _npu_is_call(item.func.value, "tl.load")
            and len(item.args) == 1
            and _npu_qualified_name(item.args[0]) == "tl.int1"
        ):
            target = item
            break
    if target is None:
        return None

    replacement = ast.Compare(
        left=target.func.value,
        ops=[ast.NotEq()],
        comparators=[ast.Constant(value=0)],
    )

    class ReplaceTarget(ast.NodeTransformer):
        def visit_Call(self, node):
            if node is target:
                return ast.copy_location(replacement, node)
            return self.generic_visit(node)

    rewritten = ReplaceTarget().visit(statement)
    return _npu_render_generated_line(indent, rewritten)


def npu_triton_compute_type(dtype):
    triton_type_name = str(dtype).split(".")[-1]
    if triton_type_name == "bool":
        triton_type_name = "int1"
    elif triton_type_name == "float64":
        # No fp64 hardware support; compute in fp32, matching the
        # signature-level downcast in codegen_kernel.  Mark the kernel so the
        # scheduling layer reports f64 intermediates that never reach the
        # signature.
        _mark_demoted_fp64()
        triton_type_name = "float32"
    elif (
        triton_type_name in ("float16", "bfloat16")
        # both flags must allow it: the vendor flag keeps the production
        # compute typing unchanged, the upstream flag lets
        # config.triton.codegen_upcast_to_fp32=False take full effect on NPU
        # (it already gates the upstream load-level cast)
        and ncfg.npu_triton.codegen_upcast_to_fp32
        and torch._inductor.config.triton.codegen_upcast_to_fp32
    ):
        triton_type_name = "float32"
    elif triton_type_name == "float8_e4m3fn":
        triton_type_name = "float8e4nv"
    elif triton_type_name == "float8_e5m2":
        triton_type_name = "float8e5"
    elif triton_type_name == "float8_e4m3fnuz":
        triton_type_name = "float8e4b8"
    elif triton_type_name == "float8_e5m2fnuz":
        triton_type_name = "float8e5b16"
    return f"tl.{triton_type_name}"
torch._inductor.codegen.triton.triton_compute_type = npu_triton_compute_type


# Demoted-accumulator identity (structured, per rmch architecture review):
# NPU demotes int64 compute types to tl.int32 (the compute-type wrapper), so
# upstream Reduction.default_accumulator's iinfo(int64) identity wraps to
# 0/-1 through tl.int32 -- an all-negative int64 max silently returns 0 (the
# CI numeric root cause). Patch the structured source of the identity so the
# constant is demoted IN TANDEM with the compute-type demotion: same dtype,
# same live-kernel exemption check, so init constant and accumulator type
# agree by construction and no generated line ever needs re-typing.
# Class-attribute access returns the plain function (descriptor protocol);
# the staticmethod wrapper lives in the class __dict__, so take __func__
# from there or the import itself raises AttributeError.
_orig_default_accumulator = ir.Reduction.__dict__["default_accumulator"].__func__


def _npu_default_accumulator(reduction_type, dtype):
    result = _orig_default_accumulator(reduction_type, dtype)
    if (
        dtype != torch.int64
        or not isinstance(result, int)
        or _INT32_MIN <= result <= _INT32_MAX
    ):
        return result
    try:
        kernel = V.kernel
    except Exception:
        kernel = None
    # Sentinel check by class name, not isinstance: NullKernelHandler has no
    # pre-vendor import precedent, and a top-level import would hard-bind this
    # module to the exact torch line that ships the class. If upstream renames
    # it, the check fails open to "no demotion" -- today's behavior.
    if kernel is None or type(kernel).__name__ == "NullKernelHandler":
        # No live kernel (IR-level lowering): the demotion is a codegen-level
        # decision, so IR-level padding semantics keep the true extreme.
        return result
    if getattr(kernel, "_npu_int64_exempt", False):
        # int64-native kernel (RNG exemption): the accumulator stays tl.int64
        # and carries the true extreme.
        return result
    # The kernel reads the launcher's int32 shadow buffers, so the demoted
    # dtype's own extreme is the exact identity.
    return -(2**31) if result < 0 else 2**31 - 1


ir.Reduction.default_accumulator = staticmethod(_npu_default_accumulator)


# P1-1 / R7 seams (audited 2026-08-29): int64 must not be silently demoted on
# the two routes that bypass NPUTritonKernel.dtype_to_str — stores of int64
# tensors (value-correct until now only while stored values fit int32) and
# index-as-value casts (which actively NARROWED int64 values back to tl.int32
# in int32-mode kernels). Both are re-opened with the same module-patch
# pattern as npu_triton_compute_type above; like it, they are process-global
# and thus shared with the default backend in mixed processes (accepted,
# consistent precedent).
from torch._inductor.codegen.triton import (
    TritonSymbols as _TritonSymbols,
    triton_store_type as _upstream_triton_store_type,
    triton_type as _upstream_triton_type,
)


def npu_triton_store_type(dtype):
    """int64 stores stay tl.int64 (upstream routes through the demotion
    mapping); every other dtype delegates to upstream unchanged."""
    if dtype == torch.int64:
        return "tl.int64"
    return _upstream_triton_store_type(dtype)


torch._inductor.codegen.triton.triton_store_type = npu_triton_store_type


def _npu_value_type_str(dtype):
    if dtype == torch.int64:
        return "tl.int64"
    return _upstream_triton_type(dtype)


def _npu_value_expr(cls, expr, dtype, type_fn=_npu_value_type_str):
    """Patched copy of upstream TritonSymbols.value_expr, kept in sync with
    it; the final cast routes through ``type_fn`` so int64-exempt kernels keep
    ``tl.int64`` while non-exempt kernels use ``_upstream_triton_type``.

    Like :meth:`index_expr`, but honors ``dtype`` by setting the kernel
    index dtype before emitting, and casting the result if needed. Uses
    ``DtypePropagationOpsHandler.value_expr`` so compute-type promotion stays
    aligned across PyTorch versions (e.g. 2.13 preserves fp16/bf16 while
    2.16+ applies ``upcast_compute_type``).
    """
    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler

    dtype = DtypePropagationOpsHandler.value_expr(expr, dtype)
    real_index_dtype = V.kernel._index_dtype
    V.kernel._index_dtype = (
        dtype if dtype in (torch.int32, torch.int64) else torch.int64
    )
    try:
        var = cls.index_expr(expr, dtype)
    finally:
        V.kernel._index_dtype = real_index_dtype
    if real_index_dtype != dtype or var.dtype != dtype:
        dense_shape = getattr(var, "_npu_dense_broadcast_shape", None)
        var = V.kernel.cse.generate(
            V.kernel.compute,
            f"({var}).to({type_fn(dtype)})",
            dtype=dtype,
            shape=var.shape,
        )
        if dense_shape is not None and isinstance(var, NPUTritonCSEVariable):
            var._npu_dense_broadcast_shape = dense_shape
    return var


_TritonSymbols.value_expr = classmethod(_npu_value_expr)


class _FlatMapExpr:
    """Render-only adapter for collapse_rowmajor_xtree: quacks like a sympy expr
    (``free_symbols`` + ``str()``) but emits plain ``(F // d) % L`` the printer can
    lower without ModularIndexing/Mod plumbing."""
    __slots__ = ("free_symbols", "_text")

    def __init__(self, text, free_symbols):
        self._text = text
        self.free_symbols = set(free_symbols)

    def __str__(self):
        return self._text

    def __repr__(self):
        return f"_FlatMapExpr({self._text!r})"


# Reduction-guard elision: pad-lane abstract value (structural, SSA).
# Non-persistent reductions emit `_acc = tl.where(mask, combine(_acc, value), _acc)` only to
# hold pad lanes at the reduction identity (sum:0/prod:1/max:∓inf); tl.where is costly on NPU
# → drop when provably dead (value==identity). Each CSE var carries a pad-lane fact from
# load() propagated through the lattice: ("c",v) const | "fin" finite | "top" unknown (sound).

_PAD_TOP = "top"
_PAD_FIN = "fin"


def _pad_is_c(a):
    return isinstance(a, tuple) and len(a) == 2 and a[0] == "c"


def _pad_finite(a):
    if a == _PAD_FIN:
        return True
    if _pad_is_c(a):
        rounded = _pad_f32_roundtrip(a[1])
        return rounded is not None and math.isfinite(rounded)
    return False


def _pad_const(a):
    """The float constant of ``a`` if it is a known constant, else None."""
    return a[1] if _pad_is_c(a) else None


def _pad_f32_roundtrip(x):
    """Round through IEEE binary32; return None on overflow.

    Constant-folding callers separately check exact representability.
    """
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except (OverflowError, ValueError):
        return None


def _pad_f32_exact(x):
    return _pad_f32_roundtrip(x) == x


def _pad_f32_mul(a, b):
    """Multiply f32-exact operands with binary32 rounding; None on overflow.

    Their product fits float64's significand before binary32 rounding.
    """
    try:
        return struct.unpack("<f", struct.pack("<f", a * b))[0]
    except (OverflowError, ValueError):
        return None


def _pad_add(a, b):
    if _pad_is_c(a) and _pad_is_c(b):
        if not (_pad_f32_exact(a[1]) and _pad_f32_exact(b[1])):
            return _PAD_TOP
        s = a[1] + b[1]
        if not math.isfinite(s):
            # With f32-exact operands, preserve IEEE non-finite results.
            return ("c", s)
        # IEEE add is correctly rounded: an f64 sum of f32-exact operands
        # rounds back to the hardware result, so fold only when every value
        # is f32-exact (an fp32-overflowing sum is inf on hardware, not the
        # finite f64 constant folded here).
        if _pad_f32_exact(a[1]) and _pad_f32_exact(b[1]) and _pad_f32_exact(s):
            return ("c", s)
        return _PAD_TOP
    if _pad_is_c(a) and not math.isfinite(a[1]) and _pad_finite(b):
        return a
    if _pad_is_c(b) and not math.isfinite(b[1]) and _pad_finite(a):
        return b
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


def _pad_sub(a, b):
    if _pad_is_c(a) and _pad_is_c(b):
        if not (_pad_f32_exact(a[1]) and _pad_f32_exact(b[1])):
            return _PAD_TOP
        s = a[1] - b[1]
        if not math.isfinite(s):
            return ("c", s)
        if _pad_f32_exact(a[1]) and _pad_f32_exact(b[1]) and _pad_f32_exact(s):
            return ("c", s)
        return _PAD_TOP
    if _pad_is_c(a) and not math.isfinite(a[1]) and _pad_finite(b):
        return a
    if _pad_is_c(b) and not math.isfinite(b[1]) and _pad_finite(a):
        return ("c", -b[1])
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


def _pad_mul(a, b):
    if _pad_is_c(a) and _pad_is_c(b):
        if not (_pad_f32_exact(a[1]) and _pad_f32_exact(b[1])):
            return _PAD_TOP
        s = a[1] * b[1]
        if not math.isfinite(s):
            return ("c", s)
        # Fold only when everything is f32-exact: 0 * (an f64 finite that is
        # inf on fp32 hardware) is nan on hardware, not the 0.0 folded here.
        if _pad_f32_exact(a[1]) and _pad_f32_exact(b[1]) and _pad_f32_exact(s):
            return ("c", s)
        return _PAD_TOP
    # 0 * finite == 0 (but 0 * inf is nan → only when the other side is finite)
    if a == ("c", 0.0) and _pad_finite(b):
        return ("c", 0.0)
    if b == ("c", 0.0) and _pad_finite(a):
        return ("c", 0.0)
    if a == ("c", 1.0):
        return b
    if b == ("c", 1.0):
        return a
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


def _pad_maxv(a, b):
    if _pad_is_c(a) and _pad_is_c(b):
        # Python max is order-dependent on nan (max(nan, x) != max(x, nan)),
        # which does not match tl.maximum's nan propagation; a nan operand
        # makes the result unknowable.
        if math.isnan(a[1]) or math.isnan(b[1]):
            return _PAD_TOP
        return ("c", max(a[1], b[1]))
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


def _pad_minv(a, b):
    if _pad_is_c(a) and _pad_is_c(b):
        if math.isnan(a[1]) or math.isnan(b[1]):
            return _PAD_TOP
        return ("c", min(a[1], b[1]))
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


def _pad_expv(a):
    if _pad_is_c(a):
        # exp(0)=1, exp(inf)=inf and exp(-inf)=0 are exact everywhere;
        # overflow to inf is exact; any other finite constant folds an
        # inexact (and possibly fp32-overflowing) value, so it stays unknown.
        if a[1] == 0.0:
            return ("c", 1.0)
        if a[1] == float("inf"):
            return ("c", float("inf"))
        if a[1] == float("-inf"):
            return ("c", 0.0)
        try:
            math.exp(a[1])
        except OverflowError:
            return ("c", float("inf"))
        return _PAD_TOP
    return _PAD_TOP  # exp(finite) may overflow → not provably finite


def _pad_div(a, b):
    # Division may produce non-finite pads. Fold only f32-exact operands
    # with an exact quotient verified by the binary32 multiply round trip.
    if _pad_is_c(a) and _pad_is_c(b):
        # Check before inf shortcuts: fp32 conversion may overflow or underflow.
        if not (_pad_f32_exact(a[1]) and _pad_f32_exact(b[1])):
            return _PAD_TOP
        if math.isinf(a[1]) or math.isinf(b[1]):
            # Exact non-finite operands obey IEEE division; nan matches no identity.
            return ("c", a[1] / b[1]) if b[1] != 0 else _PAD_TOP
        if b[1] != 0:
            qa = _pad_f32_exact(a[1])
            qb = _pad_f32_exact(b[1])
            if qa and qb:
                q = a[1] / b[1]
                if (
                    _pad_f32_exact(q)
                    and _pad_f32_mul(q, b[1]) == a[1]
                ):
                    return ("c", q)
        return _PAD_TOP
    return _PAD_TOP


def _pad_exact_unary(name, a):
    # Fold exact f32 results with domain checks and a multiply round trip.
    # rsqrt is approximate, so retain only its exact identity cases.
    if not _pad_is_c(a):
        return _PAD_TOP
    if name == "reciprocal":
        if math.isinf(a[1]):
            return ("c", math.copysign(0.0, a[1]))
        if a[1] != 0 and _pad_f32_exact(a[1]):
            q = 1.0 / a[1]
            if _pad_f32_exact(q) and _pad_f32_mul(q, a[1]) == 1.0:
                return ("c", q)
        return _PAD_TOP
    if name == "rsqrt":
        if a[1] == 1.0:
            return ("c", 1.0)
        if a[1] == float("inf"):
            return ("c", 0.0)
        return _PAD_TOP
    if name == "sqrt":
        if a[1] == float("inf"):
            return ("c", float("inf"))
        if a[1] >= 0 and _pad_f32_exact(a[1]):
            r = math.sqrt(a[1])
            if _pad_f32_exact(r) and _pad_f32_mul(r, r) == a[1]:
                return ("c", r)
        return _PAD_TOP
    if name == "log":
        # log(1)=0 and log(inf)=inf are exact everywhere; any other value is
        # transcendental and inexact in fp32.
        if a[1] == 1.0:
            return ("c", 0.0)
        if a[1] == float("inf"):
            return ("c", float("inf"))
        return _PAD_TOP
    return _PAD_TOP


def _pad_join(a, b):
    """Join (least-upper-bound) of two pad facts — used for tl.where arms."""
    if _pad_is_c(a) and _pad_is_c(b) and a[1] == b[1]:
        return a
    if _pad_finite(a) and _pad_finite(b):
        return _PAD_FIN
    return _PAD_TOP


# Only explicitly supported ops may preserve finite pad facts.
# Unknown ops may introduce singularities or overflow, so return TOP.
# Constants and loads are seeded separately.
_PAD_FINITE_TOTAL = frozenset(
    {
        "sign",
        "relu",
        "sin",
        "cos",
        "tanh",
        "sigmoid",
        "erf",
        "erfc",
        "atan",
        "asinh",
        "floor",
        "ceil",
        "trunc",
        "round",
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "logical_not",
        "logical_and",
        "logical_or",
        "logical_xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_not",
        "bitwise_left_shift",
        "bitwise_right_shift",
    }
)


# int64 bitwise/shift packets whose presence exempts a kernel from the
# boundary i64 -> i32 demotion (issue #6295). Only the ops that actually
# lower to a Triton kernel exercise the exemption today: bitwise_and/or/not
# (pointwise) and any int64 arithmetic fused into the same kernel. The rest
# (xor, dunder shift, in-place variants, prims.bitwise_*) sit in the TE
# fallback lists and always compile to an extern eager call, which never hits
# the demotion; they are kept so the exemption is already armed if a future
# fallback-list change lets them reach Triton. (prims.shift_left /
# shift_right_arithmetic have no lowering at all and are out of scope.)
# This set is built at module scope (never per-kernel): the packets are core
# aten/prims ops available as soon as ``torch`` imports, unlike
# rng_i64_exempt_ops which resolves at scheduling time.
_I64_BITWISE_PACKETS = frozenset(
    {
        torch.ops.aten.bitwise_and, torch.ops.aten.bitwise_or,
        torch.ops.aten.bitwise_xor, torch.ops.aten.bitwise_not,
        torch.ops.aten.bitwise_and_, torch.ops.aten.bitwise_or_,
        torch.ops.aten.bitwise_xor_, torch.ops.aten.bitwise_not_,
        torch.ops.aten.bitwise_left_shift_, torch.ops.aten.bitwise_right_shift_,
        torch.ops.aten.__and__, torch.ops.aten.__or__, torch.ops.aten.__xor__,
        torch.ops.aten.__iand__, torch.ops.aten.__ior__, torch.ops.aten.__ixor__,
        torch.ops.aten.__lshift__, torch.ops.aten.__rshift__,
        torch.ops.aten.__ilshift__, torch.ops.aten.__irshift__,
        torch.ops.aten.bitwise_left_shift, torch.ops.aten.bitwise_right_shift,
        torch.ops.prims.bitwise_and, torch.ops.prims.bitwise_or,
        torch.ops.prims.bitwise_xor, torch.ops.prims.bitwise_not,
        torch.ops.prims.shift_left, torch.ops.prims.shift_right_arithmetic,
        torch.ops.prims.xor_sum,
    }
)


def _pad_transform(name, arg_facts):
    if name == "constant":
        # constant(value, dtype): the exact literal is the pad value (it is
        # loop-invariant, same on valid and pad lanes).
        if arg_facts and _pad_is_c(arg_facts[0]):
            return arg_facts[0]
        return _PAD_FIN
    if name in ("add",):
        return _pad_add(arg_facts[0], arg_facts[1])
    if name in ("sub",):
        return _pad_sub(arg_facts[0], arg_facts[1])
    if name in ("mul",):
        return _pad_mul(arg_facts[0], arg_facts[1])
    if name in ("maximum",):
        return _pad_maxv(arg_facts[0], arg_facts[1])
    if name in ("minimum",):
        return _pad_minv(arg_facts[0], arg_facts[1])
    if name in ("exp",):
        return _pad_expv(arg_facts[0])
    if name in ("truediv",):
        # 1/0 -> inf and 0*inf -> nan: division must never inherit the
        # finite-join rule, and a constant quotient is provable only when
        # it round-trips in binary32 (see _pad_div).
        if len(arg_facts) >= 2:
            return _pad_div(arg_facts[0], arg_facts[1])
        return _PAD_TOP
    if name in ("reciprocal", "rsqrt", "sqrt", "log"):
        return _pad_exact_unary(name, arg_facts[0] if arg_facts else _PAD_TOP)
    if name in ("where",):
        # ops.where(cond, a, b): pad-lane value is the join of the two arms
        # (we do not model the condition).
        if len(arg_facts) >= 3:
            return _pad_join(arg_facts[1], arg_facts[2])
        return _PAD_TOP
    if name in (
        "to_dtype",
        "to_dtype_bitcast",
        "identity",
        "broadcast",
        "constant_to_device",
    ):
        # value-preserving w.r.t. the first operand's magnitude class
        return arg_facts[0] if arg_facts else _PAD_TOP
    if name in ("neg",):
        a = arg_facts[0]
        if _pad_is_c(a):
            return ("c", -a[1])
        return _PAD_FIN if _pad_finite(a) else _PAD_TOP
    if name in ("abs",):
        a = arg_facts[0]
        if _pad_is_c(a):
            return ("c", abs(a[1]))
        return _PAD_FIN if _pad_finite(a) else _PAD_TOP
    # Allowlisted total ops: finite iff every operand finite.  Refusing to
    # prove a constant only keeps a guard, never breaks soundness.
    if name in _PAD_FINITE_TOTAL:
        if arg_facts and all(_pad_finite(f) for f in arg_facts):
            return _PAD_FIN
        return _PAD_TOP
    # Default: top.  Unknown ops may be singular or overflow on finite pads.
    return _PAD_TOP


# Reduction-load "other=" fill selection. A guard dead under no fill can die under
# another: softmax max/sum guards vanish if the load fills other=-inf (maximum(_acc,
# -inf)==_acc, exp(-inf-m)==0). Sound because other only fills masked lanes, which
# are either folded into a reduction (we pick only a fill proven on its identity) or
# re-masked by a store. Walk the FX forward cone, re-run the lattice per fill.

# Reduction identity as a float, per reduction_type (float reductions only).
_NPU_REDUCTION_IDENTITY = {
    "sum": 0.0,
    "xor_sum": 0.0,
    "any": 0.0,
    "prod": 1.0,
    "max": float("-inf"),
    "min": float("inf"),
}

# Candidate fills, in preference order.  0.0 is first so that when the default
# already elides (or nothing is provable) we change nothing.
_NPU_FILL_CANDIDATES = (0.0, float("-inf"), float("inf"), 1.0)


def _npu_body_of(kernel):
    node = getattr(kernel, "current_node", None)
    return getattr(node, "_body", None) if node is not None else None


def _npu_load_index_expr(kernel, load_node):
    """Resolved sympy index of an FX ``load`` node, via its get_index submodule
    and the LoopBody's ``indexing_exprs``.  None if not resolvable."""
    body = _npu_body_of(kernel)
    if body is None:
        return None
    try:
        gi = load_node.args[2]
        idx_name = gi.args[0]
    except Exception:
        return None
    return body.indexing_exprs.get(idx_name)


def _npu_load_touches_reduction(kernel, load_node):
    """True if the FX load's address depends on a LoopBody reduce var; None if
    the index cannot be resolved (unknown → treat as non-elidable)."""
    idx = _npu_load_index_expr(kernel, load_node)
    if idx is None:
        return None
    body = _npu_body_of(kernel)
    rvars = set(getattr(body, "reduce_vars", []) or [])
    return bool(idx.free_symbols & rvars)


def _npu_cone_value_fact(kernel, target_load, value_node, load_fill):
    """Evaluate the pad-lane fact of ``value_node`` (a reduction's value) when
    ``target_load`` is assigned ``load_fill`` and every OTHER reduction-axis
    load keeps its default (0.0) fill; reduction-invariant loads are FIN.

    Pure FX walk over the same lattice used at codegen; no side effects.
    """
    memo = {}

    def visit(node):
        key = id(node)
        if key in memo:
            return memo[key]
        if not hasattr(node, "op"):
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                return ("c", float(node))
            return _PAD_TOP
        t = str(node.target)
        if t == "load":
            if node is target_load:
                f = load_fill
            else:
                touches = _npu_load_touches_reduction(kernel, node)
                if touches is None:
                    f = _PAD_TOP
                elif touches:
                    f = ("c", 0.0)  # default other=0.0 on a reduction-axis load
                else:
                    f = _PAD_FIN  # reduction-invariant load: finite real value
            memo[key] = f
            return f
        if t == "constant":
            v = node.args[1] if len(node.args) > 1 else None
            f = (
                ("c", float(v))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                else _PAD_FIN
            )
            memo[key] = f
            return f
        if t in ("get_index", "index_expr", "load_seed", "randn", "rand"):
            memo[key] = _PAD_FIN
            return _PAD_FIN
        # Generic op: operand facts are node.args[1:] (skip the leading `ops`).
        arg_facts = []
        for a in node.args[1:]:
            if hasattr(a, "op"):
                arg_facts.append(visit(a))
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                arg_facts.append(("c", float(a)))
        try:
            f = _pad_transform(t, arg_facts)
        except Exception:
            f = _PAD_TOP
        memo[key] = f
        return f

    return visit(value_node)


def _npu_reductions_fed_by(load_node):
    """Every FX ``reduction`` node in the forward cone of ``load_node`` (the
    reductions whose accumulated value this load can influence)."""
    reds = []
    seen = set()
    stack = [load_node]
    while stack:
        n = stack.pop()
        for u in getattr(n, "users", ()):
            if id(u) in seen:
                continue
            seen.add(id(u))
            if str(getattr(u, "target", "")) == "reduction":
                reds.append(u)
            stack.append(u)
    return reds


def _npu_load_all_consumers_scalar_remasked(load_node):
    """True when every forward consumer chain of this load ends in a
    reduction the scalar-accumulator path re-masks to 0, so the load's
    ``other=`` padding is dead and a 0 fill is exactly equivalent.  Any
    escape through a non-reduction consumer (user ``where``, a store, a
    scan, ...) keeps the padding live and returns False.
    """
    if load_node is None or not getattr(load_node, "users", None):
        return False
    # Only reduction types whose looped-scalar re-mask default is 0: max/min
    # keep their -inf padding (a 0 pad would win over all-negative inputs).
    allowed = frozenset(("online_softmax_reduce", "sum", "xor_sum")) | frozenset(
        ARG_REDUCTION_TYPES
    )
    disallowed = frozenset((
        "where", "store", "store_reduction", "scan", "sort", "bucketize",
        "indirect_indexing", "output",
    ))
    seen, stack, saw_red = set(), list(load_node.users), False
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        target = str(getattr(node, "target", ""))
        if target == "reduction":
            args = getattr(node, "args", ())
            if len(args) < 5 or args[3] not in allowed:
                return False
            saw_red = True
            continue
        if target in disallowed:
            return False
        users = getattr(node, "users", None)
        if not users:
            return False
        stack.extend(users)
    return saw_red


def _npu_solve_reduction_fill(kernel, load_node):
    """Pick the ``other=`` fill for a reduction-axis load so that every
    reduction it feeds lands on its identity on pad lanes.

    Returns a float fill, or None to keep the default (0.0).  Returns None
    (conservative) whenever the choice is not unambiguously provable — an
    escape to a store other than through a satisfied reduction, a reduction
    type with no float identity, or no single fill satisfying all reductions.
    """
    reds = _npu_reductions_fed_by(load_node)
    if not reds:
        return None

    # Collect (reduction_node, value_node, identity) for each fed reduction.
    targets = []
    for r in reds:
        args = getattr(r, "args", ())
        if len(args) < 5:
            return None  # unexpected shape → bail
        rtype = args[3]
        ident = _NPU_REDUCTION_IDENTITY.get(rtype)
        if ident is None:
            return None  # welford/argmax/etc. — not handled
        targets.append((r, args[4], ident))

    # Find the fill that makes EVERY fed reduction land on its identity.  If
    # 0.0 already works everywhere, keep it (change nothing).
    for fill in _NPU_FILL_CANDIDATES:
        ok = True
        for _r, vnode, ident in targets:
            fact = _npu_cone_value_fact(kernel, load_node, vnode, ("c", fill))
            if fact != ("c", ident):
                ok = False
                break
        if ok:
            return fill
    return None


# --- select-lane axis-symbol dataflow --------------------------------------
#
# ``NPUTritonCSEVariable._npu_axis_syms`` is the set of free (non-reduction)
# range-tree axis names a value actually varies over:
#
#   frozenset()      loop-invariant scalar -- occupies extent 1 in every slot
#   {"x0", "x1"}     varies along those axes
#   None             unknown (TOP); every consumer must fail safe
#
# It is computed as each op is emitted, from the operands upstream already
# hands to ``update_on_args``, so it is exact SSA dataflow over the IR -- the
# select-lane rewrite reads it instead of re-deriving extents by parsing the
# generated kernel body.
#
# Ops that do not preserve the operand-union rule (reductions, scans, anything
# that reshapes or takes its value from memory) are listed below and yield TOP;
# loads and ``masked`` are seeded explicitly where their address and mask facts
# are known. Everything else is pointwise: the union of its operands.
_NPU_AXIS_SYMS_OPAQUE = frozenset({
    "reduction",
    "scan",
    "sort",
    "welford_reduce",
    "welford_combine",
    "masked",
    "load",
    "load_seed",
    "store",
    "store_reduction",
    "indirect_indexing",
    "bucketize",
    "frexp",
    "inline_asm_elementwise",
    "check_bounds",
    "device_assert",
    "output",
})


def _npu_axis_syms_of(value):
    """The axis-sym fact of one operand, or TOP when it cannot be known."""
    if isinstance(value, NPUTritonCSEVariable):
        return value._npu_axis_syms
    if isinstance(value, CSEVariable):
        # A plain upstream CSE variable carries no fact.
        return None
    if isinstance(value, (int, float, bool, str, torch.dtype, type(None))):
        # Literals and non-value operands (dtype, mode strings) are invariant.
        return frozenset()
    if isinstance(value, sympy.Expr):
        return _npu_axis_syms_from_sympy(value)
    return None


def _npu_axis_syms_from_sympy(expr):
    """Axis names a sympy index/value expression varies over, or None.

    A size/stride symbol (``ks0``, ``s0``) is loop-invariant and contributes no
    axis. A ``tmp`` symbol stands for an earlier CSE variable, so its own fact
    is inherited. A reduction leaf yields TOP: this dataflow only reasons about
    the free slots the select-lane rewrite can widen.
    """
    kernel = V.kernel
    nodes = getattr(kernel, "range_tree_nodes", None)
    if nodes is None or not isinstance(expr, sympy.Expr):
        return None
    syms = set()
    for sym in expr.free_symbols:
        node = nodes.get(sym)
        if node is not None:
            if node.root.is_reduction:
                return None
            syms.add(node.name)
            continue
        if symbol_is_type(sym, _DIM_SYMT):
            continue
        var = kernel.cse.varname_map.get(getattr(sym, "name", ""))
        if var is None:
            return None
        inherited = getattr(var, "_npu_axis_syms", None)
        if inherited is None:
            return None
        syms |= inherited
    return frozenset(syms)


def _npu_axis_syms_transform(name, args, kwargs):
    """The axis-sym fact an op produces from its operands."""
    if name == "constant":
        return frozenset()
    if name in ("index_expr", "value_expr"):
        return _npu_axis_syms_from_sympy(args[0]) if args else None
    if name in _NPU_AXIS_SYMS_OPAQUE:
        return None
    syms = set()
    for value in list(args) + list((kwargs or {}).values()):
        fact = _npu_axis_syms_of(value)
        if fact is None:
            return None
        syms |= fact
    return frozenset(syms)


def _npu_axis_syms_of_mask_term(kernel, term):
    """The axis-sym fact of one ``mask_vars`` entry, or None when unknown.

    A mask term is one of three structural things, in this order:

      * a CSE temporary (``tmp3`` from ``ops.lt`` etc.) -- inherit its fact;
      * a per-node mask ``<node>mask`` -- that single axis;
      * a coarse tree mask ``<prefix>mask`` -- every axis of that tree that
        owns a free tensor slot.

    A reduction tree/node yields TOP, matching ``_npu_axis_syms_from_sympy``:
    this dataflow only reasons about the free slots the select-lane rewrite
    can widen.
    """
    if not isinstance(term, str):
        return None
    var = getattr(kernel, "cse", None)
    var = var.varname_map.get(term) if var is not None else None
    if var is not None:
        return getattr(var, "_npu_axis_syms", None)
    if not term.endswith("mask"):
        return None
    stem = term[:-4]
    for node in (getattr(kernel, "range_tree_nodes", None) or {}).values():
        if getattr(node, "name", None) == stem:
            if node.root.is_reduction:
                return None
            return frozenset({node.name})
    for tree in getattr(kernel, "range_trees", ()) or ():
        if getattr(tree, "prefix", None) != stem:
            continue
        if tree.is_reduction:
            return None
        dims = getattr(tree, "var_tensor_dims", {}) or {}
        return frozenset(dims.keys())
    return None


class NPUTritonCSEVariable(TritonCSEVariable):
    """A Triton CSE variable that also carries its reduction pad-lane fact.

    ``_npu_pad`` is the abstract value (see the lattice above) describing
    this variable's content on reduction pad lanes.  It is computed as the
    op is emitted, from the same operands upstream already passes to
    ``update_on_args`` — so it is exact SSA dataflow with no text parsing.
    ``load()`` seeds the fact for loads afterwards (the address/mask facts
    are only known there); everything else is derived here.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Default TOP: unknown until proven otherwise.  A bare/un-annotated
        # variable can never wrongly drop a guard.
        self._npu_shape_op = None
        self._npu_load_index = None
        self._npu_masked_scalar_load = False
        self._npu_dense_broadcast_shape = None
        self._npu_reduction_shape = None
        self._npu_pad = _PAD_TOP
        # TOP until an op or load() proves otherwise; see the lattice above.
        self._npu_axis_syms = None
        # Linearize layout state this variable was born bound to (stamped by
        # create_cse_var only inside an armed scalar-accumulator reduction;
        # None otherwise).  The accumulator-init and resize lines this
        # variable participates in render from this state; no generated
        # text is parsed for facts.
        self._npu_layout_state = None

    def update_on_args(self, name, args, kwargs):
        super().update_on_args(name, args, kwargs)
        # ``masked`` runs an inner graph and ``NPUTritonKernelOverrides.masked``
        # seeds ``_npu_axis_syms`` immediately before ``CSEProxy._default``
        # calls ``update_on_args("masked", ...)``; skip overwriting it with TOP.
        if name != "masked":
            try:
                self._npu_axis_syms = _npu_axis_syms_transform(name, args, kwargs)
            except Exception:
                self._npu_axis_syms = None
        if (
            config.test_configs.runtime_triton_shape_assert
            and self._npu_shape_op is None
            and not any(a is self for a in args)
        ):
            self._npu_shape_op = (name, args, kwargs)
        # Propagate the pad-lane fact through this op.  Operands that are
        # NPU CSE vars carry their own fact; a bare python int/float operand
        # is an exact constant; anything else is unknown (TOP).
        arg_facts = []
        for a in args:
            if isinstance(a, NPUTritonCSEVariable):
                arg_facts.append(a._npu_pad)
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                arg_facts.append(("c", float(a)))
            elif isinstance(a, CSEVariable):
                arg_facts.append(_PAD_TOP)
            else:
                # sympy symbols, dtypes, strings (e.g. to_dtype's dtype arg)
                # are not value operands; ignore for the finite-join default
                # but keep constants that render as numbers.
                continue
        try:
            self._npu_pad = _pad_transform(name, arg_facts)
        except Exception:
            self._npu_pad = _PAD_TOP


def _npu_int_fits_int32(value) -> bool:
    """Whether an int64 constant survives a tl.int32 demotion without wrapping.

    The int64->int32 demotion is an AIV perf heuristic (see
    apply_npu_codegen_patches); it is value-preserving only inside int32 range.
    A masked-reduction identity (INT64_MIN/INT64_MAX) busts it and re-renders as
    0/-1, so callers must keep such values native tl.int64.
    """
    try:
        return -(2**31) <= int(value) <= 2**31 - 1
    except (TypeError, ValueError):
        return False


def _npu_constant_node_value_dtype(op):
    """The (value, dtype) of an ``ops.constant`` FX node, positional or keyword.

    ``OpsHandler.constant(self, value, dtype)`` is normally traced with both
    operands positional (args = (handler, value, dtype)), but a caller building
    the node with ``ops.constant(v, dtype=torch.int64)`` puts dtype in kwargs;
    matching positional-only silently misses those nodes.
    """
    if op.op != "call_method" or op.target != "constant":
        return None
    args = op.args[1:]  # args[0] is the ops handler
    kwargs = op.kwargs or {}
    value = args[0] if len(args) >= 1 else kwargs.get("value", kwargs.get("val"))
    dtype = args[1] if len(args) >= 2 else kwargs.get("dtype")
    if value is None or dtype is None:
        return None
    return value, dtype


def _npu_body_has_wide_int64_constant(body):
    for op in body.get_nodes():
        parsed = _npu_constant_node_value_dtype(op)
        if parsed is None:
            continue
        value, dtype = parsed
        if dtype == torch.int64 and not _npu_int_fits_int32(value):
            return True
    return False


def _npu_wide_int_constant(value):
    """Render an out-of-int32-range int64 constant as native tl.int64.

    Mirrors TritonKernelOverrides.constant's shape selection (scalar for a
    degenerate/fully-singleton kernel, else a [1]*ndim block) but forces
    tl.int64, since the process-global _npu_triton_compute_type demotion would
    otherwise re-render it as tl.int32 and wrap the value. int64 is signed, so
    _shaped_constant's unsigned-negative and -0.0 special cases do not apply.
    """
    from torch._inductor.codegen.simd import constant_repr

    ndim = V.kernel.triton_tensor_ndim()
    shape = [] if _npu_kernel_is_degenerate(V.kernel) else [1] * ndim
    if value > 2**63 - 1:
        # Beyond signed int64 the value only fits tl.uint64; emit the unsigned
        # type so the constant is not silently wrapped by tl.int64.
        return V.kernel.cse.generate(
            V.kernel.compute,
            f"tl.full({shape}, {constant_repr(int(value))}, tl.uint64)",
            dtype=torch.uint64,
            shape=tuple(shape),
        )
    return V.kernel.cse.generate(
        V.kernel.compute,
        f"tl.full({shape}, {constant_repr(int(value))}, tl.int64)",
        dtype=torch.int64,
        shape=tuple(shape),
    )


class _ShapeTrackedMaskedBody:
    def __init__(self, body):
        self.body = body
        self.graph = body.graph
        self.result = None

    def __call__(self):
        self.result = self.body()
        return self.result


def _npu_rewrite_singleton_full(text, orig_ndim, real_ndim):
    """Rewrite full literals matching the pre-split singleton shape."""
    if orig_ndim == real_ndim:
        return text
    old_shape = str([1] * orig_ndim)
    new_shape = str([1] * real_ndim)
    return text.replace(f"tl.full({old_shape},", f"tl.full({new_shape},")


def _npu_constant_index_assert_shape(var_shape, orig_ndim, real_ndim):
    """Expected shape of a constant ``index_expr``/``value_expr`` value.

    A constant index has no range symbol, so deriving the shape from the index
    expression reports rank 0; trust the recorded CSE shape instead, and mirror
    the rank extension the linearize fixup applies to the emitted ``tl.full``
    text. Splitting a range tree into several register axes raises the final
    rank without changing the singleton extents, and the fixup rewrites exactly
    the all-singleton literal of the pre-split rank
    so the recorded shape grows under
    the same condition and no other.

    A recorded all-singleton shape of a different rank is left alone: the text
    carrying it is not the literal the fixup matches. That is the normalized
    rank-one constant of a kernel whose pre-split rank is >= 2, where
    ``NPUTritonKernel.indexing`` rewrote both the metadata and the text down to
    ``tl.full([1], ...)``.
    """
    shape = tuple(var_shape)
    if shape == (1,) * orig_ndim:
        return (1,) * real_ndim
    return shape


def _npu_numel_is_one(numel):
    """Is ``numel`` one, as far as the shape environment can tell?

    ``numel == 1`` on a sympy expression is a structural comparison: a symbol
    that ShapeEnv has already proven equal to one still compares False. Ask
    sizevars for symbolic expressions so the predicate stays guard-aware
    instead of silently treating a provably-unit symbolic axis as non-unit.
    Literal integers (both 1 and non-1) are answered without touching sizevars,
    so the common path avoids graph/sizevars overhead.
    """
    if isinstance(numel, (int, sympy.Integer)):
        return int(numel) == 1
    if numel == 1:
        return True
    sizevars = getattr(V.graph, "sizevars", None)
    if sizevars is None:
        return False
    return sizevars.statically_known_equals(numel, 1)


def _npu_kernel_is_degenerate(kernel):
    # Mirrors the constant override's degeneracy predicate.
    if kernel.triton_tensor_ndim() == 0:
        return True
    return all(
        _npu_numel_is_one(tree.numel)
        for tree in kernel.range_trees
        if not tree.is_reduction and getattr(tree, "tensor_dim", 0) is not None
    )


def _npu_format_masked_load_other(other_value, dtype: torch.dtype) -> str:
    """Format ``other`` for a masked constant-index ``tl.load``.

    Uses explicit ``is not None`` checks so falsy values (``False``, ``0``,
    ``0.0``) keep their requested fill instead of falling back to defaults.
    When ``other_value`` is ``None``, returns the zero literal matching
    ``dtype``.
    """
    if other_value is None:
        if dtype.is_floating_point:
            return "0.0"
        if dtype == torch.bool:
            return "False"
        return "0"
    if dtype == torch.bool and isinstance(other_value, (bool, int, float)):
        return constant_repr(bool(other_value))
    if dtype.is_floating_point and isinstance(other_value, (bool, int)):
        return constant_repr(float(other_value))
    if not dtype.is_floating_point and dtype != torch.bool:
        if isinstance(other_value, bool):
            return constant_repr(int(other_value))
        if (
            isinstance(other_value, float)
            and math.isfinite(other_value)
            and other_value == int(other_value)
        ):
            return constant_repr(int(other_value))
    return constant_repr(other_value)


def _npu_masked_scalar_load_shape(var_shape, reduction_shape):
    """Expected shape of a constant-index load whose value upstream masked.

    A constant index makes the load itself a scalar, but upstream's ``load()``
    may broadcast it to the expand shape and then mask it against the load's
    mask vars (``tl.broadcast_to`` + ``tl.where``). The var it returns is that
    masked value, whose rank comes from the mask, not from the index. Upstream
    recorded that shape correctly, so map the recorded shape into the
    linearized layout instead of using the index's rank 0.

    ``var_shape == (1,)`` keeps the pre-existing singleton answer verbatim.
    Otherwise ``reduction_shape`` does the mapping, and a ``None`` from it means
    **give up on the assertion** (fail-open): the caller stores ``None``, which
    marks this var -- and its whole consumer chain -- unknown and emits no
    assertion for it. That is deliberately NOT the semantics of the sibling
    ``promoted_rtree`` branch at the call site, which already holds a known
    per-axis index shape and only merges the recorded full-block shape into its
    singleton axes, so an unmappable recorded shape there leaves the known
    shape (and its assertion) in place. Here there is no known shape to fall
    back to -- the index says rank 0, which we have just established is wrong
    -- so the only truthful answer is "unknown".
    """
    if tuple(var_shape) == (1,):
        return (1,)
    return reduction_shape(tuple(var_shape))


class NPUTritonKernelOverrides(TritonKernelOverrides):
    @staticmethod
    def masked(mask, body, other):
        """``ops.masked`` with the two NPU-side facts its result needs.

        ``masked`` runs an inner graph, so ``update_on_args`` cannot derive the
        result from its operands and lists it as opaque (TOP). Both facts are
        seeded here, where the body's own result is in hand: the shape op (only
        under the strict shape asserts) and the axis-sym fact, which is the
        union of the mask's, the body result's and the fill's -- exactly the
        operand-union rule the opaque list suppressed.

        The body instrumentation is skipped entirely -- upstream is called
        with the raw body -- when both of its consumers are off: the strict
        shape asserts and the select-lane rewrite (``select_extract_slice``,
        on by default). ``test_linearize_shape.py`` pins that contract from
        both sides: ``test_disabled_delegates_to_upstream`` (both off ->
        parent sees the raw body) and ``test_select_lane_enabled_wraps_body``
        (rewrite on -> parent sees the wrapper).
        """
        if not (
            config.test_configs.runtime_triton_shape_assert
            or ncfg.select_extract_slice
        ):
            return TritonKernelOverrides.masked(mask, body, other)
        tracked_body = _ShapeTrackedMaskedBody(body)
        result = TritonKernelOverrides.masked(mask, tracked_body, other)
        if (
            config.test_configs.runtime_triton_shape_assert
            and isinstance(result, NPUTritonCSEVariable)
            and result is not tracked_body.result
        ):
            op = result._npu_shape_op
            if op is not None:
                name, args, _ = op
                if name == "where" and len(args) == 3 and args[1] is tracked_body.result:
                    fill = args[2]
                    if isinstance(fill, NPUTritonCSEVariable) and fill._npu_shape_op is None:
                        fill._npu_shape_op = ("identity", (tracked_body.result,), {})
        if isinstance(result, NPUTritonCSEVariable):
            syms = set()
            for operand in (mask, tracked_body.result, other):
                fact = _npu_axis_syms_of(operand)
                if fact is None:
                    syms = None
                    break
                syms |= fact
            result._npu_axis_syms = None if syms is None else frozenset(syms)
        return result


    @staticmethod
    @maybe_upcast_float32()
    def rsqrt(x):
        return f"tl.rsqrt({x})"

    @staticmethod
    @maybe_upcast_float32()
    def log1p(x):
        """``log(1 + x)`` with the addition's rounding error compensated.

        CANN's ``libdevice.log1p`` is ``log(1 + x)`` on the vector path, so it
        rounds ``1 + x`` to fp32 before taking the log, so inputs below half
        an fp32 ulp of 1 collapse to 0 (measured on Ascend 910B4: log1p(1e-8)
        == 0 although the result is 1e-8, log1p(1e-7) == 1.19e-7, 19% high).
        npu_triton_helpers.log1p adds the bits dropped by that addition back
        and matches a float64 reference to <= 2 ulp over 400k fp32 samples
        spanning (-1, 1] and [1, 1e6], x = -1 included (stays -inf). Every
        generated triton_experimental wrapper imports npu_triton_helpers.
        Pinned by test/_inductor/triton_experimental/test_log1p_generate_list.py.
        """
        return f"npu_triton_helpers.log1p({x})"

    @staticmethod
    def minimum(a, b):
        return f"npu_triton_helpers.minimum({a}, {b})"

    @staticmethod
    def maximum(a, b):
        return f"npu_triton_helpers.maximum({a}, {b})"

    @staticmethod
    def randint64(seed, offset, low, high):
        # u64 div/rem is out of spec on memory-based targets (910B family):
        # those route to the vendor signed-i64 helper, bitwise-equal to the
        # upstream u64 implementation on the whole span domain
        # 0 < high - low <= 2**64 - 1 (no u64 div/rem/compare, exact for
        # dynamic bounds too). A5 keeps the upstream implementation.
        if device_props.is_a5():
            return f"upstream_triton_helpers.randint64({seed}, {offset}, {low}, {high})"
        return f"npu_triton_helpers.randint64({seed}, {offset}, {low}, {high})"

    @staticmethod
    def lt(a, b):
        return f"npu_triton_helpers.lt({a}, {b})"

    @staticmethod
    def gt(a, b):
        return f"npu_triton_helpers.gt({a}, {b})"

    @staticmethod
    def le(a, b):
        return f"npu_triton_helpers.le({a}, {b})"

    @staticmethod
    def ge(a, b):
        return f"npu_triton_helpers.ge({a}, {b})"

    @staticmethod
    def remainder(a, b):
        """Floor-mod sign correction rewritten to dodge triton-ascend #2290.

        Upstream builds the predicate as ``(signbit(r) != signbit(b))``; when the
        divisor is a true-valued scalar, triton-ascend folds ``vec_bool !=
        scalar_bool`` to all-true and over-corrects every ``r != 0`` lane by ``+b``.
        Expand it against 0 instead — ``(r != 0) & ((r < 0 & b > 0) | (r > 0 & b <
        0))`` — same values, single fused kernel, no bool-vs-bool ``!=``.

        Not covered (separate triton-ascend defects): integer ``b == 0`` (``% 0``
        returns -1, eager returns the dividend), and 0-dim f16/bf16 scalar divisors
        under Inductor test instrumentation (shape-assert miscompile).

        Remove this override once the deployed closed-source bishengir-compile
        carries the #2290 fix (a triton-ascend source commit is not the trigger).
        """
        r = ops.mod(a, b)
        zero = ops.constant(0, torch.int32)
        cond = ops.and_(
            ops.ne(r, zero),
            ops.or_(
                ops.and_(ops.lt(r, zero), ops.gt(b, zero)),
                ops.and_(ops.gt(r, zero), ops.lt(b, zero)),
            ),
        )
        return ops.where(cond, ops.add(r, b), r)

    @staticmethod
    def to_dtype(x, dtype: torch.dtype, src_dtype=None, use_compute_types=True):
        if dtype == torch.float64:
            _mark_demoted_fp64()
            dtype = torch.float32
        elif dtype == torch.int64 and not getattr(
            V.kernel, "_npu_int64_exempt", False
        ):
            dtype = torch.int32
        return TritonKernelOverrides.to_dtype(x, dtype, src_dtype, use_compute_types)

    @classmethod
    def constant(cls, value, dtype):
        # int64->int32 demotion is only safe while the value fits int32; an
        # out-of-range int64 constant (masked-reduction identity INT64_MIN/MAX)
        # wraps to 0/-1 through tl.int32. Keep those native tl.int64 and flag
        # the kernel so codegen_kernel skips its *i64 pointer downcast (else the
        # value re-truncates through the *i32 store/output pointer on write-back).
        if dtype == torch.int64 and not _npu_int_fits_int32(value):
            V.kernel._npu_has_wide_i64_const = True
            return _npu_wide_int_constant(value)
        if dtype == torch.float64:
            _mark_demoted_fp64()
            dtype = torch.float32
        elif dtype == torch.int64 and not getattr(
            V.kernel, "_npu_int64_exempt", False
        ):
            dtype = torch.int32
        from torch._inductor.codegen.triton import TritonOverrides

        # Degenerate non-linearized kernels also need a scalar constant: a [1]
        # block value cannot be stored through a scalar pointer on Triton-Ascend.
        if _npu_kernel_is_degenerate(V.kernel):
            return V.kernel.cse.generate(
                V.kernel.compute,
                TritonOverrides.constant(value, dtype),
                dtype=upcast_compute_type(dtype),
                shape=(),
            )
        return super().constant(value, dtype)

    @staticmethod
    def _track_index_expr_shape(emit, expr, dtype):
        kernel = V.kernel
        if not (kernel._npu_linearize and config.test_configs.runtime_triton_shape_assert):
            return emit(expr, dtype)

        # The prepared index can drop axes that still appear in the original
        # expression. Record the expression used to emit the value.
        previous = getattr(kernel, "_npu_index_expr_capture", None)
        prepared = []
        kernel._npu_index_expr_capture = prepared
        try:
            result = emit(expr, dtype)
        finally:
            kernel._npu_index_expr_capture = previous
            if previous is not None:
                previous.extend(prepared)
        if (
            len(prepared) == 1
            and prepared[0] != expr
            and isinstance(result, NPUTritonCSEVariable)
            and result._npu_shape_op is None
        ):
            result._npu_shape_op = ("index_expr", (prepared[0],), {})
        return result

    @classmethod
    def index_expr(cls, expr, dtype):
        return cls._track_index_expr_shape(cls._emit_index_expr, expr, dtype)

    @classmethod
    def _emit_index_expr(cls, expr, dtype):
        expr = _materialize_trunc_to_float_expr(expr, dtype)
        indexing = V.kernel.indexing(
            expr, block_ptr=False, tma_compatibility_checker=None
        )
        if not isinstance(indexing, IndexingOptions):
            raise AssertionError(f"expected IndexingOptions, got {type(indexing)}")

        dense_shape = getattr(indexing, "_npu_dense_broadcast_shape", None)
        if dense_shape is not None:
            shape = dense_shape
        elif indexing.expand_shape:
            shape = indexing.expand_shape
        else:
            shape = TritonSymbols.get_block_shape(indexing.index)

        index_dtype = V.kernel.get_index_dtype_as_torch_dtype()
        if dtype in (torch.int32, torch.int64):
            cast_dtype = index_dtype
        else:
            cast_dtype = dtype
        output_dtype = upcast_compute_type(cast_dtype)
        var = V.kernel.cse.generate(
            V.kernel.compute,
            cls.to_dtype(f"({indexing.index_str})", cast_dtype),
            dtype=output_dtype,
            bounds=get_bounds_index_expr(expr),
            shape=shape,
        )
        if dense_shape is not None and isinstance(var, NPUTritonCSEVariable):
            var._npu_dense_broadcast_shape = dense_shape
        var.mask_vars = indexing.mask_vars
        return var

    @classmethod
    def value_expr(cls, expr, dtype):
        type_fn = (
            _npu_value_type_str
            if getattr(V.kernel, "_npu_int64_exempt", False)
            else _upstream_triton_type
        )
        return cls._track_index_expr_shape(
            lambda value, value_dtype: _npu_value_expr(cls, value, value_dtype, type_fn=type_fn),
            expr,
            dtype,
        )

    @staticmethod
    def extract_slice(x, offsets, sizes, strides):
        """Register-level tile slice (bishengir CANN ``extract_slice``).

        First-class op form of the select-lane rewrite: ``x`` is a loaded tile
        that carries an extra local lane axis; ``extract_slice`` squeezes the
        chosen lane back out so downstream ops see the original tile shape.
        ``offsets``/``sizes``/``strides`` are per-tile-dim lists (Python lists
        or pre-rendered strings). Import is injected by gen_triton_ext_imports
        under NPU_SELECT_EXTRACT_SLICE.
        """
        def _fmt(v):
            return v if isinstance(v, str) else "[" + ", ".join(map(str, v)) + "]"

        return f"extract_slice({x}, {_fmt(offsets)}, {_fmt(sizes)}, {_fmt(strides)})"

    @staticmethod
    def index_select(src_name, weight_index, indirect_var, set_indirect, bound):
        """A5 CANN register row gather (``aten.embedding`` fast path).

        Emits ``extension.custom("__builtin_index_select", weight, idx, dim=0,
        ...)`` for the canonical embedding gather: a 2-D weight ``[V, H]``, gather
        along dim 0, a single indirect row axis, and a fully-resident contiguous
        inner ``H`` (stride 1). The op computes ``out[i][:] = weight[idx[i]][:]``
        as one register gather instead of ``H``-strided indirect ``tl.load``.

        Anything outside that shape (multiple indirect axes, tiled/strided H,
        non-unit inner stride, missing tile blocks) falls back to the plain
        indirect ``tl.load`` -- identical to the upstream gather -- so correctness
        never depends on the template applying. NOTE: the extension op only
        lowers on A5 (910_95); this path is gated by config.cann_index_select +
        is_a5() at the lowering layer and NEEDS A5 DEVICE VALIDATION (the mask /
        end-offset handling in particular).
        """
        from torch._inductor.utils import triton_type
        kernel = V.kernel

        def fallback_load(_reason):
            # weight_index already carries the indirect (TMP) symbol; the plain
            # load path (super().load -> indexing()) reproduces the upstream
            # H-strided gather exactly.
            return kernel.load(src_name, weight_index)

        try:
            if kernel.inside_reduction:
                # The gather's full-residency assumption breaks inside the r-tree loop.
                return fallback_load("inside reduction kernel")
            tmp_syms = [s for s in weight_index.free_symbols
                        if symbol_is_type(s, SymT.TMP)]
            if len(tmp_syms) != 1:
                return fallback_load("not exactly one indirect axis")
            tmp = tmp_syms[0]
            coeffs = weight_index.as_coefficients_dict()
            row_stride = coeffs.get(tmp, None)          # == H (weight row stride)
            if not isinstance(row_stride, (int, sympy.Integer)) or int(row_stride) <= 0:
                return fallback_load("indirect stride not a positive int")
            H = int(row_stride)

            # Contiguous inner axes: every non-TMP symbol must be a real tiling
            # x-node, and the whole contiguous part must be a single stride-1
            # inner axis (the H lanes). Reject constant offsets / multi-axis H.
            inner_syms = [s for s in weight_index.free_symbols if s is not tmp]
            if len(inner_syms) != 1:
                return fallback_load(f"inner part not a single axis: {inner_syms}")
            h_sym = inner_syms[0]
            if int(coeffs.get(h_sym, 0)) != 1:
                return fallback_load("inner axis stride != 1")
            h_node = kernel.range_tree_nodes.get(h_sym)
            if h_node is None:
                return fallback_load("inner axis is not a range-tree node")
            # H must be fully resident in the tile (one block), so start_offset
            # into the row is 0 and end_offset spans the whole H lane count.
            if not V.graph.sizevars.statically_known_equals(h_node.length, H):
                return fallback_load("inner H axis is tiled (not fully resident)")
            h_block = f"real_block_{h_node.name}"

            # Row axis: the tiling axis the index tile depends on (its mask var).
            row_masks = [m for m in getattr(indirect_var, "mask_vars", ())
                         if m.endswith("mask") and m != "xmask"]
            if len(row_masks) != 1:
                return fallback_load(f"index tile spans !=1 masked axis: {row_masks}")
            row_name = row_masks[0][:-len("mask")]
            row_block = f"real_block_{row_name}"

            dtype = V.graph.get_dtype(src_name)
            tt = triton_type(dtype)
            w = kernel.args.input(src_name)
            cse, buf = kernel.cse, kernel.compute
            # The gather result broadcasts exactly like a plain load of
            # ``weight_index`` -- reuse that block shape so downstream (the store)
            # sees a consistently shaped tile. The reshape/full intermediates are
            # referenced only inside the opaque extension string, so their shape
            # only needs to satisfy the CSE-var assertion.
            out_shape = TritonSymbols.get_block_shape(weight_index)
            idx_shape = getattr(indirect_var, "shape", out_shape)

            idx1d = cse.generate(
                buf, f"tl.reshape({indirect_var}, ({row_block}, ))",
                dtype=indirect_var.dtype, shape=idx_shape)
            out_buf = cse.generate(
                buf, f"tl.full(({row_block}, {h_block}), 0, dtype={tt})",
                dtype=dtype, shape=out_shape)
            gathered = cse.generate(
                buf,
                f'extension.custom("__builtin_index_select", {w}, {idx1d}, '
                f'dim=0, bound={int(bound)}, '
                f'end_offset=({row_block}, {h_block}), start_offset=(0, 0), '
                f'src_stride=({H}, 1), out={out_buf})',
                dtype=dtype, shape=out_shape)
            return gathered
        except Exception as e:
            return fallback_load(f"exception {e!r}")


def _npu_schedule_has_upsample_nearest2d_backward(node_schedule):
    """IR-stage marker: does this kernel's schedule contain the TE
    nearest2d-backward lowering?

    The 3.2.x fulltile-x0 crash evidence (see
    ``npu_triton_heuristics._fulltile_x0_dangerous``) is scoped to kernels
    carrying ``aten.upsample_nearest2d_backward.default``: probed non-TE
    multi-node full-tile kernels compile fine, so the candidate filter is
    gated on this marker instead of the x-chain shape alone. The scan runs
    at codegen time on scheduler nodes -- each output buffer's FX origins
    are compared against the aten overload -- and never inspects generated
    kernel text. A schedule that cannot be read reports False, i.e.
    candidates stay unfiltered (pre-fix behavior).

    This is only the op half of the marker: the filter is gated on
    :func:`_npu_upsample_nearest2d_backward_marker`, which also requires the
    kernel to have emitted indirect loads.
    """
    target = torch.ops.aten.upsample_nearest2d_backward.default
    for entry in node_schedule or ():
        if entry is None:
            continue
        try:
            outputs = list(entry.get_outputs())
        except Exception:
            continue
        for sched_buf in outputs:
            ir_buf = getattr(sched_buf, "node", None)
            if ir_buf is None:
                continue
            try:
                origins = tuple(ir_buf.get_origins())
            except Exception:
                origins = ()
            for origin in origins:
                if getattr(origin, "target", None) == target:
                    return True
    return False


def _npu_upsample_nearest2d_backward_marker(num_indirect_loads, node_schedule):
    """Marker value consumed by the fulltile-x0 candidate filter.

    Two independent facts have to hold, and both are read from the IR/codegen
    state, never from generated kernel text:

    - the kernel's schedule carries ``aten.upsample_nearest2d_backward.default``
      (:func:`_npu_schedule_has_upsample_nearest2d_backward`);
    - the kernel actually emitted indirect (gather) loads.

    The second condition is what keeps the exact-ratio backward path out of
    the filter: it lowers to ``avg_pool2d``, so its kernel still carries the
    FX origin of the backward op while emitting no indirect load, and every
    probed compiler abort carried the gather addressing. Without this gate
    the filter clamps the candidate ladder of a plain pointwise kernel
    (measured 2.68x device regression on the 2x bf16 fused upsample path).
    """
    if not isinstance(num_indirect_loads, int) or num_indirect_loads <= 0:
        return False
    return _npu_schedule_has_upsample_nearest2d_backward(node_schedule)


class _NPULinearizeLayoutState:
    """Deferred-render layout for the online-softmax emission lines.

    The combine call and its resize slices are emitted before linearize
    re-anchors the reduction slot.  Binding the emitted lines to this
    state makes the final text come from the post-linearize layout
    directly, instead of a post-hoc per-line text rewrite.  Until
    finalize() runs the state holds the pre-linearize layout, so an
    unfinalized render matches upstream's emission."""

    def __init__(self, dense_sizes, r_slots, reduction_dim):
        self.dense_sizes = tuple(str(s) for s in dense_sizes)
        self.r_slots = frozenset(int(i) for i in r_slots)
        # reduction_dim may be None when the state is created by the emission
        # proxy before the online-softmax path supplies the real dim; finalize
        # overwrites it, and render_dim is only reached with a real dim.
        self.reduction_dim = reduction_dim

    def finalize(self, real_sizes, r_slots, real_reduction_dim: int) -> None:
        self.dense_sizes = tuple(str(s) for s in real_sizes)
        self.r_slots = frozenset(int(i) for i in r_slots)
        self.reduction_dim = int(real_reduction_dim)

    def render_dim(self) -> str:
        return str(self.reduction_dim)

    def resize_slice_str(self):
        ndims = len(self.dense_sizes)
        if ndims <= 1:
            return None
        slots = (
            ["None" if i in self.r_slots else ":" for i in range(ndims)]
            if self.r_slots
            else [":"] * (ndims - 1) + ["None"]
        )
        return f"[{', '.join(slots)}]"

    def render_resize(self, value: str) -> str:
        slice_str = self.resize_slice_str()
        return (
            f"triton_helpers.promote_to_tensor({value})"
            if slice_str is None
            else f"{value}{slice_str}"
        )

    def row_state_size_str(self) -> str:
        return f"[{', '.join(s for i, s in enumerate(self.dense_sizes) if i not in self.r_slots)}]"


class _NPUDeferredLine(DeferredLineBase):
    """A kernel line rendered lazily from the linearize layout state, so the
    emitted text always reflects the final slot layout."""

    def __init__(self, state, render_fn, line: str, prefix: str = ""):
        super().__init__(line)
        self._state = state
        self._render_fn = render_fn
        self._prefix = prefix

    def __call__(self) -> str:
        return f"{self._prefix}{self._render_fn(self._state)}"

    def _new_line(self, line: str):
        leading = line[: len(line) - len(line.lstrip(" "))]
        new = type(self)(self._state, self._render_fn, line, prefix=leading)
        # Propagate the post-loop marker through with_prefix/splice chains:
        # the scans recognize the flush pair by this attribute, and a
        # re-prefixed copy without it would be swept back into the loops.
        if getattr(self, "_is_post_loop_flush", False):
            new._is_post_loop_flush = True
        return new


class _NPURowStateEmission:
    """Armed accumulator-init emission context for one reduction() call.

    The upstream giant reduction method writes the scalar-accumulator init
    lines inline (no method-level hook, no CSE mediation), so the writeline
    proxy must recognize them at the choke point.  This context carries the
    structured facts those lines need -- identity constant and accumulator
    type, computed here from the same sources upstream reads
    (Reduction.default_accumulator / triton_acc_type / iinfo) -- and the
    CSE births inside the armed call register the line names they will use
    (the accumulator's own name, the arg-reduce index init derived from it,
    the online-softmax max/sum inits derived from the result variable).
    The proxy consumes the registry to born-defer the init lines; the
    registry lives only for the armed call, so it cannot misfire on later
    lines."""

    __slots__ = ("state", "pending", "acc_init", "index_init", "max_init", "sum_init")

    def __init__(self, state):
        self.state = state
        # lhs name -> (identity_text, acc_type_text)
        self.pending = {}
        self.acc_init = None
        self.index_init = None
        self.max_init = None
        self.sum_init = None


class _NPUEmissionProxy:
    """Writeline proxy over the kernel body buffer.  The upstream giant
    reduction method writes per-row accumulator inits and resize slices
    inline (no method-level hook, no CSE mediation), so the interception
    happens at the writeline choke point, but the dispatch is structural:
    an init line is recognized by its CSE birth registration
    (``_NPURowStateEmission.pending``, armed per reduction() call) and a
    resize line by the layout state its LHS variable was born bound to
    (``NPUTritonCSEVariable._npu_layout_state``).  Matching lines are born
    as deferred lines rendering from the post-linearize layout; the
    generated text is never parsed for facts (the former shape-token,
    value/type and name-gate widening parses are gone -- wide identities
    are demoted at the source in _npu_default_accumulator instead)."""

    def __init__(self, inner, kernel, orig_write=None):
        self._inner = inner
        self._kernel = kernel
        # When the buffer's writeline is patched at instance level to route
        # through this proxy, `inner.writeline` IS this proxy -- keep the
        # pre-patch bound method for the write-out or it recurses forever.
        self._orig_write = orig_write if orig_write is not None else inner.writeline

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _init_deferred(self, line):
        armed = getattr(self._kernel, "_npu_acc_emission", None)
        if armed is None or not armed.pending:
            return None
        lhs, sep, rhs = line.partition(" = ")
        if not sep:
            return None
        name = lhs.strip()
        record = armed.pending.pop(name, None)
        if record is None or "tl.full(" not in rhs:
            # Not the registered init line (the giant method writes exactly
            # one per registered name); restore and pass through unchanged.
            if record is not None:
                armed.pending[name] = record
            return None
        identity, acc_type = record
        return _NPUDeferredLine(
            armed.state,
            lambda s, n=name, i=identity, t=acc_type: (
                f"{n} = tl.full({s.row_state_size_str()}, {i}, {t})"
            ),
            line,
        )

    def _resize_deferred(self, line):
        lhs, sep, rhs = line.partition(" = ")
        if not sep:
            return None
        var = self._kernel.cse.varname_map.get(lhs.strip())
        state = getattr(var, "_npu_layout_state", None) if var is not None else None
        if state is None:
            return None
        old_slice = state.resize_slice_str()
        if not old_slice or not rhs.endswith(old_slice):
            return None
        src = rhs[: -len(old_slice)]
        if not src.endswith(("_max", "_sum")):
            return None
        return _NPUDeferredLine(
            state,
            lambda s, l=lhs.strip(), src=src: f"{l} = {s.render_resize(src)}",
            line,
        )

    def writeline(self, line):
        if isinstance(line, str):
            deferred = self._init_deferred(line) or self._resize_deferred(line)
            if deferred is not None:
                line = deferred
        self._orig_write(line)


# ``aten.bucketize`` keeps its binary-search state in ``indexing_dtype``, which
# is ``tl.int64`` whenever the result is int64; AIV has no fast int64
# arithmetic, so each of the log2(BOUNDARIES_SIZE) iterations pays an emulated
# int64 add / divide / compare on the whole tile. The state only ranges over
# ``[0, BOUNDARIES_SIZE]``, and the widest intermediate is ``high + low``
# (2 * size) plus the mask's ``mid * BOUNDARIES_STRIDE``, so an int32 state is
# exact while those bounds fit. The decision lives in the kernel instead of a
# global ``triton_helpers`` patch: the helper is shared by every backend in the
# process, and only the TE codegen may lower this op.
_BUCKETIZE_INT32_STATE_LIMIT = 2**30


def _bucketize_int32_state_ok(boundaries, sizevars=None) -> bool:
    """Whether the bucketize search state provably fits in int32.

    ``mid = (high + low) // 2`` reaches ``2 * BOUNDARIES_SIZE`` and the mask
    index ``mid * BOUNDARIES_STRIDE + boundary_indices`` stays below
    ``BOUNDARIES_UNDERLYING_NUMEL``, so an int32 state is exact only when the
    size and the storage extent are compile-time constants within int32.
    Symbolic sizes keep the upstream int64 state.
    """
    if sizevars is None:
        sizevars = V.graph.sizevars
    size, underlying, stride = boundaries[1], boundaries[2], boundaries[3]
    if not sizevars.statically_known_equals(stride, 1):
        return False
    if not sizevars.statically_known_lt(size, _BUCKETIZE_INT32_STATE_LIMIT):
        return False
    return sizevars.statically_known_lt(size + underlying, 2**31)


class NPUTritonKernel(TritonKernel):
    overrides = NPUTritonKernelOverrides  # type: ignore[assignment]
    _npu_disable_linearize = False

    @functools.cached_property
    # Mirrors upstream TritonKernel.use_scalar_accumulators
    # (torch/_inductor/codegen/triton.py) with one widening: the device
    # predicate admits "npu" alongside "cuda".  The body is copied because
    # super() would return False on the device check before the shared
    # conditions are observable; keep in sync when upstream changes its
    # envelope.
    def use_scalar_accumulators(self) -> bool:
        """
        Per-row accumulators for every reduction of a large inner reduction
        loop: each block is reduced along the reduction dim before it is folded
        into the running state, so only the per-row state stays live. The path
        is taken around an online softmax, whose shapes were swept; the arg and
        plain reductions fused with it (Domino cross entropy) are scalarized
        alongside. The size, load and full-size output limits come from that
        sweep.
        """
        features = self.features
        if (
            not getattr(config.triton, "scalar_accumulators", False)
            # Which signed zero wins a strict max depends on the reduction
            # block, so strict mode keeps the single-config vector path.
            or getattr(config, "strict_signed_zero", False)
            or getattr(self, "is_combo_kernel", False)
            or self.cooperative_reduction
            # Nested and sub-parent reductions emit extra nodes into the grid.
            or getattr(
                features, "indexing_node_schedule", features.node_schedule
            ) is not features.node_schedule
            or self.num_reduction_dims != 1
            or torch.version.hip is not None
            or V.graph.get_current_device_or_throw().type not in ("cuda", "npu")
            or V.graph.sizevars.optimization_hint(features.reduction_numel) <= 4096
            or features.get_reduction_hint(self.tiling_scores) != ReductionHint.INNER
        ):
            return False
        online_softmax_nodes = 0
        for node in features.reduction_nodes():
            buf = node.node
            # tl.reduce cannot take int1; bool-typed reductions keep the vector
            # path, which casts after the loop.
            if not isinstance(buf, ir.ComputedBuffer) or buf.get_dtype() == torch.bool:
                return False
            reduction_type = buf.get_reduction_type()
            if reduction_type == "online_softmax_reduce":
                online_softmax_nodes += 1
            elif reduction_type not in ARG_REDUCTION_TYPES + PLAIN_REDUCTION_TYPES:
                return False
        # The sweep covered kernels with one or two online softmaxes.
        if online_softmax_nodes not in (1, 2):
            return False
        nodes = OrderedSet(features.scheduler_nodes())
        produced = OrderedSet(
            buf.get_name() for node in nodes for buf in node.get_outputs()
        )
        loads = OrderedSet(
            dep
            for node in nodes
            for dep in node.read_writes.reads
            if isinstance(dep, dependencies.MemoryDep) and dep.name not in produced
        )
        if len(loads) > 3:
            return False
        sizevars = V.graph.sizevars
        full_numel = sizevars.optimization_hint(
            features.numel * features.reduction_numel
        )
        full_size_outputs = sum(
            any(user.node not in nodes for user in buf.users)
            and sizevars.optimization_hint(buf.node.get_numel()) >= full_numel
            for node in nodes
            for buf in node.get_outputs()
        )
        return full_size_outputs <= 1

    def _npu_online_softmax_layout_state(self, dim=None):
        state = getattr(self, "_npu_lin_layout_state", None)
        if state is None:
            r_slots = frozenset(
                t.tensor_dim
                for t in self.range_trees
                if t.is_reduction and t.tensor_dim is not None
            )
            state = _NPULinearizeLayoutState(
                self.dense_size_list(), r_slots, dim
            )
            self._npu_lin_layout_state = state
        elif state.reduction_dim is None and dim is not None:
            # The emission proxy creates the cached state with dim=None
            # before the online-softmax path supplies the real dim; backfill
            # it here or a finalize-skipped kernel renders render_dim() as
            # the literal string "None".
            state.reduction_dim = int(dim)
        return state

    def _online_softmax_reduce(
        self, buffer, accumulator_max, accumulator_sum, dim, dtype: torch.dtype
    ):
        """Deferred-render variant: the combine call's dim argument and the
        resize slices are bound to the linearize layout state, so the final
        text reflects the post-linearize slot layout without a post-hoc
        per-line rewrite.  Falls back to upstream for multi reduction dims,
        where the resize shape semantics exceed the state's scope."""
        if self.num_reduction_dims != 1 or getattr(self, "no_x_dim", False):
            return super()._online_softmax_reduce(
                buffer, accumulator_max, accumulator_sum, dim, dtype
            )
        state = self._npu_online_softmax_layout_state(dim)
        accumulator_max = self.reduction_collapse_dims(buffer, accumulator_max, dtype)
        accumulator_sum = self.reduction_collapse_dims(buffer, accumulator_sum, dtype)
        result_max, result_sum = [str(self.cse.newvar(dtype=dtype)) for _ in range(2)]
        extra = (
            f", {config.strict_signed_zero}"
            if hasattr(config, "strict_signed_zero")
            else ""
        )
        flush_line = _NPUDeferredLine(
            state,
            lambda s, rm=result_max, rs=result_sum, am=str(accumulator_max), a_s=str(accumulator_sum), ex=extra: (
                f"{rm}, {rs} = triton_helpers.online_softmax_reduce("
                f"{am}, {a_s}, {s.render_dim()}, {config.use_fast_math}{ex})"
            ),
            f"{result_max}, {result_sum} = triton_helpers.online_softmax_reduce(<npu_rdim>)",
        )
        # Mark the flush pair post-loop: the multi-pass rewrite scans treat
        # these lines as post-loop content and never sink them into the
        # nested tile loops (the consuming pass needs the FINAL accumulator
        # state from outside the loop).
        flush_line._is_post_loop_flush = True
        buffer.writeline(flush_line)
        for result_var in (result_max, result_sum):
            buffer.writeline(
                _NPUDeferredLine(
                    state,
                    lambda s, v=result_var: f"{v} = {s.render_resize(v)}",
                    f"{result_var} = <npu_resize>",
                )
            )
        return result_max, result_sum

    def online_softmax_reduce_final_reduction(
        self, buffer, result_max, result_sum, peer_max, peer_sum, dim, dtype
    ):
        if (
            not self._npu_linearize
            or self.num_reduction_dims != 1
            or getattr(self, "no_x_dim", False)
        ):
            return super().online_softmax_reduce_final_reduction(
                buffer, result_max, result_sum, peer_max, peer_sum, dim, dtype
            )
        accumulator_max = self.reduction_collapse_dims(buffer, peer_max, dtype)
        accumulator_sum = self.reduction_collapse_dims(buffer, peer_sum, dtype)
        state = self._npu_online_softmax_layout_state(dim)
        extra = (
            f", {config.strict_signed_zero}"
            if hasattr(config, "strict_signed_zero")
            else ""
        )
        flush_line = _NPUDeferredLine(
            state,
            lambda s, rm=str(result_max), rs=str(result_sum), am=str(accumulator_max), a_s=str(accumulator_sum), ex=extra: (
                f"{rm}, {rs} = triton_helpers.online_softmax_reduce("
                f"{am}, {a_s}, {s.render_dim()}, {config.use_fast_math}{ex})"
            ),
            f"{result_max}, {result_sum} = triton_helpers.online_softmax_reduce(<npu_rdim>)",
        )
        flush_line._is_post_loop_flush = True
        buffer.writeline(flush_line)
        for result_var in (result_max, result_sum):
            buffer.writeline(
                _NPUDeferredLine(
                    state,
                    lambda s, v=result_var: f"{v} = {s.render_resize(v)}",
                    f"{result_var} = <npu_resize>",
                )
            )
        return result_max, result_sum

    def bucketize(
        self,
        values,
        boundaries,
        boundary_indices,
        indexing_dtype: torch.dtype,
        right: bool,
        sorter=None,
        sorter_indices=None,
    ):
        """Run the upstream binary search with an int32 state on AIV.

        The observable dtype is restored by a widening cast, so the kernel
        still returns int64 when ``indexing_dtype`` is int64. Shapes whose
        bounds are not provably safe (symbolic sizes, non-unit stride, or a
        sorter) keep the upstream int64 state.
        """
        if (
            indexing_dtype != torch.int64
            or sorter is not None
            or not _bucketize_int32_state_ok(boundaries)
        ):
            return super().bucketize(
                values,
                boundaries,
                boundary_indices,
                indexing_dtype,
                right,
                sorter,
                sorter_indices,
            )
        result = super().bucketize(
            values,
            boundaries,
            boundary_indices,
            torch.int32,
            right,
            sorter,
            sorter_indices,
        )
        widened = self.cse.generate(
            self.compute,
            f"{result}.to(tl.int64)",
            dtype=torch.int64,
            shape=result.shape,
        )
        widened.mask_vars = result.mask_vars
        return widened

    def codegen_shape_assert(self, buffer, var, shape):
        if self._npu_linearize:
            original_shape = tuple(shape)

            def condition():
                final_shape = self._npu_assert_shapes.get(str(var))
                return _shape_assert_condition(var, original_shape if final_shape is None else final_shape)

            buffer.writeline(DelayReplaceLine(
                "__npu_shape_assert__", condition, "tl.static_assert(__npu_shape_assert__)",
            ))
        else:
            condition = _shape_assert_condition(var, shape)
            buffer.writeline(f"tl.static_assert({condition})")

    def _welford(self, buffer, mean, m2, weight, dim, dtype: torch.dtype):
        """The NPU triton compiler asserts on tl.reduce with more than two
        sources ("Only reduce or reduce with index are supported"), which
        breaks triton_helpers.welford's 3-way tuple reduce. Emit the
        algebraically identical parallel-variance combine with plain 2-way
        tl.sum ops instead: total weight, the normalized weight-averaged mean
        (sum_i mean_i * w_i / sum(w), expanded so no unnormalized partial sum
        is ever formed; 0/0-guarded to match welford_combine's
        new_weight==0 branch), then the merged
        m2 = sum(m2_i + w_i*(mean_i - mean_total)^2)."""
        if dim != self.triton_tensor_ndim() - self.num_reduction_dims:
            return super()._welford(buffer, mean, m2, weight, dim, dtype)
        mean, m2, weight = (
            self.reduction_collapse_dims(buffer, value, dtype)
            for value in (mean, m2, weight)
        )

        def reduced_shape(shape):
            return tuple(shape[0:dim] + shape[dim + 1 :])

        weight_var = self.cse.newvar(dtype=dtype, shape=reduced_shape(weight.shape))
        mean_var = self.cse.newvar(dtype=dtype, shape=reduced_shape(mean.shape))
        m2_var = self.cse.newvar(dtype=dtype, shape=reduced_shape(m2.shape))
        buffer.writeline(f"{weight_var} = tl.sum({weight}, {dim})")
        # Normalize each lane's weight BEFORE multiplying by its mean. The
        # direct form sum(mean_i * w_i) accumulates the *unnormalized* total,
        # i.e. rnumel * |mean|: for FP32 inputs near the top of the range
        # (e.g. 65536 elements of 1e34, whose true sum is 6.5e38) the running
        # sum overflows to +inf even though every mean_i and the weighted mean
        # itself are representable. With w_i / sum(w) each term is a convex
        # combination, so every partial sum is bounded by max|mean_i| and no
        # intermediate can exceed the result's own magnitude. Same normalized
        # form welford_combine uses (weight_2 / new_weight); the w_i == 0
        # case is still 0/0-guarded.
        weight_bcast = self.reduction_resize(weight_var)
        buffer.writeline(
            f"{mean_var} = tl.sum({mean} * ({weight} / "
            f"tl.where({weight_bcast} == 0.0, 1.0, {weight_bcast})), {dim})"
        )
        buffer.writeline(f"{mean_var} = tl.where({weight_var} == 0.0, 0.0, {mean_var})")
        mean_bcast = self.reduction_resize(mean_var)
        buffer.writeline(
            f"{m2_var} = tl.sum("
            f"{m2} + {weight} * ({mean} - {mean_bcast}) * ({mean} - {mean_bcast}), {dim})"
        )
        return tuple(
            self.reduction_resize_and_shape(value, value.shape)
            for value in (mean_var, m2_var, weight_var)
        )

    @classmethod
    def gen_common_triton_imports(cls):
        imports = IndentedBuffer()
        imports.splice(super().gen_common_triton_imports())
        imports.splice(
            """
            from torch._inductor.runtime import triton_helpers as upstream_triton_helpers
            from torch_npu._inductor.triton_experimental import npu_triton_helpers
            from torch_npu._inductor.triton_experimental import npu_triton_helpers as triton_helpers
            from torch_npu._inductor.triton_experimental.npu_triton_helpers import libdevice, math as tl_math
            """
        )
        return imports.getvalue()

    @classmethod
    def inductor_meta_common(cls):
        inductor_meta = super().inductor_meta_common()
        # Workers and restored wrappers need the producer's compilation and tuning settings.
        inductor_meta["npu_backend_config"] = {
            "triton_debug": ncfg.triton_debug,
            "enable_vf_fusion": ncfg.enable_vf_fusion,
            "vf_fusion_mode": ncfg.vf_fusion_mode,
            "vf_merge_level": ncfg.vf_merge_level,
            "autotune_enhance": ncfg.autotune_enhance,
            "autotune_fallback": ncfg.autotune_fallback,
            "all_blocks_parallel": ncfg.all_blocks_parallel,
            "elide_reduction_where": ncfg.elide_reduction_where,
            "pointwise_tile_max": ncfg.pointwise_tile_max,
            "tile_align": ncfg.tile_align,
            "pin_xr": ncfg.pin_xr,
            "reduction_multibuffer_mode": ncfg.reduction_multibuffer_mode,
            "reduction_coarsen_factor": ncfg.reduction_coarsen_factor,
            "pointwise_multibuffer_mode": ncfg.pointwise_multibuffer_mode,
            "pointwise_coarsen_factor": ncfg.pointwise_coarsen_factor,
            "enable_persistent_reduction": ncfg.enable_persistent_reduction,
            "persistent_reduction_max_rnumel": ncfg.persistent_reduction_max_rnumel,
            "mix_order_xblock": ncfg.mix_order_xblock,
            "mix_order_num_warps": ncfg.mix_order_num_warps,
            "elide_divisible_xmask": ncfg.elide_divisible_xmask,
            "te_combo_allow_autotune": ncfg.te_combo_allow_autotune,
        }
        return inductor_meta

    def dtype_to_str(self, dtype):
        # The apply_npu_codegen_patches demotion (_triton_type_mapping
        # ["tl.int64"] -> "tl.int32") forces index_dtype to "tl.int32" for every
        # kernel, silently wrapping pointer offsets past 2^31 (e.g.
        # 268435456*x1 for x1 >= 8 in a >2^31-element reduction) into negative
        # addresses that fault on Ascend (507035 / vector core exception).
        # Returning the upstream-native "tl.int64" here restores that signal.
        #
        # SCOPE (audited 2026-08-28; do not trust the old "only the index
        # path is affected" claim): this override reaches EVERY
        # dtype_to_str(torch.int64) call site — the index_dtype derivation
        # (simd.py index_dtype property), the arg-reduction with_index trio
        # (accumulator type AND its torch.iinfo(index_dtype).max sentinel,
        # which MUST stay type-consistent — narrowing one side alone emits
        # tl.full(size, 2**63-1, tl.int32) and breaks compilation), and the
        # reduction intermediate-result cast (upstream
        # reduction_collapse_dims) which is a DATA context. npu_triton_compute_type
        # likewise has no int64->int32 branch and bypasses the mapping, so
        # compute types are not demoted either. As of 2026-08-29 the backend
        # is fully int64-open across ALL routes: the two former seams —
        # value_expr (index-as-value casts) and triton_store_type (int64
        # tensor stores) — are explicitly re-opened via module patches next
        # to npu_triton_compute_type (they previously stayed demoted through
        # the mapping, correct only while stored values fit int32). The
        # remaining demotion surface is the mapping's int64 entry itself,
        # vestigial for this backend (dtype_to_str overridden, patched routes
        # bypass it) and kept for default-backend coexistence in mixed
        # processes; any NEW direct triton_type(torch.int64) call site is
        # caught by the callsite surface pin in
        # test_triton_experimental_int32_overflow.
        if dtype == torch.int64:
            return "tl.int64"
        return super().dtype_to_str(dtype)

    def codegen_static_numels(self, code):
        # Oversized-block-count dispatch audit: upstream stomps static
        # numels with bare
        # literals ("r0_numel = 2200000000"). A literal in [2^31, 2^32) types
        # as triton uint32 and poisons every downstream scalar chain with
        # signedness errors (rsplit dispatch //, group-base %, found by the
        # expand->sum >2^31 probe), and block counts past 2^31 wrap int32.
        # Keep such numels on their runtime arg — typed i64 via
        # size_dtype=index_dtype in int64 mode — so the whole dispatch chain
        # promotes to int64 instead. Otherwise kept in sync with upstream
        # TritonKernel.codegen_static_numels; the persistent-reduction branch
        # raises because NPU disables persistent reductions.
        for tree in self.range_trees:
            if not tree.is_reduction or self.inside_reduction:
                simplified_tree_numel = V.graph.sizevars.simplify(tree.numel)
                if (
                    isinstance(simplified_tree_numel, (sympy.Integer, int))
                    and int(simplified_tree_numel) < 2**31
                ):
                    # Reuse npu_header's helper instead of inlining the
                    # config read again (review: duplicated logic). Lazy
                    # import: npu_header imports _FlatMapExpr from this module,
                    # so a top-level import would create a load cycle.
                    from .npu_header import _is_batch_invariant

                    if _is_batch_invariant() and tree.prefix == "x":
                        pass  # keep runtime xnumel arg; don't bake literal
                    else:
                        code.writeline(f"{tree.prefix}numel = {int(simplified_tree_numel)}")
            if tree.is_reduction and self.persistent_reduction:
                if self.cooperative_reduction:
                    numel = self.kexpr(self.rename_indexing(tree.numel))
                    val = (
                        f"triton_helpers.constexpr_next_power_of_2("
                        f"({numel} + RSPLIT - 1) // RSPLIT)"
                    )
                else:
                    val = self._get_persistent_RBLOCK(tree.numel)
                code.writeline(f"{tree.prefix.upper()}BLOCK: tl.constexpr = {val}")
            if tree.prefix == "x" and self.no_x_dim:
                code.writeline("XBLOCK: tl.constexpr = 1")

    _NPU_ARGREDUCE_TYPES = frozenset((
        "argmax", "argmin", "argmax_value", "argmin_value", "argmax_with_value", "argmin_with_value",
    ))
    # Verified A2 (Ascend910B4) qualification/coverage ceiling for single-axis
    # FP32 sums: widths 2..256 are covered by the A2 gate and device
    # validation, while width 257 stays on the original path. 256 FP32 elements
    # occupy only 1 KiB (vs. 192 KiB 910B4 UB and the separate 1024 A2
    # online-softmax ceiling), so this is strictly a validation coverage bound,
    # not a hardware capability or UB limit (the 910B4 UB budget is enforced
    # separately below).
    _A2_SINGLE_AXIS_SUM_MAX_RNUMEL = 256

    @staticmethod
    def _npu_collect_ir_buffer_dtypes(
        nodes, *, include_writes, allow_mutation_deps=False
    ):
        """Collect IR buffer dtypes from node ``read_writes`` facts.

        Returns ``(read_dtypes, write_dtypes)`` or ``None`` when any fact is
        missing/unreadable: a node without ``read_writes``, a non-MemoryDep
        dependency (opaque StarDep/WeakDep or indirect dependency), or a
        buffer name that ``V.graph.try_get_buffer`` cannot resolve. Callers
        must treat ``None`` as explicit fail-closed rather than relying on an
        outer ``except`` handler.

        Rejecting non-MemoryDep dependencies is intentionally stricter than
        ignoring them and relies on the verified IR fact that qualified A2
        online-softmax and single-axis sum paths contain only ``MemoryDep``
        entries in ``read_writes``.

        When ``allow_mutation_deps=True`` (used by multi-axis BatchNorm
        admission where ``running_mean`` / ``running_var`` in-place updates
        fuse into the reduction kernel), a read ``StarDep`` that names one of
        that same node's declared mutation targets (``out.get_mutations()``)
        is resolved via ``V.graph.try_get_buffer`` and checked for dtype just
        like a ``MemoryDep``; an ordering-only ``WeakDep`` bound to one of
        that node's own output buffers is skipped because it carries no data
        access of its own. All other non-MemoryDep reads and any non-MemoryDep
        writes still fail closed.
        """
        read_dtypes = set()
        write_dtypes = set()
        seen_nodes = set()
        for sn in nodes:
            if id(sn) in seen_nodes:
                continue
            seen_nodes.add(id(sn))
            rw = getattr(sn, "read_writes", None)
            if rw is None:
                return None
            node_mutations = set()
            node_outputs = set()
            if allow_mutation_deps:
                get_outputs = getattr(sn, "get_outputs", None)
                if callable(get_outputs):
                    for out_buf in get_outputs() or ():
                        out_name = (
                            out_buf.get_name()
                            if callable(getattr(out_buf, "get_name", None))
                            else None
                        )
                        if out_name:
                            node_outputs.add(out_name)
                        get_muts = getattr(out_buf, "get_mutations", None)
                        if callable(get_muts):
                            node_mutations.update(get_muts() or ())
            for dep in getattr(rw, "reads", ()) or ():
                if isinstance(dep, dependencies.MemoryDep):
                    buf = V.graph.try_get_buffer(dep.name)
                    if buf is None:
                        return None
                    read_dtypes.add(buf.get_dtype())
                elif (
                    allow_mutation_deps
                    and isinstance(dep, dependencies.StarDep)
                    and dep.name in node_mutations
                ):
                    buf = V.graph.try_get_buffer(dep.name)
                    if buf is None:
                        return None
                    read_dtypes.add(buf.get_dtype())
                elif (
                    allow_mutation_deps
                    and isinstance(dep, dependencies.WeakDep)
                    and getattr(dep, "mutating_buf", None) in node_outputs
                ):
                    continue
                else:
                    return None
            if include_writes:
                for dep in getattr(rw, "writes", ()) or ():
                    if not isinstance(dep, dependencies.MemoryDep):
                        return None
                    buf = V.graph.try_get_buffer(dep.name)
                    if buf is None:
                        return None
                    write_dtypes.add(buf.get_dtype())
        return read_dtypes, write_dtypes

    @staticmethod
    def _get_persistent_RBLOCK(rnumel):
        """Use exact 8-aligned static rnumel (>= 8) instead of next_power_of_2."""
        rnumel = V.graph.sizevars.simplify(rnumel)
        if isinstance(rnumel, (sympy.Integer, int)):
            return persistent_reduction_rblock(int(rnumel))
        return TritonKernel._get_persistent_RBLOCK(rnumel)

    @staticmethod
    def _npu_static_positive_int(expr):
        try:
            val = V.graph.sizevars.simplify(expr)
        except Exception:
            return None
        if isinstance(val, (sympy.Integer, int)) and not isinstance(val, bool):
            ival = int(val)
            return ival if ival > 0 else None
        return None

    @staticmethod
    def _npu_static_nonnegative_int(expr):
        try:
            val = V.graph.sizevars.simplify(expr)
        except Exception:
            return None
        if isinstance(val, (sympy.Integer, int)) and not isinstance(val, bool):
            ival = int(val)
            return ival if ival >= 0 else None
        return None

    @staticmethod
    def _npu_affine_strides(expr, vars_seq):
        """Static non-negative integer stride per var for an affine index.

        Returns None for symbolic/unknown terms, non-affine (FloorDiv/Mod/
        product) dependence on any var, or a negative stride. The affine
        reconstruction must exactly reproduce ``expr`` modulo a term that no
        longer depends on ``vars_seq``.
        """
        try:
            expr = sympy.sympify(expr)
            vars_set = set(vars_seq)
            strides = []
            for var in vars_seq:
                if var not in expr.free_symbols:
                    strides.append(0)
                    continue
                deriv = sympy.diff(expr, var)
                if deriv.has(*vars_seq):
                    return None
                deriv = V.graph.sizevars.simplify(sympy.expand(deriv))
                if not isinstance(deriv, (sympy.Integer, int)) or isinstance(deriv, bool):
                    return None
                value = int(deriv)
                if value < 0:
                    return None
                strides.append(value)
            rebuilt = sympy.Integer(0)
            for stride, var in zip(strides, vars_seq):
                if stride:
                    rebuilt += sympy.Integer(stride) * var
            remainder = sympy.expand(expr - rebuilt)
            if remainder.free_symbols & vars_set:
                return None
            return tuple(strides)
        except Exception:
            return None

    @staticmethod
    def _npu_reduction_axis_order_proven(expr, reduce_vars, r_sizes):
        strides = NPUTritonKernel._npu_affine_strides(expr, reduce_vars)
        if strides is None:
            return False
        for idx, stride in enumerate(strides):
            if stride <= 0:
                continue
            inner_span = sum(
                (size - 1) * inner_stride
                for size, inner_stride in zip(r_sizes[idx + 1:], strides[idx + 1:])
                if inner_stride > 0
            )
            if stride <= inner_span:
                return False
        return True

    @staticmethod
    def _npu_memory_dep_layout_proven(dep):
        dep_vars = list(getattr(dep, "var_names", ()) or ())
        dep_index = sympy.sympify(dep.index)
        if not dep_index.free_symbols.issubset(set(dep_vars)):
            return False
        if NPUTritonKernel._npu_affine_strides(dep_index, dep_vars) is None:
            return False
        try:
            layout = getattr(V.graph.get_buffer(dep.name), "layout", None)
            if layout is None:
                return False
            sizes = [NPUTritonKernel._npu_static_positive_int(s) for s in layout.size]
            strides = [NPUTritonKernel._npu_static_nonnegative_int(s) for s in layout.stride]
            if any(v is None for v in sizes + strides):
                return False
            return not hasattr(layout, "offset") or (
                NPUTritonKernel._npu_static_nonnegative_int(layout.offset) is not None
            )
        except Exception:
            return False

    @staticmethod
    def _npu_fused_pointwise_layout_proven(rnodes, features_numel, rnumel, features):
        """Check fused pointwise accesses in the same flat kernel domain.

        Row-level nodes execute outside the reduction loop, while a full-size
        pointwise node can consume the flattened reduction axis. Use the same
        upstream group-to-node mapping as split_and_set_ranges, with symbolic
        indices for the static groups, to avoid interpreting the pointwise
        node's empty reduction range as a missing reduction proof.
        """
        reduction_ids = {id(node) for node in rnodes}
        for node in features.scheduler_nodes():
            if id(node) in reduction_ids:
                continue
            body = getattr(node, "_body", None)
            if body is None:
                return False
            ranges = node.get_ranges()
            if not isinstance(ranges, (tuple, list)) or len(ranges) != 2 or ranges[1]:
                return False
            iter_sizes = [NPUTritonKernel._npu_static_positive_int(s) for s in ranges[0]]
            if any(size is None for size in iter_sizes):
                return False
            numel = math.prod(iter_sizes)
            if numel == 1:
                active_xnumel, active_rnumel = 1, 1
            elif numel == features_numel:
                active_xnumel, active_rnumel = features_numel, 1
            elif numel == features_numel * rnumel:
                active_xnumel, active_rnumel = features_numel, rnumel
            else:
                return False

            known_vars = set()
            reduce_vars = []
            reduce_sizes = []

            def set_ranges(*groups):
                result = []
                for group_idx, sizes in enumerate(groups):
                    group_vars = []
                    for idx, size in enumerate(sizes):
                        size = NPUTritonKernel._npu_static_positive_int(size)
                        if size is None:
                            raise ValueError("pointwise mapping requires static sizes")
                        if size == 1:
                            group_vars.append(sympy.S.Zero)
                            continue
                        var = sympy.Dummy(f"mk_{group_idx}_{idx}", integer=True, nonnegative=True)
                        known_vars.add(var)
                        group_vars.append(var)
                        if group_idx == 1:
                            reduce_vars.append(var)
                            reduce_sizes.append(size)
                    result.append(group_vars)
                return result

            groups = (sympy.Integer(active_xnumel), sympy.Integer(active_rnumel))
            indices = NPUTritonKernel.map_kernel_groups_to_node_sizes(groups, ranges, set_ranges)
            for expr in body.indexing_from_args(indices).values():
                expr = sympy.sympify(expr)
                if not expr.free_symbols.issubset(known_vars):
                    return False
                if not NPUTritonKernel._npu_reduction_axis_order_proven(
                    expr, reduce_vars, reduce_sizes
                ):
                    return False
            rw = getattr(node, "read_writes", None)
            if rw is None:
                return False
            for dep in (*rw.reads, *rw.writes):
                if isinstance(dep, dependencies.MemoryDep) and not (
                    NPUTritonKernel._npu_memory_dep_layout_proven(dep)
                ):
                    return False
        return True

    @staticmethod
    def _npu_flat_reduction_layout_proven(rnodes, rnumel, features):
        """Prove a physically flat reduction layout from structured facts.

        For each scheduler reduction node, inspect the actual loop body
        (post-scheduling index variables, sizes, indexing expressions) and the
        MemoryDep layouts of its read/write buffers:

        * scheduler iteration/reduction sizes and IR logical reduction sizes
          are static-positive integers partitioning the static ``rnumel``;
        * body reduce variables match the scheduler reduction sizes in loop
          order, and every fused reduction node shares the same physical
          decomposition chain (no conflicting axis order);
        * every body access index is affine in the reduction loop variables
          with static non-negative integer strides, and each buffer's own
          MemoryDep layout is static with non-negative strides and an affine
          index;
        * only ``MemoryDep`` entries of ``read_writes`` carry a layout fact, so
          the other dependency kinds are skipped rather than checked. That is
          sound here, not an omission: a ``WeakDep`` is an ordering-only fake
          dependency with no access at all, and the two ``StarDep`` injections
          that can reach a reduction node are covered elsewhere -- an unbacked
          symint origin is already rejected by the index check above (an
          unbacked symbol is never in the validated symbol set), and a mutation
          ``StarDep`` names storage whose layout is validated anyway, because
          the node's own write ``MemoryDep`` resolves to a buffer whose
          ``MutationLayoutSHOULDREMOVE`` takes size/stride from that same
          mutation target;
        * in every access, reduction variables are ordered as non-overlapping
          monotone physical blocks (outer stride exceeds the full inner span),
          so flattening the nested loops into one ``r0_index`` mixed-radix tile
          reproduces the same physical accesses in the same order; each access
          expression is already restricted to the validated reduce/iter symbol
          set, which the ``r0_index`` div/mod reconstruction replaces with
          ``r0_index`` terms only.

        Fused pointwise accesses are also checked in their actual mapped
        iteration domain, including row-level broadcasts and full-size nodes
        that consume the reduction axis.

        Returns a structured layout fact dict on success or None on any
        unknown/unsupported/ambiguous/symbolic fact (fail closed).
        """
        try:
            r_int = NPUTritonKernel._npu_static_positive_int(rnumel)
            if r_int is None or not rnodes:
                return None
            features_numel = NPUTritonKernel._npu_static_positive_int(
                getattr(features, "numel", None)
            )
            if features_numel is None:
                return None
            shared_x_sizes = None
            shared_r_sizes = None
            access_count = 0
            layout_count = 0
            for rn in rnodes:
                body = getattr(rn, "_body", None)
                if body is None:
                    return None
                ranges = rn.get_ranges() if callable(getattr(rn, "get_ranges", None)) else None
                if not isinstance(ranges, (tuple, list)) or len(ranges) < 2:
                    return None
                x_sizes = [
                    NPUTritonKernel._npu_static_positive_int(s) for s in ranges[0]
                ]
                r_sizes = [
                    NPUTritonKernel._npu_static_positive_int(s) for s in ranges[1]
                ]
                if not r_sizes or any(v is None for v in x_sizes + r_sizes):
                    return None
                x_prod = 1
                for v in x_sizes:
                    x_prod *= v
                if x_prod != features_numel:
                    return None
                r_prod = 1
                for v in r_sizes:
                    r_prod *= v
                if r_prod != r_int:
                    return None
                data = getattr(getattr(rn, "node", None), "data", None)
                rsizes = (
                    data.get_reduction_size()
                    if callable(getattr(data, "get_reduction_size", None))
                    else None
                )
                if not isinstance(rsizes, (tuple, list)) or not rsizes:
                    return None
                logical_sizes = [
                    NPUTritonKernel._npu_static_positive_int(s) for s in rsizes
                ]
                if any(v is None for v in logical_sizes):
                    return None
                logical_prod = 1
                for v in logical_sizes:
                    logical_prod *= v
                if logical_prod != r_int:
                    return None
                body_sizes = getattr(body, "sizes", None)
                if not isinstance(body_sizes, (tuple, list)) or len(body_sizes) != 2:
                    return None
                body_iter_sizes = [
                    NPUTritonKernel._npu_static_positive_int(s) for s in body_sizes[0]
                ]
                body_red_sizes = [
                    NPUTritonKernel._npu_static_positive_int(s) for s in body_sizes[1]
                ]
                if any(v is None for v in body_iter_sizes + body_red_sizes):
                    return None
                if tuple(body_red_sizes) != tuple(r_sizes):
                    return None
                iter_vars = list(getattr(body, "iter_vars", ()) or ())
                reduce_vars = list(getattr(body, "reduce_vars", ()) or ())
                if len(reduce_vars) != len(r_sizes) or len(iter_vars) != len(body_iter_sizes):
                    return None
                var_ranges = getattr(body, "var_ranges", {}) or {}
                for var, size in zip(reduce_vars, r_sizes):
                    if NPUTritonKernel._npu_static_positive_int(var_ranges.get(var)) != size:
                        return None
                for var, size in zip(iter_vars, body_iter_sizes):
                    if NPUTritonKernel._npu_static_positive_int(var_ranges.get(var)) != size:
                        return None
                if shared_x_sizes is None:
                    shared_x_sizes = tuple(x_sizes)
                    shared_r_sizes = tuple(r_sizes)
                elif (tuple(x_sizes), tuple(r_sizes)) != (shared_x_sizes, shared_r_sizes):
                    # Mixed public decompositions across fused reduction nodes
                    # have ambiguous physical tile order; fail closed.
                    return None
                known_vars = set(reduce_vars) | set(iter_vars)
                indexing_exprs = getattr(body, "indexing_exprs", {}) or {}
                if not indexing_exprs:
                    return None
                for expr in indexing_exprs.values():
                    expr = sympy.sympify(expr)
                    if not expr.free_symbols.issubset(known_vars):
                        return None
                    if not NPUTritonKernel._npu_reduction_axis_order_proven(
                        expr, reduce_vars, r_sizes
                    ):
                        return None
                    access_count += 1
                rw = getattr(rn, "read_writes", None)
                deps = []
                if rw is not None:
                    deps = [*getattr(rw, "reads", ()), *getattr(rw, "writes", ())]
                for dep in deps:
                    if not isinstance(dep, dependencies.MemoryDep):
                        # No layout fact to check: see the dependency-kind note
                        # in the docstring for why skipping the other kinds does
                        # not weaken the proof.
                        continue
                    if not NPUTritonKernel._npu_memory_dep_layout_proven(dep):
                        return None
                    layout_count += 1
            if not NPUTritonKernel._npu_fused_pointwise_layout_proven(
                rnodes, features_numel, r_int, features
            ):
                return None
            if access_count == 0 or layout_count == 0:
                return None
            return {
                "rnumel": r_int,
                "r_sizes": shared_r_sizes,
                "x_sizes": shared_x_sizes,
                "node_count": len(rnodes),
                "access_count": access_count,
                "layout_count": layout_count,
            }
        except Exception:
            return None

    @staticmethod
    def _npu_flat_persistent_layout(kernel):
        """Return the flat-reduction layout proof for a persistent kernel."""
        if not getattr(kernel, "persistent_reduction", False):
            return None
        fact = getattr(kernel, "_npu_flat_reduction_layout", None)
        return fact if isinstance(fact, dict) else None

    def should_use_persistent_reduction(self) -> bool:
        """Enable UB-safe persistent reduction on >= Ascend950 for multi-pass /
        Welford / fused INNER reductions and pure-vector arg-reductions.

        Under explicit ``config.triton.multi_kernel`` the persistent form is
        additionally admitted only when the structured scheduler/IR indexing,
        buffer-layout and range-tree proof in
        ``_npu_flat_reduction_layout_proven`` establishes a single flat
        physical reduction tile with no conflicting axis order (for example
        online softmax, single-axis sums, and the flattened BatchNorm
        forward/backward reductions). True ambiguous/mixed/transposed
        multi-axis layouts, non-affine mappings and symbolic/unknown facts
        fail closed; the non-persistent sibling is generated by
        ``add_multi_kernel_choices``. The proven layout fact is stored on the
        candidate and consumed later by ``_npu_flat_persistent_layout`` for
        r-tree promotion suppression.

        On A2 this explicit-MultiKernel admission is narrowed to the verified
        Ascend910B4 SoC capability from
        ``device_props.get_known_persistent_reduction_capability()``: present
        static non-singleton x, present static bounded r, multi-axis FP32
        sum/Welford reductions with the qualified baseline gate and the same
        flat-layout proof, plus single-axis FP32 sums with bounded reduction
        width (IR read/write-buffer dtypes proven FP32) and a separate
        online-softmax predicate for qualified FP32/FP16/BF16 inputs
        (read-buffer dtype proven), using the capability's explicit UB budget.
        Absent or malformed x/r facts and missing dtype evidence fail closed on
        A2.
        Default MK0 behavior and the A5 path (including its legacy absent-numel
        fallback) remain unchanged.
        """
        self._npu_flat_reduction_layout = None
        multi_kernel = bool(config.triton.multi_kernel)
        # Keep the original short-circuit order: inside_reduction first, then
        # is_a5(), then enable_persistent_reduction.
        is_a5 = self.inside_reduction and device_props.is_a5()
        a2_capability = None
        if not (
            self.inside_reduction
            and ncfg.enable_persistent_reduction
            and (is_a5 or multi_kernel)
        ):
            return False
        if not is_a5:
            if not multi_kernel:
                return False
            a2_capability = device_props.get_known_persistent_reduction_capability()
            if (
                not a2_capability.supported
                or a2_capability.ub_bytes is None
                or a2_capability.ub_bytes <= 0
            ):
                return False
        from .npu_header import _is_batch_invariant

        features = getattr(self, "features", None)
        if (
            features is None
            or self.cooperative_reduction
            or getattr(self, "mix_order_reduction", False)
            or _is_batch_invariant()
        ):
            return False
        r_numels = getattr(features, "reduction_nodes_numels", None)
        if r_numels is not None and len(r_numels) > 1:
            return False
        try:
            hint = features.get_reduction_hint()
            if multi_kernel:
                if hint not in (ReductionHint.INNER, ReductionHint.DEFAULT):
                    return False
            elif hint != ReductionHint.INNER:
                return False
            has_numel = hasattr(features, "numel")
            xnumel = V.graph.sizevars.simplify(getattr(features, "numel", sympy.Integer(2)))
            if isinstance(xnumel, (sympy.Integer, int)) and int(xnumel) <= 1:
                return False
            if not is_a5 and not (
                has_numel
                and isinstance(xnumel, (sympy.Integer, int))
                and not isinstance(xnumel, bool)
                and int(xnumel) > 1
            ):
                # A2 must not inherit the legacy absent-numel default and
                # must explicitly reject absent/malformed/non-static x facts;
                # the flat-layout proof independently requires a static
                # positive features.numel as well.
                return False
            rnumel = V.graph.sizevars.simplify(features.reduction_numel)
            if not isinstance(rnumel, (sympy.Integer, int)):
                return False
            if not is_a5 and isinstance(rnumel, bool):
                # Explicitly refuse malformed bool r; the flat-layout proof
                # also rejects non-positive/non-static r facts.
                return False
            r_int, max_r = int(rnumel), int(ncfg.persistent_reduction_max_rnumel)
            r_block = self._get_persistent_RBLOCK(r_int) if 0 < r_int <= max_r else max_r + 1
            if r_block > max_r:
                return False
            rnodes = list(features.reduction_nodes())
            sched_nodes = list(features.scheduler_nodes())
            if multi_kernel and not rnodes:
                return False
            has_welford = has_argreduce = False
            is_multi_axis = False
            all_a2_fp32_sum_or_welford = bool(rnodes)
            all_a2_online_softmax = bool(rnodes)
            all_supported_single_axis_types = True
            all_sum_types = True
            for rn in rnodes:
                data = getattr(getattr(rn, "node", None), "data", None)
                rsizes = data.get_reduction_size() if callable(getattr(data, "get_reduction_size", None)) else None
                ranges = rn.get_ranges() if callable(getattr(rn, "get_ranges", None)) else None
                rtype = getattr(data, "reduction_type", None)
                if (rsizes is not None and len(rsizes) > 1) or (
                    isinstance(ranges, (tuple, list)) and len(ranges) >= 2 and len(ranges[1]) > 1
                ):
                    is_multi_axis = True
                if not multi_kernel:
                    # Master default path: preserve its exact eligibility.
                    if (rsizes is not None and len(rsizes) > 1) or (
                        isinstance(ranges, (tuple, list)) and len(ranges) >= 2 and len(ranges[1]) > 1
                    ):
                        return False
                    if rtype == "online_softmax_reduce":
                        return False
                else:
                    if rtype not in ("sum", "online_softmax_reduce"):
                        all_supported_single_axis_types = False
                    if rtype != "sum":
                        all_sum_types = False
                is_welford = is_welford_reduction(rtype)
                has_argreduce |= rtype in self._NPU_ARGREDUCE_TYPES
                has_welford |= is_welford
                if not is_a5:
                    dtype = getattr(data, "dtype", None)
                    src_dtype = getattr(data, "src_dtype", None)
                    if not (
                        (rtype == "sum" or is_welford)
                        and dtype == torch.float32
                        and src_dtype == torch.float32
                    ):
                        all_a2_fp32_sum_or_welford = False
                    if not (
                        rtype == "online_softmax_reduce"
                        and dtype == torch.float32
                        and src_dtype == torch.float32
                    ):
                        all_a2_online_softmax = False

            if not is_a5 and all_a2_online_softmax:
                # Qualify all buffers in the finalized fused kernel, including
                # the pointwise exp/div and epilogue nodes that are outside
                # reduction_nodes(). Missing or opaque dependencies fail closed.
                collected = NPUTritonKernel._npu_collect_ir_buffer_dtypes(
                    (*rnodes, *sched_nodes), include_writes=True
                )
                qualified_dtypes = {torch.float32, torch.float16, torch.bfloat16}
                if (
                    collected is None
                    or not collected[0]
                    or not collected[1]
                    or not (collected[0] | collected[1]).issubset(qualified_dtypes)
                ):
                    all_a2_online_softmax = False

            a2_single_axis_sum_reads_fp32 = False
            if (
                not is_a5
                and not is_multi_axis
                and all_a2_fp32_sum_or_welford
                and all_sum_types
            ):
                # A2 single-axis sum admission requires explicit IR read/write
                # buffer dtype evidence across the finalized fused node set
                # (should_use_persistent_reduction runs during codegen_node
                # after Scheduler fusion completes, so features.scheduler_nodes()
                # already includes any fused prologue/epilogue nodes such as
                # fp16 -> fp32 -> sum or sum -> fp16). Missing, unreadable or
                # non-MemoryDep buffer facts fail closed, including an absent
                # write-buffer proof.
                collected = NPUTritonKernel._npu_collect_ir_buffer_dtypes(
                    (*rnodes, *sched_nodes), include_writes=True
                )
                if collected is not None:
                    a2_sum_read_dtypes, a2_sum_write_dtypes = collected
                    a2_single_axis_sum_reads_fp32 = (
                        a2_sum_read_dtypes == {torch.float32}
                        and a2_sum_write_dtypes == {torch.float32}
                    )

            a2_bn_buffers_fp32 = False
            if (
                not is_a5
                and is_multi_axis
                and all_a2_fp32_sum_or_welford
                and not has_argreduce
            ):
                # Multi-axis FP32 sum/Welford admission must also verify all
                # fused prologue/epilogue read/write buffers (rejecting bool
                # epilogues or non-FP32 prologues). BatchNorm training forward
                # fuses running_mean/running_var in-place mutations whose
                # scheduler nodes carry a mutation StarDep (and optional
                # ordering WeakDep) for their own mutated targets, so allow
                # only those declared mutation deps while still validating the
                # mutated target buffer dtype.
                collected = NPUTritonKernel._npu_collect_ir_buffer_dtypes(
                    (*rnodes, *sched_nodes),
                    include_writes=True,
                    allow_mutation_deps=True,
                )
                if collected is not None:
                    a2_bn_read_dtypes, a2_bn_write_dtypes = collected
                    a2_bn_buffers_fp32 = (
                        a2_bn_read_dtypes == {torch.float32}
                        and a2_bn_write_dtypes == {torch.float32}
                    )

            layout_fact = None
            if multi_kernel:
                layout_fact = self._npu_flat_reduction_layout_proven(
                    rnodes, r_int, features
                )
                if layout_fact is None:
                    return False
                if is_a5 and hint == ReductionHint.DEFAULT:
                    # Explicit MK keeps master's DEFAULT rejection unless this
                    # is the flattened multi-output reduction form; the layout
                    # proof above, not node count/shape strings, qualifies it.
                    if len(rnodes) <= 1 or not all_sum_types:
                        return False
            baseline_gate = (
                has_welford
                or has_argreduce
                or len(rnodes) > 1
                or len(sched_nodes) > 1
            )
            if not is_a5:
                # Narrow A2 explicit-MK predicate: verified 910B4 only,
                # generic multi-axis FP32 sum/Welford with the qualified
                # baseline gate and the same flat-layout proof. A separate
                # narrow single-axis online-softmax predicate admits only
                # qualified FP32/FP16/BF16 inputs with read-buffer dtype
                # proof, INNER hint and the same proven flat layout.
                # Ordinary FP32 single-axis sums use the qualified small
                # reduction range with proven FP32 IR buffer dtypes. Other
                # single-axis paths and DEFAULT single ordinary reductions stay
                # closed.
                a2_bn_admitted = (
                    is_multi_axis
                    and all_a2_fp32_sum_or_welford
                    and a2_bn_buffers_fp32
                    and not has_argreduce
                    and baseline_gate
                )
                a2_online_softmax_admitted = (
                    not is_multi_axis
                    and 0 < r_int <= MAX_SOFTMAX_MULTI_KERNEL_WIDTH
                    and all_a2_online_softmax
                    and not has_argreduce
                    and not has_welford
                    and hint == ReductionHint.INNER
                    and baseline_gate
                )
                a2_single_axis_sum_admitted = (
                    not is_multi_axis
                    and 1 < r_int <= NPUTritonKernel._A2_SINGLE_AXIS_SUM_MAX_RNUMEL
                    and all_a2_fp32_sum_or_welford
                    and all_sum_types
                    and not has_argreduce
                    and a2_single_axis_sum_reads_fp32
                    and hint == ReductionHint.INNER
                )
                if not (
                    a2_bn_admitted
                    or a2_online_softmax_admitted
                    or a2_single_axis_sum_admitted
                ):
                    return False
            if not baseline_gate:
                if not multi_kernel:
                    return False
                # New explicit-MK single-node admissions are limited to proven
                # single-axis sum / online-softmax paths with a static x extent.
                if is_multi_axis:
                    return False
                if not isinstance(xnumel, (sympy.Integer, int)):
                    return False
                if not all_supported_single_axis_types or not rnodes:
                    return False
                if hint == ReductionHint.DEFAULT:
                    return False
            est_buffers = (
                PERSISTENT_REDUCTION_MAX_BUFFERS
                if (has_welford or has_argreduce or len(rnodes) > 1)
                else PERSISTENT_REDUCTION_MIN_BUFFERS
            )
            if a2_capability is not None:
                ub_bytes = a2_capability.ub_bytes
            else:
                ub_bytes = device_props.get_npu_ub_size_bytes()
            if persistent_reduction_ub_bytes(r_block, est_buffers) > ub_bytes:
                return False
            if multi_kernel:
                self._npu_flat_reduction_layout = layout_fact
            return True
        except Exception:
            return False

    def create_cse_var(self, *args, **kwargs):
        # Use the NPU CSE variable so every value carries its reduction
        # pad-lane fact (see _pad_transform / NPUTritonCSEVariable), the
        # foundation of the reduction-guard elision in reduction().
        var = NPUTritonCSEVariable(*args, **kwargs)
        armed = getattr(self, "_npu_acc_emission", None)
        if armed is not None:
            var._npu_layout_state = armed.state
            name = var.name
            if name.startswith("_"):
                # namedvar birth = the accumulator of the armed reduction
                # (upstream names it f"_{result_prefix}"): its value init
                # rides this name, and the arg-reduce index init derives
                # from it (f"_{result_prefix}_index").
                if armed.acc_init is not None:
                    armed.pending[name] = armed.acc_init
                if armed.index_init is not None:
                    armed.pending[f"{name}_index"] = armed.index_init
            elif armed.max_init is not None:
                # Online-softmax scalar path: no accumulator CSE birth; the
                # max/sum init names derive from the result variable's CSE
                # name (upstream f"_{result_var}_max/_sum").
                armed.pending[f"_{name}_max"] = armed.max_init
                armed.pending[f"_{name}_sum"] = armed.sum_init
        return var

    def _npu_arm_row_state_emission(self, src_dtype, reduction_type, value):
        """Arm the structured accumulator-init emission for one reduction()
        call, or return None when this reduction writes no registered init.

        Mirrors the giant upstream method's own per-branch selection (the
        same use_scalar_accumulators property, arg-reduce membership and
        scalar-online-softmax tuple check), so the registry covers exactly
        the init lines upstream writes with the pre-linearize row-state
        shape.  Plain scalar-loop inits carry a [row, "1"] shape that never
        matched the row state (the generic dense-size fixup owns those), so
        they are not registered -- same as before."""
        if not self.use_scalar_accumulators or src_dtype is None:
            return None
        armed = _NPURowStateEmission(self._npu_online_softmax_layout_state(None))
        acc_type = triton_acc_type(src_dtype)
        if reduction_type in ARG_REDUCTION_TYPES:
            armed.acc_init = (
                constant_repr(
                    ir.Reduction.default_accumulator(reduction_type, src_dtype)
                ),
                acc_type,
            )
            index_dtype = self.features.select_index_dtype()
            index_max = torch.iinfo(index_dtype).max
            index_type = self.dtype_to_str(index_dtype)
            if index_type == "tl.int32" and not (
                _INT32_MIN <= index_max <= _INT32_MAX
            ):
                # Keep the wide index identity native tl.int64: the index
                # accumulator is widened at birth here instead of being
                # re-typed from parsed text.
                index_type = "tl.int64"
            armed.index_init = (str(index_max), index_type)
        elif reduction_type == "online_softmax_reduce" and not isinstance(
            value, tuple
        ):
            armed.max_init = ("float('-inf')", acc_type)
            armed.sum_init = ("0.0", acc_type)
        return armed

    @staticmethod
    def _reduction_identity_pad(reduction_type, src_dtype):
        """Pad-lane fact that the reduced value must match for the guard to be
        dead: the reduction's identity element as a float constant, or None if
        this reduction type is not elidable this way.

        sum/xor_sum/any → 0, prod → 1, max → -inf, min → +inf.  Only
        floating-point reductions are handled (integer identities like
        iinfo.min are representable but the value chain is modelled over floats;
        keeping them out is conservative, never wrong).
        """
        if not (src_dtype is not None and src_dtype.is_floating_point):
            return None
        if reduction_type in ("sum", "xor_sum", "any"):
            return ("c", 0.0)
        if reduction_type == "prod":
            return ("c", 1.0)
        if reduction_type == "max":
            return ("c", float("-inf"))
        if reduction_type == "min":
            return ("c", float("inf"))
        return None

    def _npu_persistent_vec_argreduce(self, dtype, src_dtype, reduction_type, value):
        """Pure-vector two-step ``max2/min2 + fp32 tl.min(where)`` for persistent
        arg-reductions on >= Ascend950 (avoids 2D reduce_with_index scalar cliff
        and int32 tl.min mod-64 bug; preserves first-tie and first-NaN semantics)."""
        cache_key = (src_dtype, reduction_type, value)
        if cache_key in self.cse.reduction_cache:
            return self.cse.reduction_cache[cache_key]
        r_trees = [t for t in self.range_trees if t.is_reduction]
        dim = self.triton_tensor_ndim() - self.num_reduction_dims
        if len(r_trees) != 1 or r_trees[0].is_loop or dim < 0:
            return None
        r_tree = r_trees[0]
        self.num_reduction += 1
        self._npu_vec_argreduce_used = True
        do_upcast = ncfg.npu_triton.codegen_upcast_to_fp32 and src_dtype in (torch.float16, torch.bfloat16)
        val_var = value
        if do_upcast and val_var.dtype != torch.float32:
            val_var = self.cse.generate(self.compute, f"{val_var}.to(tl.float32)", dtype=torch.float32, shape=val_var.shape)
        dense_shape = tuple(self.dense_size_list())
        val_var = self.cse.generate(
            self.compute, f"tl.broadcast_to({val_var}, [{', '.join(dense_shape)}])",
            dtype=val_var.dtype, shape=dense_shape,
        )
        val_var.mask_vars = getattr(value, "mask_vars", OrderedSet())

        masks = OrderedSet(val_var.mask_vars)
        if self._load_mask:
            masks.add(self._load_mask)
        self.filter_masks(masks)
        r_masks = OrderedSet(m for m in masks if prefix_is_reduction(m[0]))
        result_mask_vars = OrderedSet(m for m in masks if not prefix_is_reduction(m[0]))

        if r_masks:
            from torch._inductor import ir
            from torch._inductor.codegen.simd import constant_repr

            default = ir.Reduction.default_value(reduction_type, src_dtype)
            if not (src_dtype.is_floating_point or src_dtype == torch.bool) and src_dtype != val_var.dtype and default != 0:
                if default == torch.iinfo(src_dtype).max:
                    default = torch.iinfo(val_var.dtype).max
                elif default == torch.iinfo(src_dtype).min:
                    default = torch.iinfo(val_var.dtype).min
            masked_val = self.cse.generate(
                self.compute, TritonKernelOverrides.where(" & ".join(r_masks), val_var, constant_repr(default)),
                dtype=val_var.dtype, shape=val_var.shape,
            )
        else:
            masked_val = val_var

        val_col = self.reduction_collapse_dims(self.compute, masked_val, masked_val.dtype)
        reduced_shape = tuple(val_col.shape[:dim] + val_col.shape[dim + 1:])
        res_shape = tuple("1" if dim <= i < dim + self.num_reduction_dims else s for i, s in enumerate(dense_shape))
        is_max = reduction_type.startswith("argmax")
        if val_col.dtype.is_floating_point:
            val_fn = "triton_helpers.max2" if is_max else "triton_helpers.min2"
        else:
            val_fn = "tl.max" if is_max else "tl.min"
        val_1d = self.cse.generate(self.compute, f"{val_fn}({val_col}, {dim})", dtype=val_col.dtype, shape=reduced_shape)
        val_res = self.cse.generate(self.compute, self.reduction_resize(str(val_1d)), dtype=val_1d.dtype, shape=res_shape)
        val_res.mask_vars = result_mask_vars

        def _maybe_downcast(v):
            if do_upcast and v.dtype != src_dtype:
                v = self.cse.generate(
                    self.compute,
                    f"{v}.to({npu_triton_compute_type(src_dtype)})",
                    dtype=src_dtype,
                    shape=res_shape,
                )
                v.mask_vars = result_mask_vars
            return v

        if reduction_type in ("argmax_value", "argmin_value"):
            res = _maybe_downcast(val_res)
            self.cse.reduction_cache[cache_key] = res
            return res

        if val_col.dtype.is_floating_point:
            hit = f"(({val_col} == {val_res}) | ({val_col} != {val_col}))"
        else:
            hit = f"({val_col} == {val_res})"
        if r_masks:
            hit = f"({hit} & {' & '.join(r_masks)})"
        r_simp = V.graph.sizevars.simplify(r_tree.numel)
        if isinstance(r_simp, (sympy.Integer, int)):
            sentinel = f"{float(int(r_simp))!r}"
        else:
            sentinel = f"tl.full([1], {r_tree.prefix}numel, tl.int32).to(tl.float32)"
        cand = self.cse.generate(
            self.compute,
            f"tl.where({hit}, {r_tree.prefix}index.to(tl.float32), {sentinel})",
            dtype=torch.float32,
            shape=val_col.shape,
        )
        idx_1d = self.cse.generate(self.compute, f"tl.min({cand}, {dim})", dtype=torch.float32, shape=reduced_shape)
        idx_dtype = self.features.select_index_dtype()
        idx_res = self.cse.generate(
            self.compute,
            f"{self.reduction_resize(str(idx_1d))}.to({self.dtype_to_str(idx_dtype)})",
            dtype=idx_dtype,
            shape=res_shape,
        )
        idx_res.mask_vars = result_mask_vars
        res = (_maybe_downcast(val_res), idx_res) if reduction_type in ("argmax_with_value", "argmin_with_value") else idx_res
        self.cse.reduction_cache[cache_key] = res
        return res

    def _npu_dense_int_sum_reduction(self, dtype, src_dtype, reduction_type, value):
        """Route narrow-int sums to the dense vector form beside an online
        softmax combine: the vendor compiler miscompiles the scalar-carry
        narrow-int sum in such kernels (sum rows corrupted, stable at
        n=8200, flaky at n=4104), while the dense guard-accumulate form is
        verified green (dense u8 sum alone, and dense i32 sum beside the
        combine). The flip is per-call: the property is cached on the
        instance, so it is saved and restored around this one reduction.
        """
        if (
            reduction_type in ("sum", "xor_sum")
            and src_dtype is not None
            and not src_dtype.is_floating_point
            and src_dtype.itemsize < 4
            # The config attr, the property body and the ARG/PLAIN constants
            # all landed upstream in one commit; on torch without it this
            # getattr falls back to False and the property is never entered.
            and getattr(config.triton, "scalar_accumulators", False)
            and self.use_scalar_accumulators
        ):
            saved = self.__dict__.get("use_scalar_accumulators")
            self.__dict__["use_scalar_accumulators"] = False
            try:
                return super().reduction(dtype, src_dtype, reduction_type, value)
            finally:
                if saved is None:
                    self.__dict__.pop("use_scalar_accumulators", None)
                else:
                    self.__dict__["use_scalar_accumulators"] = saved
        return super().reduction(dtype, src_dtype, reduction_type, value)

    def reduction(self, dtype, src_dtype, reduction_type, value):
        """Elide the dead accumulator ``tl.where`` guard, structurally.

        Upstream emits ``_acc = tl.where(<r&x masks>, combine(_acc, value),
        _acc)`` per accumulation step.  That select only exists to pin the
        reduction PAD lanes at the identity; it is dead exactly when ``value``
        already equals the reduction identity on those lanes.  We know
        ``value``'s pad-lane fact structurally (``NPUTritonCSEVariable._npu_pad``,
        propagated from loads through every op with no text parsing), so when it
        matches the identity we drop the reduction masks for this one reduction
        — upstream's own ``where_cond`` then sees an empty condition and emits
        the plain ``_acc = combine(_acc, value)``.  No text is rewritten and the
        result is byte-identical on valid lanes.

        Safety: we only ever *drop* masks on a proven identity match; any
        unknown fact (``top``) keeps the guard.  A single-value reduction only
        (tuple/welford reductions keep their guards).
        """
        if (
            self.persistent_reduction and device_props.is_a5()
            and not self.cooperative_reduction and not isinstance(value, tuple)
            and reduction_type in self._NPU_ARGREDUCE_TYPES
        ):
            vec_res = self._npu_persistent_vec_argreduce(dtype, src_dtype, reduction_type, value)
            if vec_res is not None:
                return vec_res
        shape_vars = set(self.cse.varname_map) if config.test_configs.runtime_triton_shape_assert else None
        elide = False
        if (
            ncfg.elide_reduction_where
            and self.inside_reduction
            and not getattr(self, "persistent_reduction", False)
            and not getattr(self, "npu_rsplit_partial", False)
            and isinstance(value, NPUTritonCSEVariable)
        ):
            ident = self._reduction_identity_pad(reduction_type, src_dtype)
            if ident is not None and value._npu_pad == ident:
                elide = True

        # Arm the structured accumulator-init emission: while armed, the CSE
        # births inside the giant upstream reduction method register the
        # init-line names and the writeline proxy born-defers the matching
        # lines from the registry (see _NPURowStateEmission).  The registry
        # is armed-call scoped and always disarmed in finally.  Fail-open:
        # the former text parses never raised, so an arm failure must fall
        # back to the plain emission, not break compilation.
        try:
            armed = self._npu_arm_row_state_emission(src_dtype, reduction_type, value)
        except Exception:
            log.warning(
                "row-state emission arm failed; emitting plain init lines",
                exc_info=True,
            )
            armed = None
        if armed is not None:
            self._npu_acc_emission = armed
        if elide:
            # Drop reduction masks only while emitting this reduction.
            self._npu_elide_reduction_masks = True
        try:
            result = self._npu_dense_int_sum_reduction(dtype, src_dtype, reduction_type, value)
        finally:
            self._npu_acc_emission = None
            if elide:
                self._npu_elide_reduction_masks = False
        if shape_vars is not None:
            for name in self.cse.varname_map.keys() - shape_vars:
                var = self.cse.varname_map[name]
                if isinstance(var, NPUTritonCSEVariable) and var._npu_shape_op is None and var._npu_load_index is None:
                    var._npu_reduction_shape = var.shape
            if self._npu_linearize and getattr(self, "_npu_tile_permuted", False):
                result_shape = list(self.dense_size_list())
                for tree in self.range_trees:
                    if tree.is_reduction and tree.tensor_dim is not None:
                        result_shape[tree.tensor_dim] = 1
                results = result if isinstance(result, tuple) else (result,)
                for var in results:
                    if isinstance(var, NPUTritonCSEVariable) and var._npu_shape_op is None and var._npu_load_index is None:
                        var._npu_reduction_shape = tuple(result_shape)
        self._seed_reduction_result_pad(result, reduction_type, src_dtype)
        return result

    @staticmethod
    def _seed_reduction_result_pad(result, reduction_type, src_dtype):
        """Seed a reduction RESULT var's pad-lane fact.

        A float reduction (sum/prod/max/min/...) over real tensor data yields a
        FINITE scalar, and in a multi-pass reduction (e.g. softmax's max feeding
        the sum-exp pass) that result is broadcast and consumed on the next
        pass's pad lanes.  Without seeding it the framework leaves it TOP, which
        needlessly blocks elision of the downstream guard (``exp(load - max)``:
        with ``load`` = -inf and ``max`` = FIN the term is provably 0).  FIN is
        the sound fact — we never claim a specific constant, only finiteness.
        """
        if src_dtype is None or not src_dtype.is_floating_point:
            return
        if reduction_type not in ("sum", "xor_sum", "prod", "max", "min"):
            return
        if isinstance(result, NPUTritonCSEVariable):
            result._npu_pad = _PAD_FIN

    def _has_constant_mask(self, tree: IterationRangesRoot) -> bool:
        if getattr(self, "npu_rsplit_partial", False) and tree.is_reduction:
            return False
        return super()._has_constant_mask(tree)

    def filter_masks(self, mask_vars):
        super().filter_masks(mask_vars)
        # When reduction() proved the accumulator guard dead, discard range-tree masks so
        # the guard empties and upstream emits no tl.where. Both reduction and x/y/z masks
        # go: reduction because value is the identity on pad lanes, x/y/z because the acc on
        # invalid output rows is never stored (row independence). A semantic _load_mask is
        # appended AFTER filter_masks, so masked-region reductions keep their guard.
        # Mutually exclusive with the rsplit split by construction: reduction()
        # below only sets _npu_elide_reduction_masks when npu_rsplit_partial is
        # False, so a split reduction never reaches this discard. Keep the two
        # apart -- dropping the r mask on a split kernel would let the trailing
        # partial tile accumulate the next core's lanes.
        if getattr(self, "_npu_elide_reduction_masks", False):
            for tree in self.range_trees:
                mask_vars.discard(f"{tree.prefix}mask")

    def _can_hoist_pre_group_load(self, name: str, index: sympy.Expr) -> bool:
        """True when a read-only 1D load in a persistent reduction depends only
        on the single reduction axis (e.g. LayerNorm weight/bias)."""
        if not (
            self.persistent_reduction and self._npu_linearize
            and not getattr(self, "npu_rsplit_partial", False)
            and not getattr(self, "is_combo_kernel", False)
            and self._load_mask is None
        ):
            return False
        if (
            name in self.args.output_buffers or name in self.args.inplace_buffers
            or name in getattr(self, "store_buffer_names", ()) or name in getattr(self, "mutations", ())
        ):
            return False
        r_trees = [t for t in self.range_trees if t.is_reduction]
        non_r_trees = [t for t in self.range_trees if not t.is_reduction]
        if (
            len(r_trees) != 1 or r_trees[0].is_loop or len(r_trees[0].nodes) != 1
            or not non_r_trees
            or all(isinstance(t.numel, (int, sympy.Integer)) and int(t.numel) <= 1 for t in non_r_trees)
        ):
            return False
        r_syms = {n.symbol() for n in r_trees[0].nodes.values()}
        non_r_syms = {n.symbol() for t in non_r_trees for n in t.nodes.values()}
        free = index.free_symbols
        return bool(free & r_syms) and not (free & non_r_syms) and not any(
            str(s).startswith(("tmp", "indirect")) for s in free
        )

    @property
    def _npu_emitting_load(self):
        """True while ``load`` is emitting a load for this kernel.

        ``_npu_capture_prepared_load_index`` is bookkeeping: it opens a window
        in which ``indexing`` stashes the prepared ``IndexingOptions`` for the
        caller to read back. That window is opened and closed exactly around a
        load emission, which makes it the authoritative marker for "we are
        inside a load" as well. Read it through this name wherever the
        question being asked is about the load emission rather than about the
        capture, so that narrowing the capture window cannot silently change
        emitted code.
        """
        return getattr(self, "_npu_capture_prepared_load_index", False)

    def indirect_load(self, name: str, index: sympy.Expr):
        """Count indirect loads for UB/tile heuristics.

        Upstream ``CSEProxy.load`` returns ``kernel.indirect_load(...)`` before
        its ``num_load`` increment, so loads whose index carries a TMP symbol
        (e.g. the scale-aware nearest2d-backward gather windows under
        ``ops.indirect_indexing`` + ``ops.masked``) leave ``num_load`` at 0.
        Pointwise heuristics then under-estimate live buffers and pick
        oversized tiles on large 4D maps. Count each unique emitted indirect
        load here, mirroring upstream's ``use_count == 1`` check for direct
        loads.
        """
        result = super().indirect_load(name, index)
        if result.use_count == 1:
            self.num_load += 1
            # Separate tally for the fulltile-x0 marker: the probed compiler
            # abort needs the gather addressing itself, so the marker must
            # distinguish "schedule carries the op" from "kernel emits
            # indirect loads" (the exact-ratio avg_pool2d fast path keeps the
            # FX origin while emitting none).
            self._npu_num_indirect_loads = (
                getattr(self, "_npu_num_indirect_loads", 0) + 1
            )
        return result

    def _npu_load_degenerate_masked_constant(
        self, name: str, index: sympy.Expr
    ):
        """Emit a masked constant-index ``tl.load`` directly in degenerate kernels.

        Upstream ``TritonKernel.load`` emits an unmasked ``tl.load(ptr + (c))``
        for constant indices and only masks via ``tl.where`` inside
        ``if append_broadcast:``.  When a degenerate kernel clears
        ``expand_str``, emitting the unmasked load before ``tl.where`` still
        reads out-of-bounds constant offsets (e.g. ``-1`` / ``1`` from unrolled
        ``F.pad``).

        Emit a masked ``tl.load`` at the source instead:
        - Scalar mask (shape ``()``): ``tl.load(ptr + (c), mask, other=...)``
          with CSE shape ``()``.
        - Vector mask (non-empty or unknown shape): broadcast the constant
          offset to the mask's shape via ``tl.full(mask.shape, c, idx_dtype)``
          so Triton pointer and mask shapes match, preserving the broadcast
          CSE shape and ``_npu_masked_scalar_load`` marker for shape asserts.
        """
        if (
            not self._npu_linearize
            or not _npu_kernel_is_degenerate(self)
            or should_unwrap_unspec_arg(name)
            or self._load_mask is None
        ):
            return None

        simplified_index = index
        if (
            _simplify_index_with_mask_axioms is not None
            and getattr(config.triton, "mask_aware_index_simplification", False)
            and isinstance(self._load_mask, TritonCSEVariable)
            and self._load_mask.mask_axioms
        ):
            simplified_index = _simplify_index_with_mask_axioms(
                simplified_index, self.var_ranges(), self._load_mask.mask_axioms
            )
        if hasattr(self, "_reuse_load_index_basis"):
            simplified_index = self._reuse_load_index_basis(name, simplified_index)
        if not is_sympy_integer_like(simplified_index):
            return None

        indexing_kwargs: Dict[str, Any] = {"block_ptr": True}
        if _SUPPORTS_REDUCTION_INVARIANT_INDEXING:
            indexing_kwargs["allow_reduction_invariant_indexing"] = True
        indexing = self.indexing(simplified_index, **indexing_kwargs)
        if (
            not isinstance(indexing, IndexingOptions)
            or indexing.expand_str
            or not indexing.mask_vars
        ):
            return None

        var = self.args.input(name)
        load_counts = self._load_counts
        load_counts[name] += 1
        if hasattr(self, "_record_negative_offset"):
            self._record_negative_offset(name, indexing.index)
        for method_name in (
            "_reject_if_template_host_tma",
            "_discard_host_tma_descriptor",
        ):
            fn = getattr(self, method_name, None)
            if fn is not None:
                fn(var)
        if hasattr(self, "_host_tma_non_materializable"):
            self._host_tma_non_materializable.add(var)

        dtype = V.graph.get_dtype(name)
        other_val = _npu_format_masked_load_other(self._load_other, dtype)
        mask_str = indexing.mask_str
        mask_shape = self._broadcast_shape_with_masks((), indexing.mask_vars)

        if mask_shape == ():
            ptr_expr = f"{var} + ({simplified_index})"
            result_shape = ()
            is_vector_mask = False
        else:
            idx_int = int(simplified_index)
            idx_dtype = (
                "tl.int32" if -(2**31) <= idx_int <= 2**31 - 1 else "tl.int64"
            )
            shape_base = mask_str if mask_str.isidentifier() else f"({mask_str})"
            ptr_expr = (
                f"{var} + (tl.full({shape_base}.shape, {simplified_index}, {idx_dtype}))"
            )
            result_shape = mask_shape
            is_vector_mask = True

        line = f"tl.load({ptr_expr}, {mask_str}, other={other_val})"
        if (
            dtype in (torch.float16, torch.bfloat16)
            and config.triton.codegen_upcast_to_fp32
        ):
            line += ".to(tl.float32)"
            dtype = torch.float32
        if dtype == torch.bool and torch.version.hip is None:
            line += ".to(tl.int1)"
            dtype = torch.bool

        load_buffer = self.get_load_buffer(indexing)
        if (
            name in self.cse.invalidated_stores
            and V.graph.get_current_device_or_throw().type != "cpu"
        ):
            load_buffer.writeline(DeferredLine(name, "tl.debug_barrier()"))
        if hasattr(self, "_handle_pdl_before_access"):
            self._handle_pdl_before_access(load_buffer, name)
        result_var = self.cse.generate(
            load_buffer, line, dtype=dtype, shape=result_shape
        )
        if hasattr(self, "_handle_pdl_after_load"):
            self._handle_pdl_after_load(load_buffer, result_var)
        if result_var.use_count > 1:
            load_counts[name] -= 1
        if not isinstance(result_var, TritonCSEVariable):
            raise AssertionError(
                f"expected TritonCSEVariable, got {type(result_var)}"
            )
        result_var.mask_vars = indexing.mask_vars
        if not self.inside_reduction or load_buffer is self.body:
            self.outside_loop_vars.add(result_var)
        if is_vector_mask and isinstance(result_var, NPUTritonCSEVariable):
            result_var._npu_masked_scalar_load = True
        if (
            not self._load_other
            and hasattr(self, "_is_zero_in_autotune_block")
            and self._is_zero_in_autotune_block(name)
        ):
            result_var.zero_in_autotune_block = True
        return result_var

    def load(self, name: str, index: sympy.Expr):
        restore_other = False
        saved_other = None
        if ncfg.elide_reduction_where and self._maybe_pick_reduction_load_fill(name):
            fill = self._pick_reduction_load_fill()
            if fill is not None:
                saved_other = self._load_other
                self._load_other = fill
                restore_other = True
        if not restore_other and self._load_other in (
            float("-inf"),
            float("inf"),
        ):
            # The scalar-accumulator path re-masks every value it consumes to
            # 0; when this load feeds nothing else the padding is dead.  The
            # vendor compiler converts -inf to 255 inside integer loads, so
            # retype the dead sentinel at emission instead of a post-hoc text
            # scan (the scan's mask-token union could not attribute the
            # re-mask to the right load).  The gate reads must never break
            # codegen: any failure here keeps the upstream fill.  Integer
            # loads only: the -inf poisoning is an integer-load phenomenon,
            # and a float load's -inf padding is semantically live for
            # max/min.
            try:
                is_int_load = not V.graph.get_dtype(name).is_floating_point
                scalar_path = is_int_load and bool(self.use_scalar_accumulators)
            except Exception:
                scalar_path = False
            if scalar_path:
                load_node = getattr(V.interpreter, "current_node", None)
                if (
                    _npu_load_touches_reduction(self, load_node) is True
                    and _npu_load_all_consumers_scalar_remasked(load_node)
                ):
                    saved_other = self._load_other
                    self._load_other = 0
                    restore_other = True
        # Opening the capture window is also what marks "load() is emitting a
        # load right now"; see ``_npu_emitting_load``.
        self._npu_capture_prepared_load_index = True
        self._npu_prepared_load_index = None
        self._npu_prepared_load_options = None
        hoist_pre_group = self._can_hoist_pre_group_load(name, index)
        saved_loads_buf = None
        pre_hoist_len = 0
        if hoist_pre_group:
            saved_loads_buf = self.loads
            pre_hoist_len = len(self._npu_pre_group_loads._lines)
            self.loads = self._npu_pre_group_loads
        prev_in_scalar_load = getattr(self, "_npu_in_scalar_load", False)
        try:
            self._npu_in_scalar_load = True
            result_var = self._npu_load_degenerate_masked_constant(name, index)
            if result_var is None:
                result_var = super().load(name, index)
            if hoist_pre_group:
                # Verify no non-reduction range masks were attached; revert if so.
                has_non_r_mask = any(
                    not prefix_is_reduction(str(m)[0])
                    for m in (getattr(result_var, "mask_vars", None) or ())
                    if str(m)
                )
                if has_non_r_mask:
                    moved = self._npu_pre_group_loads._lines[pre_hoist_len:]
                    del self._npu_pre_group_loads._lines[pre_hoist_len:]
                    saved_loads_buf._lines.extend(moved)
                else:
                    if len(self._npu_pre_group_loads._lines) > pre_hoist_len:
                        var_name = str(result_var)
                        if var_name not in self._npu_hoisted_1d_load_names:
                            self._npu_hoisted_1d_load_names.append(var_name)
                    self.outside_loop_vars.add(result_var)
            if config.test_configs.runtime_triton_shape_assert:
                result_var._npu_load_index = self._npu_prepared_load_index
            # Seed the pad-lane and axis-sym facts while the chosen ``other``
            # fill is still live on self._load_other (both seedings read it).
            mask_term_syms = self._seed_load_axis_syms(
                result_var, index, self._npu_prepared_load_index
            )
            self._maybe_record_select_lane_load(
                name, result_var, index, self._npu_prepared_load_index,
                self._npu_prepared_load_options, mask_term_syms,
            )
            self._record_reduction_load_padinfo(result_var, index)
            self._npu_pg_record(result_var, name, index)
        finally:
            if saved_loads_buf is not None:
                self.loads = saved_loads_buf
            self._npu_in_scalar_load = prev_in_scalar_load
            self._npu_capture_prepared_load_index = False
            self._npu_prepared_load_index = None
            self._npu_prepared_load_options = None
            if restore_other:
                self._load_other = saved_other
        _bufs = (
            [self._npu_pre_group_loads, self.loads, self.compute, self.body]
            if hoist_pre_group
            else [self.loads, self.compute, self.body]
        )
        if ncfg.inject_care_padding:
            _apply_to_first_buffer(_care_padding_transform, _bufs)
        if ncfg.rewrite_int1_cast_as_ne:
            _apply_to_first_buffer(_int1_cast_transform, _bufs)
        return result_var

    def _maybe_pick_reduction_load_fill(self, name=None):
        """Cheap gate: only attempt fill selection for a reduction-axis load in
        a non-persistent reduction with no active semantic mask_loads override
        (``_load_other is None`` means upstream would default to 0.0).  A
        special fill is a floating-point device value; integer loads keep the
        upstream default."""
        if not self.inside_reduction:
            return False
        if getattr(self, "persistent_reduction", False):
            return False
        if self._load_other is not None:
            # A torch-level masked_fill / index-put already pinned the fill; do
            # not second-guess it.
            return False
        if name is not None:
            try:
                if not V.graph.get_dtype(name).is_floating_point:
                    return False
            except Exception:
                return False
        return True

    def _pick_reduction_load_fill(self):
        """Return the non-default ``other`` fill for the CURRENT FX load node so
        that every reduction it feeds lands on its identity, or None to keep the
        default 0.0.  Delegates to the FX-cone solver; never raises."""
        load_node = getattr(V.interpreter, "current_node", None)
        if load_node is None or str(getattr(load_node, "target", "")) != "load":
            return None
        # Only reduction-axis loads can profit; an invariant load's pad lane is
        # already the finite real value and never needs a special fill.
        if _npu_load_touches_reduction(self, load_node) is not True:
            return None
        try:
            fill = _npu_solve_reduction_fill(self, load_node)
        except Exception:
            return None
        if fill is None or fill == 0.0:
            return None  # 0.0 is the default; nothing to change
        return fill


    def _record_reduction_load_padinfo(self, result_var, index: sympy.Expr):
        """Seed a loaded var's reduction pad-lane fact (``_npu_pad``).

        A reduction accumulator guard ``_acc = tl.where(mask, combine(_acc, v),
        _acc)`` is dead only if ``v`` equals the reduction identity on the pad
        lanes (``r_index >= r_numel``) that a non-mask-divisible tile exposes.
        Whether a given load is neutral on those lanes depends on the load's
        *address* and *mask* — known structurally HERE (sympy index +
        ``mask_vars``), NOT recoverable from ``other=`` text later.  This is the
        seed of the whole pad-lane dataflow: every other value derives its fact
        from these loads via ``NPUTritonCSEVariable.update_on_args``.

        Classification → seeded fact:
          * address does NOT depend on any reduction axis — the load is
            reduction-invariant, so its pad-lane value equals the (finite) valid
            value of the same row → ``FIN``.
          * address depends on a reduction axis AND every reduction mask is
            present in ``mask_vars`` — pad lanes are masked, so the pad value is
            exactly the load's ``other`` fill → ``("c", other)``.
          * address depends on a reduction axis but the mask does NOT cover it
            (a reshaped/flat index whose only mask is ``x``) — pad lanes read OUT
            OF BOUNDS, ``other`` does not apply → ``TOP``.  (The load()-time
            neutraliser upgrades this to the masked/``cov`` case when safe.)

        Only meaningful inside a non-persistent reduction; a no-op otherwise.
        """
        if not self.inside_reduction:
            return
        if getattr(self, "persistent_reduction", False):
            return
        if not isinstance(result_var, NPUTritonCSEVariable):
            return
        if not isinstance(index, sympy.Expr):
            return

        # Which reduction range-tree nodes does the address actually touch?
        addr_r_syms = set()
        for sym in index.free_symbols:
            node = self.range_tree_nodes.get(sym)
            if node is not None and node.root.is_reduction:
                addr_r_syms.add(sym)

        if not addr_r_syms:
            # Reduction-invariant load: same in-bounds address on pad lanes as on
            # valid lanes → finite (its concrete value is data-dependent).
            result_var._npu_pad = _PAD_FIN
            return

        # Partial-node loads no longer guarantee ``other`` on uncovered pad lanes
        # after value broadcast. Tree-wide masks cannot prove those lanes safe;
        # retain an unknown pad fact so reduction() keeps the accumulator guard.
        for tree in self.range_trees:
            if not tree.is_reduction:
                continue
            mapping = getattr(tree, "tree_node_mapping", {}) or {}
            odometer = getattr(tree, "_npu_scalar_odometer", None) or set()
            free = {
                node.name
                for node in tree.nodes.values()
                if node.name not in mapping and node.name not in odometer
            }
            if len(free) <= 1:
                continue
            touched = {str(sym) for sym in addr_r_syms} & free
            if touched and touched != free:
                result_var._npu_pad = _PAD_TOP
                return

        # ``other`` fill for this load (default 0.0 when a mask is present).
        other = getattr(self, "_load_other", None)
        try:
            other_val = float(other) if other is not None else 0.0
        except Exception:
            other_val = None

        # Does the load's mask cover EVERY reduction range tree whose node the
        # address uses?  mask_vars is a set like {"r0_2mask", "r0_1mask",
        # "x0mask"}; a reduction mask token is "<prefix>mask".
        mask_vars = {str(m) for m in getattr(result_var, "mask_vars", ()) or ()}
        needed_prefixes = set()
        for sym in addr_r_syms:
            node = self.range_tree_nodes.get(sym)
            if node is not None:
                needed_prefixes.add(node.root.prefix)
        covered = all(f"{p}mask" in mask_vars for p in needed_prefixes)
        # Masked pad lanes → exact ``other`` fill; else (OOB / non-float other) unknown.
        result_var._npu_pad = ("c", other_val) if covered and other_val is not None else _PAD_TOP

    def _seed_load_axis_syms(self, result_var, index, prepared_index):
        """Seed a loaded var's axis-sym fact and return the mask-term facts.

        ``load`` is opaque to ``update_on_args`` (its value comes from memory),
        so the fact is seeded here, where the three structural sources are all
        live:

          * the *address* -- the prepared sympy index, whose range-tree leaves
            name the axes the loaded value varies over;
          * the *mask* -- ``result_var.mask_vars``, each term resolved by
            ``_npu_axis_syms_of_mask_term`` (a 2-D loaded mask therefore hands
            ``{x0, x1}`` straight to its consumer);
          * the ``other`` *fill* -- ``self._load_other``, the value upstream is
            about to splice in on masked-off lanes.

        Any unknown source yields TOP, so a consumer can never read a narrower
        extent than the value really has. Returns the per-term mask facts so
        the caller can record them without resolving the names twice.
        """
        if not isinstance(prepared_index, sympy.Expr):
            prepared_index = index
        mask_terms = tuple(getattr(result_var, "mask_vars", ()) or ())
        mask_term_syms = {
            term: _npu_axis_syms_of_mask_term(self, term) for term in mask_terms
        }
        if not isinstance(result_var, NPUTritonCSEVariable):
            return mask_term_syms
        syms = _npu_axis_syms_from_sympy(prepared_index)
        for fact in list(mask_term_syms.values()) + [
            _npu_axis_syms_of(self._load_other)
        ]:
            if syms is None or fact is None:
                syms = None
                break
            syms = syms | fact
        result_var._npu_axis_syms = syms
        return mask_term_syms

    def _maybe_record_select_lane_load(
        self,
        name: str,
        result_var,
        index: sympy.Expr,
        prepared_index: sympy.Expr | None = None,
        options=None,
        mask_term_syms=None,
    ):
        """Structurally flag a stride-k select-lane load for the extract_slice
        rewrite, keyed by its result-var name.

        Detection is on the *sympy* index (not rendered text), at load() time
        where the index is still the flat pre-linearize form (e.g. ``2*x1`` for
        a ``x[...,0]`` select over a contiguous size-K inner axis). The criteria:

          * every free symbol is a free (non-reduction) range-tree node — a
            dynamic-shape stride carries a size symbol (``ks0``) that is NOT a
            range-tree node, so those bail here (correct: the lane isn't literal);
          * the index is affine with integer coefficients (no ModularIndexing /
            FloorDiv residue after removing the linear terms);
          * the minimum coefficient K is in {2,4,8} and there is NO unit-stride
            leaf — i.e. the innermost memory run is a strided gather of width K;
          * every leaf extent and the target buffer's static storage length are
            known, so the widened read can be bounds-checked (unknown/dynamic
            bounds fail closed).

        The returned ``result_var`` names the exact load line codegen_body will
        rewrite, so no text classification is needed there. Gated on
        NPU_SELECT_EXTRACT_SLICE and only in linearize mode.

        Alongside the lane/index, record every shape fact the rewrite needs:
        the address's inner extent, the mask block shapes, the axis-sym fact of
        the loaded value, the per-term mask facts, and whether ``indexing()``
        put a ``tl.broadcast_to`` on the pointer (with the shape it broadcast
        to). It also records the highest address the affine index selects and
        the target buffer's static storage length, so the rewrite only widens
        when the extra lanes stay inside the allocation. They are read off the
        load's IndexingOptions, ``mask_vars`` and the CSEProxy-maintained CSE
        metadata while all of them are live, so the rewrite never has to parse
        or scan the generated body.
        """
        if not ncfg.select_extract_slice:
            return
        if not self._npu_linearize:
            return
        if self.inside_reduction:
            return
        var_name = getattr(result_var, "name", None)
        if not var_name or not isinstance(index, sympy.Expr):
            return

        leaves = {}
        for sym in index.free_symbols:
            node = self.range_tree_nodes.get(sym)
            if node is None or node.root.is_reduction:
                return  # non-node symbol (dynamic ks0) or reduction leaf → skip
            try:
                coeff = index.coeff(sym, 1)
            except Exception:
                return
            if not isinstance(coeff, (int, sympy.Integer)):
                return
            leaves[sym] = int(coeff)
        if not leaves:
            return
        # Affine: removing all linear terms must leave a non-negative integer
        # constant (negative shifts can underflow below pointer 0).
        residue = index - sum(sympy.Integer(c) * s for s, c in leaves.items())
        if not isinstance(residue, (int, sympy.Integer)):
            return
        residue = int(residue)
        if residue < 0:
            return
        if any(c == 1 for c in leaves.values()):
            return  # a unit-stride leaf means the inner run is already contiguous
        k = min(leaves.values())
        if k not in (2, 4, 8):
            return
        slice_offset = residue % k
        base_offset = residue - slice_offset
        # For an odd column of aligned stride-2 pairs (e.g. ``1 + 2*x0 + 16*x1``
        # or ``9 + 2*x0 + 16*x1``), Case B reads the aligned pair from
        # ``base_offset`` and selects lane 1 via ``extract_slice``. Only k == 2
        # with even strides is admitted for a nonzero slice_offset.
        if slice_offset and (k != 2 or any(c % k for c in leaves.values())):
            return
        # Widening reads k contiguous lanes per selected element starting from
        # ``base_offset``, so the widened tail can cross the allocation end on
        # the final row. Record static bounds here; unknown extents or dynamic
        # buffers fail closed.
        max_index = base_offset
        for sym, coeff in leaves.items():
            length = getattr(self.range_tree_nodes.get(sym), "length", None)
            if not isinstance(length, (int, sympy.Integer)):
                max_index = None
                break
            length = int(length)
            if length <= 0:
                max_index = None
                break
            max_index += coeff * (length - 1)
        buffer_len = self._select_lane_static_buffer_length(name)
        if max_index is None or buffer_len is None:
            return
        if max_index + k - 1 >= buffer_len:
            return
        if not isinstance(prepared_index, sympy.Expr):
            prepared_index = index
        self._npu_select_lane_loads[var_name] = {
            "lane": k,
            "index": prepared_index,
            "residue": residue,
            "slice_offset": slice_offset,
            "max_index": max_index,
            "buffer_len": buffer_len,
            "pointer": self.args.input(name),
            # Shape facts captured here, while the load's IndexingOptions and
            # CSE variables are still live. The rewrite below must not re-derive
            # them from the generated body text.
            "addr_real_inner": self._select_lane_addr_has_real_inner(
                options, prepared_index
            ),
            "mask_terms": list(getattr(result_var, "mask_vars", ()) or ()),
            # Axis-sym dataflow facts: which free axes the loaded value varies
            # over, and the same per mask term (the rewrite needs the terms
            # apart to tell the replaced inner mask from the rest).
            "value_axis_syms": getattr(result_var, "_npu_axis_syms", None),
            "mask_term_syms": dict(mask_term_syms or {}),
            # ``append_broadcast``: indexing() widened the address to
            # ``expand_shape``, so every non-1 entry of it is a slot the
            # emitted pointer really spans, on top of the index's own axes.
            "has_ptr_broadcast": bool(getattr(options, "expand_str", None)),
            "ptr_expand_shape": tuple(
                str(e) for e in (getattr(options, "expand_shape", None) or ())
            ),
        }

    @staticmethod
    def _select_lane_static_buffer_length(name: str) -> int | None:
        """Static element length reachable from ``name``'s pointer, else None.

        Computes the required storage length of the buffer layout only when
        size, stride and offset are all static integers. Dynamic or unknown
        buffers fail closed so the select-lane rewrite cannot widen past them.
        """
        try:
            graph = V.graph
            scheduler = getattr(graph, "scheduler", None)
            if scheduler is not None:
                name = getattr(scheduler, "mutation_real_name", {}).get(name, name)
            buf = graph.try_get_buffer(name)
            if buf is None:
                return None
            layout = buf.get_layout()
            size = tuple(layout.size)
            stride = tuple(layout.stride)
            offset = layout.offset
        except Exception:
            return None
        if len(size) != len(stride):
            return None
        values = (*size, *stride, offset)
        if not all(isinstance(v, (int, sympy.Integer)) for v in values):
            return None
        size = tuple(int(v) for v in size)
        stride = tuple(int(v) for v in stride)
        offset = int(offset)
        if any(v <= 0 for v in size) or any(v < 0 for v in stride) or offset != 0:
            return None
        return offset + sum((sz - 1) * st for sz, st in zip(size, stride)) + 1

    @staticmethod
    def _select_lane_widened_bounds_ok(target, width: int) -> bool:
        """Whether a ``width``-lane widened read stays inside the buffer."""
        max_index = target.get("max_index")
        buffer_len = target.get("buffer_len")
        if not isinstance(max_index, int) or not isinstance(buffer_len, int):
            return False
        if not isinstance(width, int) or isinstance(width, bool):
            return False
        if (
            isinstance(max_index, bool)
            or isinstance(buffer_len, bool)
            or max_index < 0
            or width <= 0
        ):
            return False
        # The original affine index selects up to max_index; widening reads
        # width - 1 additional elements past it on the final row.
        return max_index + width - 1 < buffer_len

    @staticmethod
    def _shape_inner_extent_is_one(shape) -> bool:
        """Whether a CSE block shape's trailing (inner-slot) extent is one.

        Triton right-aligns block shapes, so the last entry is the slot this
        rewrite widens. ``None`` means the shape is unknown and must be treated
        as unsafe.
        """
        if shape is None:
            return False
        if not len(shape):
            return True
        return str(shape[-1]) == "1"

    def _select_lane_addr_has_real_inner(self, options, index) -> bool:
        """True iff the load address already carries a real inner extent.

        The rewrite appends a k-wide lane at the inner slot, so every other
        operand there must be 1. Two structural sources can break that:
          * ``indexing()`` broadcast the address to the dense tile shape and the
            trailing dense extent is a real block (multi-real-block layouts);
          * the prepared index references a CSE temporary whose block shape
            keeps a real trailing extent.
        Both are read off the IndexingOptions / CSEProxy shape metadata; no
        text re-parsing of the emitted address.
        """
        expand_str = getattr(options, "expand_str", None)
        expand_shape = getattr(options, "expand_shape", None)
        if expand_str is not None and expand_shape:
            if str(expand_shape[-1]) != "1":
                return True
        for sym in getattr(index, "free_symbols", ()):
            var = self.cse.varname_map.get(getattr(sym, "name", ""))
            if var is not None and not self._shape_inner_extent_is_one(
                getattr(var, "shape", None)
            ):
                return True
        return False

    def _select_lane_axis_slots(self, axis_name, slot_of_name, _seen=None):
        """Tensor slots one range-tree axis name occupies, or None.

        A free axis normally owns exactly one slot (``var_tensor_dims``). In
        linearize mode a fused axis is decomposed into ``outer*c + inner`` and
        recorded in ``tree_node_mapping``; such a name owns no slot of its own,
        so it expands to the slots of the split children it maps to. A name
        that is neither -- a foreign axis, or a reduction leaf -- yields None
        and every caller fails safe.
        """
        slot = slot_of_name.get(axis_name)
        if slot is not None:
            return frozenset((slot,))
        if _seen is None:
            _seen = set()
        if axis_name in _seen:
            return None
        _seen.add(axis_name)
        for tree in self.range_trees:
            mapped = (getattr(tree, "tree_node_mapping", {}) or {}).get(axis_name)
            if mapped is None:
                continue
            slots = set()
            for sym in getattr(mapped, "free_symbols", ()) or ():
                part = self._select_lane_axis_slots(
                    getattr(sym, "name", str(sym)), slot_of_name, _seen
                )
                if part is None:
                    return None
                slots |= part
            return frozenset(slots)
        return None

    def _select_lane_syms_slots(self, syms, slot_of_name):
        """Slots a set of axis names spans, or None if any cannot be placed."""
        if syms is None:
            return None
        slots = set()
        for name in syms:
            part = self._select_lane_axis_slots(name, slot_of_name)
            if part is None:
                return None
            slots |= part
        return frozenset(slots)

    def _select_lane_spanned_slots(self, target, ndim, slot_of_name):
        """Exact set of tensor slots the loaded value spans, or None.

        ``extract_slice`` sizes must describe the VALUE being sliced, not the
        kernel tile. Both contributions are facts recorded at load() time, so
        nothing here reads the generated body:

          * ``value_axis_syms`` -- the axes the value varies over (address,
            mask terms and ``other`` fill, unioned by ``_seed_load_axis_syms``
            over the CSEProxy dataflow), mapped to slots here;
          * ``has_ptr_broadcast`` -- ``indexing()`` emitted
            ``tl.broadcast_to(addr, expand_shape)``, which gives the pointer a
            real extent at every non-1 slot of that shape even where the
            address itself does not vary.

        None means some operand's placement could not be proven, so the caller
        must leave the load untouched rather than guess a width of 1.
        """
        slots = self._select_lane_syms_slots(
            target.get("value_axis_syms"), slot_of_name
        )
        if slots is None:
            return None
        if not target.get("has_ptr_broadcast"):
            return slots
        shape = target.get("ptr_expand_shape") or ()
        if len(shape) != ndim:
            return None
        return slots | {s for s, extent in enumerate(shape) if extent != "1"}

    def _select_lane_extract_sizes(
        self,
        target,
        ndim,
        inner_slot,
        slot_to_name,
        name_to_token,
        inner_size,
        *,
        require_inner_unspanned=False,
    ):
        """Per-slot ``extract_slice`` sizes for one select-lane load.

        The inner slot takes ``inner_size`` (caller's geometry); every other
        slot takes its tile token when the loaded value spans that slot and
        ``1`` when it does not. Returns ``None`` if the value's spanned slots
        cannot be proven, if ``require_inner_unspanned`` is set and the value
        already spans ``inner_slot``, or if a needed tile token is missing.
        """
        slot_of_name = {name: slot for slot, name in slot_to_name.items()}
        spanned_slots = self._select_lane_spanned_slots(target, ndim, slot_of_name)
        if spanned_slots is None:
            return None
        if require_inner_unspanned and inner_slot in spanned_slots:
            return None
        sizes = []
        for s in range(ndim):
            if s == inner_slot:
                sizes.append(inner_size)
                continue
            axis = slot_to_name.get(s)
            tok = name_to_token.get(axis)
            if tok is None:
                return None
            sizes.append(tok if s in spanned_slots else "1")
        return sizes

    def _select_lane_other_mask_spans_inner(
        self, target, inner_slot, inner_mask_tok, slot_of_name
    ):
        """True iff a mask term other than the replaced inner one spans the
        inner slot -- or cannot be placed at all.

        Case B swaps only the inner mask TOKEN for the widened-tail mask. Every
        other term keeps its original extent, so one that carries the inner
        slot (a coarse ``xmask``, or a derived predicate over the inner axis)
        would be ANDed against the k*-wide lane mask and collide there
        ("incompatible dimensions at index N"). The per-term axis-sym facts are
        recorded at load() time, so this is a dataflow query, not a walk over
        the emitted mask expression.
        """
        for term, syms in (target.get("mask_term_syms") or {}).items():
            if term == inner_mask_tok:
                continue
            slots = self._select_lane_syms_slots(syms, slot_of_name)
            if slots is None or inner_slot in slots:
                return True
        return False

    @staticmethod
    def _select_lane_base_index_has_foreign_axis(
        base_index, inner_name, slot_names
    ) -> bool:
        """True iff ``base_index`` references an axis that owns no slot here.

        ``slot_names`` is the set of range-tree node names that map to a tensor
        slot of this kernel's free (non-reduction) layouts. Once the
        ``k*inner`` term is removed, every remaining base symbol must be one of
        those names: the widened lane vector occupies the inner slot, so the
        remaining terms can only broadcast against it from OTHER slots
        ([tok, 1]-style vs [1, k*tok]).

        Anything else is an axis from a layout that owns no slot in this kernel
        (e.g. a y/z/r axis mixed into this buffer's addressing by a fused
        multi-layout graph). Its extent lives on the inner slot, so the k*-wide
        lane would collide with it ("incompatible dimensions at index N:
        <extent> and k*tok"). Do not whitelist by prefix: x/r are not the only
        axis prefixes (y/z trees exist) and guessing wrong re-enables the crash
        this guard exists to prevent.
        """
        for sym in getattr(base_index, "free_symbols", ()):
            name = getattr(sym, "name", "")
            if name == inner_name or name in slot_names:
                continue
            return True
        return False

    def _select_lane_mask_has_real_inner(self, terms, inner_name, inner_mask_tok):
        """True iff a mask term other than the replaced inner mask keeps a real
        inner extent.

        The strided-slice rewrite swaps the inner mask token for a k-wide tail
        mask. Any other term whose trailing block extent is not 1 cannot be
        ANDed with it. Terms are the CSEVariables recorded on the load's
        ``mask_vars`` (shape maintained by CSEProxy) plus axis mask names; a
        term that is not a CSE variable and not an axis mask carries no block
        shape of its own, so it cannot collide.
        """
        axis_masks = {tree.mask_name() for tree in self.range_trees}
        for term in terms:
            if isinstance(term, str):
                if term in (inner_mask_tok, "None") or term in axis_masks:
                    continue
                if term in (inner_name, f"{inner_name}index"):
                    return True
                var = self.cse.varname_map.get(term)
            else:
                var = term
            if var is None:
                continue
            if not self._shape_inner_extent_is_one(getattr(var, "shape", None)):
                return True
        return False

    # -- permute-gather reduction rewrite: thin delegates into
    # permute_gather_rewrite.py (kept as methods for the call sites and the
    # tests' monkeypatching of _npu_pg_rewrite_body).

    def _npu_pg_record(self, result_var, name, index):
        from .permute_gather_rewrite import _npu_pg_record as _impl
        return _impl(self, result_var, name, index)

    def _npu_pg_rewrite_body(self):
        from .permute_gather_rewrite import _npu_pg_rewrite_body as _impl
        return _impl(self)

    def index_to_str(self, index: sympy.Expr) -> str:
        # The index carries PyTorch's Max(1, dim) stride clamp from dynamic conv-output
        # layouts (torch.utils._sympy Max, not sympy.Max); the Triton printer has no max
        # and expands it into long repeated arithmetic. Strip it BEFORE rename_indexing
        # (ps0 → ks0): only pre-rename symbols carry the PRECOMPUTED_SIZE tag the strip
        # needs to prove dim >= 1. Mirror the upstream list path.
        if isinstance(index, list):
            return f"[{', '.join(map(self.index_to_str, index))}]"
        expr = self.rename_indexing(_drop_size_clamp(index))
        if _npu_should_widen_address(self.index_dtype, expr, self.range_tree_nodes):
            # Constructive correctness: widen EVERY axis factor in the address
            # expression, unconditionally — no term analysis, no bounds, no
            # runtime guards. Every product/sum then computes in int64 (triton
            # promotes on any i64 operand), so no address can wrap regardless
            # of term shape (composite strides, FloorDiv/Mod, negative
            # monomials) and correctness holds for ANY runtime shape: there is
            # no snapshot to distrust and nothing to recompile. Tile headers
            # keep lanes int32 (linearize bypasses the upstream
            # arange/full/pid casts); the i64 footprint is bounded by
            # (#free axes x XBLOCK) per address site and absorbed by the
            # autotuner's small-tile fallback when a kernel sits near the UB
            # ceiling. Dropping provably-redundant casts is deliberately NOT
            # this layer's job: a wrong selection may only cost speed, never
            # correctness, so it belongs to an optional demotion pass on top
            # (upstream #91028/d630a2d ValueRange semantics), never here.
            for axis in expr.free_symbols & set(self.range_tree_nodes):
                expr = expr.subs(axis, NpuWiden(axis))
        return self.kexpr(expr)

    def __init__(self, *args, **kwargs):
        # Placeholder before super().__init__() — initialize_range_tree() and
        # the pre-codegen header pass (both run inside super().__init__) gate
        # on this flag. The cross-boundary test MUST match select_index_dtype
        # exactly (same features instance, cached): past 2^31 elements the
        # non-linearize structure cannot stay correct (xoffset =
        # pid.to(i64)*XBLOCK upcasts every arange tile via mixed broadcast —
        # UB doubling 507034 and wrong results), so force the
        # linearize structure: the i64 rides the scalar group_base/real_block
        # chain, tiles stay int32. codegen_linearize then only governs
        # in-range kernels.
        features = kwargs.get("features")
        if features is None and len(args) > 1:
            features = args[1]
        force_linearize = False
        if features is not None:
            try:
                force_linearize = (
                    self.dtype_to_str(features.select_index_dtype()) == "tl.int64"
                )
            except Exception:
                # Fail SAFE, not silent: linearize is the structure this
                # backend deems correct past 2^31, so an undecidable kernel
                # must not fall back to the non-linearize path on a swallowed
                # exception (config semantics may not silently revert to the
                # unsafe path). An in-range kernel hitting this only pays the
                # linearize structure — never correctness.
                log.warning(
                    "select_index_dtype raised; forcing linearize (safe side)",
                    exc_info=True,
                )
                force_linearize = True
        # Kernel-level int64 exemption (RNG kernels): set to True by
        # NPUTritonScheduling.codegen_node_schedule_with_kernel when the
        # schedule contains inductor_randint, before any body codegen.
        # Gates to_dtype/constant/value_expr, the signature *i64 downcast
        # loop and _npu_triton_compute_type. Non-RNG kernels keep the legacy
        # demoted-to-i32 behavior unchanged.
        self._npu_int64_exempt: bool = False
        # mix-order kernels keep the upstream body structure (xoffset =
        # pid * RSPLIT_SIZE + tl.range(0, split_size, XBLOCK) pipeline):
        # the NPU group-dispatch x-axis stepping is incompatible with it.
        mix_order = bool(kwargs.get("mix_order_reduction", False))
        if mix_order and force_linearize:
            # The int64 safety net forces the group-dispatch linearize
            # structure, which the upstream mix-order body (xoffset =
            # pid * RSPLIT_SIZE + tl.range(...)) cannot run under. Refuse the
            # kernel instead of silently dropping the >2^31 safety net.
            raise NotImplementedError(
                "mix-order reduction cannot be codegen'd with the int64 "
                "force_linearize path; use an in-range index dtype or "
                "disable mix_order_reduction for this graph"
            )
        # Snapshot the staged scope once: ContextVar.get() is cheap but the
        # value must not change between the linearize decision and the guard.
        forced_nonlinearize = _npu_force_nonlinearize.get()
        # PyTorch < 2.15 lacks SIMDScheduling._build_combo_kernel and
        # ComboKernel._codegen_sub_kernel_bodies, so upstream generic
        # ComboKernel (e.g. during benchmark_combo_kernel) cannot inject the
        # NPU linearize preamble; keep such sub-kernels on upstream headers.
        disable_linearize = (
            self._npu_disable_linearize
            or mix_order
            or forced_nonlinearize
            or (
                bool(kwargs.get("is_combo_kernel", False))
                and not getattr(self, "_npu_is_te_combo_subkernel", False)
                and not _has_upstream_combo_hooks()
            )
        )
        self._npu_linearize: bool = not disable_linearize and (
            force_linearize or bool(ncfg.codegen_linearize)
        )
        # Staged/sub-parent kernels keep the staged form, but past 2^31 the
        # non-linearize structure is known to be wrong (see
        # _npu_check_staged_linearize). Fail closed instead of continuing on
        # the unsafe path with only a log line.
        _npu_check_staged_linearize(force_linearize)
        self._npu_assert_shapes = {}
        # Armed accumulator-init emission context (see _NPURowStateEmission);
        # set by reduction() for the duration of one upstream call, None
        # otherwise.  The writeline proxy and create_cse_var read it.
        self._npu_acc_emission = None
        self._npu_in_scalar_load: bool = False
        super().__init__(*args, **kwargs)
        # Accumulator inits and resize slices are born here (the upstream
        # giant reduction method writes them inline, no method-level hook),
        # so intercept at the writeline choke point: the dispatch is
        # structural (CSE birth registry for inits, per-variable layout
        # state binding for resizes -- see _NPUEmissionProxy) and the
        # matching lines render deferred from the post-linearize layout.
        # Intercept via an instance-level writeline override instead of
        # replacing the buffer object: the buffer must stay a real
        # IndentedBuffer because upstream sites read it polymorphically
        # (IndentedBuffer.splice isinstance-checks its argument, and
        # reduction-pass text scans iterate it) -- a wrapper class breaks
        # both (CI A-class TypeError: textwrap.dedent got _NPUEmissionProxy).
        _orig_write = self.body.writeline
        self.body.writeline = _NPUEmissionProxy(
            self.body, self, orig_write=_orig_write
        ).writeline
        # Set by TEComboSubKernel after construction; ordinary kernels leave
        # these unset and keep the existing dispatch behavior.
        self._combo_num: int | None = None
        self._combo_local_tile: str | None = None
        self._axis_split_subs: Dict[sympy.Symbol, sympy.Expr] = {}
        # A reduction pass is created at the same boundary where codegen_body()
        # flushes a reduction loop.  Alias expressions are attached later, after
        # range-tree folding has selected the surviving axes, but their scope IDs
        # remain the ones assigned at this IR/codegen boundary.
        self._npu_reduction_loop_passes = []
        self._npu_reduction_index_alias_plans = {}
        self._npu_reduction_index_assignment_state = ReductionIndexAssignmentState()
        # r-axis cross-core split (OUTER reduction): when True, codegen_kernel
        # emits the "partial" form — program_id(0) selects a contiguous chunk of
        # the reduction axis (instead of the x-axis group dispatch), every core
        # walks the full x-tile loop, and the result is stored into a per-core
        # workspace row. Set by NPUTritonScheduling when the rsplit path triggers.
        self.npu_rsplit_partial = False
        # Workspace info filled in when npu_rsplit_partial is set:
        # (ws_inner_name, ws_offset_expr, x_total_numel_str, out_dtype).
        self.npu_rsplit_ws = None
        self.npu_rsplit_axis = None
        self._npu_rsplit_target_out = None
        self._npu_allow_rsplit = False

        # extract_slice select-lane rewrite: result_var name -> lane stride k,
        # populated structurally at load() time (sympy index), consumed at
        # codegen_body time (see _maybe_rewrite_select_lane_load). Structural
        # detection replaces the old regex text classification.
        self._npu_select_lane_loads: Dict[str, Dict[str, Any]] = {}

        # Set by NPUTritonKernelOverrides.constant when an int64 constant is out
        # of int32 range (masked-reduction identity); consulted in codegen_kernel
        # to skip the *i64->*i32 pointer downcast so the kernel stays native i64.
        self._npu_has_wide_i64_const = False

        # Loop-invariant 1D loads (e.g. LayerNorm weight/bias) hoisted structurally
        # before ``for i in range(group_size):`` on persistent reductions.
        self._npu_pre_group_loads = IndentedBuffer()
        self._npu_hoisted_1d_load_names: list[str] = []
        self._npu_vec_argreduce_used = False

        if self._npu_linearize:
            for tree in self.range_trees:
                if not hasattr(tree, 'tree_node_mapping'):
                    tree.tree_node_mapping = {}

    def _record_reduction_loop_pass(self):
        reduction_prefixes = tuple(
            tree.prefix for tree in self.range_trees if tree.is_loop
        )
        reduction_pass = make_reduction_loop_pass(
            len(self._npu_reduction_loop_passes), reduction_prefixes
        )
        for prefix in reduction_prefixes:
            aliases = self._npu_reduction_index_alias_plans.get(prefix, ())
            reduction_pass = attach_reduction_index_aliases(
                (reduction_pass,), prefix, aliases
            )[0]
        self._npu_reduction_loop_passes.append(reduction_pass)
        return reduction_pass

    def _bind_reduction_index_alias_plan(self, tree, visible_symbols):
        alias_exprs = (
            getattr(tree, "_npu_reduction_index_alias_exprs", {}) or {}
        )
        aliases = build_reduction_index_aliases(alias_exprs)
        validate_reduction_index_alias_scope(aliases, visible_symbols)
        self._npu_reduction_index_alias_plans[tree.prefix] = aliases
        self._npu_reduction_loop_passes = list(
            attach_reduction_index_aliases(
                self._npu_reduction_loop_passes, tree.prefix, aliases
            )
        )
        return aliases

    def _reduction_loop_passes_for_prefix(self, prefix):
        return tuple(
            reduction_pass
            for reduction_pass in self._npu_reduction_loop_passes
            if prefix in reduction_pass.reduction_prefixes
        )

    def _refactor_clamp_stride(self, index: sympy.Expr) -> sympy.Expr:
        """Re-fold an expanded ``(1+H)^k`` store stride onto a precomputed symbol.

        A store into this kernel's own conv-output-shaped buffer carries strides
        ``Max(1, dim)^k`` with ``dim = 1 + H`` and ``H`` a nested FloorDiv chain
        (e.g. ``((s-3)//4 - 3)//2``). Core drops the clamp and EXPANDS the power,
        so the per-axis stride prints as ``x1*(1+H) + x2*(1+2H+H^2) + ...`` and the
        long ``H`` text repeats ~6x in one index (see squeezenet1_1 backward). The
        matching *load* of the same ``dim`` registers ``Max(1, dim)`` as a
        precomputed size and prints the opaque ``ks`` arg instead.

        This pass restores that symmetry WITHOUT dropping the clamp:
          1. detect the shared compound base ``dim = 1 + H`` from the per-axis
             linear stride coefficients (the linear-stride axis has coeff dim);
          2. register ``Max(1, dim)`` via ``lookup_precomputed_size`` — the SAME
             key the load used, so it dedups to the load's ``ks`` symbol (or mints
             one arg if load didn't);
          3. substitute ``H -> sym - 1`` so ``(1+H)^k`` collapses to ``sym^k``,
             which prints as ``ks*ks`` exactly like the load side.

        Runtime-exact: ``sym = Max(1, 1+H) = 1+H`` since conv output dims are >= 1.
        No-op unless a compound ``(1+H)`` base with a FloorDiv chain is present.
        """
        if not isinstance(index, sympy.Expr) or not index.has(FloorDiv):
            return index
        sizevars = V.graph.sizevars
        var_ranges = self.var_ranges()
        iter_syms = [s for s in index.free_symbols if s in var_ranges]
        if not iter_syms:
            return index

        # Collect candidate bases: for each iteration var, factor its linear
        # coefficient; a compound base (carrying a FloorDiv) is the (1+H) dim.
        base = None
        for xi in iter_syms:
            coeff = index.coeff(xi, 1)
            if coeff == 0 or not coeff.has(FloorDiv):
                continue
            fac = sympy.factor(coeff)
            cand = fac.args[0] if isinstance(fac, sympy.Pow) else fac
            # Only accept a clean compound "1 + <FloorDiv chain>" form.
            if not (isinstance(cand, sympy.Add) and cand.has(FloorDiv)):
                continue
            if base is None:
                base = cand
            elif base != cand:
                # Mixed bases in one index — bail (keep upstream form).
                return index
        if base is None:
            return index

        h = sympy.expand(base - _ONE)  # H == dim - 1, the FloorDiv chain
        if not h.free_symbols or not index.has(h):
            return index

        # Register Max(1, dim) — identical key to the load's clamp so it dedups.
        try:
            sym = sizevars.lookup_precomputed_size(_TorchMax(_ONE, base))
        except Exception:
            return index
        if not isinstance(sym, sympy.Symbol):
            return index

        folded = sympy.expand(sympy_subs(index, {h: sym - _ONE}))
        if folded.has(FloorDiv):
            # Didn't fully collapse — don't emit a half-refactored index.
            return index
        # Numeric identity guard: sym == 1 + H.
        try:
            probe = {s: sympy.Integer(7) for s in (index.free_symbols | folded.free_symbols)}
            probe[sym] = sympy.Integer(1) + h.subs(probe)
            if sympy.simplify(index.subs(probe) - folded.subs(probe)) != 0:
                return index
        except Exception:
            return index
        return folded

    def prepare_indexing(self, index):
        index = super().prepare_indexing(index)
        if self._npu_linearize:
            index = self._maybe_split_fused_axes(index)
            index = self._maybe_split_strided_axis(index)
            index = self._simplify_compound_indexing(index)
            index = self._fold_dualview_reduction_index(index)
            # Re-apply precomputed replacements: _simplify_compound_indexing may
            # expand precomputed symbols (via inv_precomputed_replacements) and
            # leave expanded forms like FloorDiv(s1,4)*FloorDiv(s1,4) unreplaced.
            from torch._inductor.utils import sympy_subs
            index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
            index = self._canonicalize_range_symbols(index)
        if ncfg.refactor_clamp_stride:
            index = self._refactor_clamp_stride(index)
        index = self._fold_trivial_modular_indexing(index)
        return index

    def _canonicalize_range_symbols(self, index: sympy.Expr) -> sympy.Expr:
        by_name = None
        subs = None
        for var in index.free_symbols:
            if self.range_tree_nodes.get(var) is not None:
                continue  # already the canonical object
            if by_name is None:
                by_name = {s.name: s for s in self.range_tree_nodes}
            canon = by_name.get(var.name)
            if canon is not None and canon is not var:
                if subs is None:
                    subs = {}
                subs[var] = canon
        if subs:
            from torch._inductor.utils import sympy_subs
            index = sympy_subs(index, subs)
        return index

    def _simplify_compound_indexing(self, index: sympy.Expr) -> sympy.Expr:
        """Simplify ModularIndexing/FloorDiv on fused iteration variables.

        When a range tree has sub-nodes x0 (divisor=1, length=d) and x1
        (divisor=d), the fused variable x2 satisfies x2 = x0 + d*x1.
        So ModularIndexing(x2, d, m) = ModularIndexing(x1, 1, m) and
        FloorDiv(x2, d) = x1. This method performs these substitutions
        by looking up the tree structure directly.
        """
        if not index.has(ModularIndexing) and not index.has(FloorDiv):
            return index

        # Build a lookup: for each symbol that is a tree node,
        sizevars = V.graph.sizevars

        for tree in self.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            all_nodes = list(tree.nodes.values())
            if len(all_nodes) < 2:
                continue
            # For each pair of nodes in the same tree, if node_a's divisor
            # matches the divisor used in ModularIndexing(node_b, divisor, m),
            # we can substitute.
            for node in all_nodes:
                # node.expr tells us how this node relates to the tree's index_sym
                # FloorDiv(xindex, d) means this node = xindex // d
                # ModularIndexing(xindex, d, l) means this node = (xindex // d) % l
                # The fused variable (xindex itself) has expr = FloorDiv(xindex, 1)
                pass

        # Direct approach: for each ModularIndexing(sym, d, m) in the index,
        # check if sym is a node in a tree that has another node at divisor d.
        # If so, that other node IS the result of sym // d (modulo its length).
        replacements: Dict[sympy.Expr, sympy.Expr] = {}

        for atom in index.atoms(ModularIndexing):
            base, divisor, modulus = atom.args
            if not isinstance(base, sympy.Symbol):
                # Handle compound base: ModularIndexing(c0*s0 + c1*s1 + ..., 1, m)
                # If all terms except one have coefficients divisible by m,
                # simplify to ModularIndexing(remaining_term, 1, m).
                if divisor == sympy.Integer(1) and base.is_Add:
                    terms = base.as_ordered_terms()
                    non_divisible = []
                    for term in terms:
                        coeff, _ = term.as_coeff_Mul()
                        if coeff == sympy.S.One:
                            # bare symbol, coeff=1, not divisible by m unless m==1
                            if modulus == sympy.Integer(1):
                                continue
                            non_divisible.append(term)
                        elif isinstance(coeff, sympy.Integer) and isinstance(modulus, sympy.Integer):
                            if int(coeff) % int(modulus) != 0:
                                non_divisible.append(term)
                        else:
                            non_divisible.append(term)
                    if len(non_divisible) == 1 and non_divisible[0] != base:
                        replacements[atom] = ModularIndexing(
                            non_divisible[0], sympy.Integer(1), modulus
                        )
                    elif len(non_divisible) > 1 and len(non_divisible) < len(terms):
                        remainder = sympy.Add(*non_divisible)
                        replacements[atom] = ModularIndexing(
                            remainder, sympy.Integer(1), modulus
                        )
                # Handle symbolic divisor: ModularIndexing(sum_of_terms, D, m)
                # If one term has coeff == D and the rest have max < D,
                # and the extracted var has range <= m, fold to that var.
                elif divisor != sympy.Integer(1) and base.is_Add:
                    var_ranges = self.var_ranges()
                    inv_precomputed = sizevars.inv_precomputed_replacements
                    divisor_expanded = sympy_subs(divisor, inv_precomputed) if inv_precomputed else divisor
                    terms = base.as_ordered_terms()
                    for i, term in enumerate(terms):
                        iter_vars_in_term = [v for v in term.free_symbols if v in var_ranges]
                        if len(iter_vars_in_term) != 1:
                            continue
                        var = iter_vars_in_term[0]
                        full_coeff = sympy.cancel(term / var)
                        coeff_expanded = sympy_subs(full_coeff, inv_precomputed) if inv_precomputed else full_coeff
                        try:
                            if not sizevars.statically_known_equals(coeff_expanded, divisor_expanded):
                                continue
                        except Exception:
                            continue
                        remainder_terms = terms[:i] + terms[i + 1:]
                        if not remainder_terms:
                            var_len = var_ranges[var]
                            try:
                                if sizevars.statically_known_leq(var_len, modulus):
                                    replacements[atom] = var
                            except Exception:
                                pass
                            break
                        remainder = sympy.Add(*remainder_terms)
                        subs = {}
                        ok = True
                        for v in remainder.free_symbols:
                            if v in var_ranges:
                                subs[v] = var_ranges[v] - 1
                            else:
                                ok = False
                                break
                        if not ok:
                            continue
                        try:
                            upper_remainder = sympy.expand(remainder.subs(subs))
                            upper_expanded = sympy_subs(upper_remainder, inv_precomputed) if inv_precomputed else upper_remainder
                            if not sizevars.statically_known_lt(upper_expanded, divisor_expanded):
                                continue
                        except Exception:
                            continue
                        var_len = var_ranges[var]
                        try:
                            if sizevars.statically_known_leq(var_len, modulus):
                                replacements[atom] = var
                                break
                        except Exception:
                            continue
                continue
            node = self.range_tree_nodes.get(base)
            if node is None:
                # base might be a tree's index_sym (e.g. xindex) which is not
                # in range_tree_nodes directly. Look up the tree by index_sym.
                tree = None
                for t in self.range_trees:
                    if t.index_sym() == base:
                        tree = t
                        break
                if tree is None or tree.is_reduction:
                    continue
                if divisor == sympy.Integer(1):
                    continue
                inv_precomputed = sizevars.inv_precomputed_replacements
                divisor_expanded = sympy_subs(divisor, inv_precomputed) if inv_precomputed else divisor
                for other in tree.nodes.values():
                    try:
                        other_div_expanded = sympy_subs(other.divisor, inv_precomputed) if inv_precomputed else other.divisor
                        if sizevars.statically_known_equals(other_div_expanded, divisor_expanded):
                            replacements[atom] = ModularIndexing(
                                other.symbol(), sympy.Integer(1), modulus
                            )
                            break
                    except Exception:
                        continue
                continue
            tree = node.root
            # We need: base // divisor. Look for a node in the same tree
            # whose divisor == divisor * node.divisor.
            # Skip when divisor==1: ModularIndexing(sym, 1, m) = sym % m,
            # which should be handled by split or fold, not by node lookup.
            if divisor == sympy.Integer(1):
                # Exception: `base` may be a FUSED node decomposed in tree_node_mapping
                # (x3 -> x5 + 64*x6); then ModularIndexing(x3, 1, m) drops terms whose coeff
                # divides m — for m==64 folds to x5. Without this the (x3 % 64) term stays a
                # non-linear NPU address (simplify skips divisor==1, second-pass split skips
                # mapped nodes). Gated by fold_fused_mod.
                if ncfg.fold_fused_mod:
                    mapped = tree.tree_node_mapping.get(node.name)
                    if mapped is not None and getattr(mapped, "is_Add", False) and isinstance(modulus, sympy.Integer):
                        non_divisible = []
                        ok = True
                        for term in mapped.as_ordered_terms():
                            coeff, _ = term.as_coeff_Mul()
                            if coeff == sympy.S.One:
                                non_divisible.append(term)
                            elif isinstance(coeff, sympy.Integer):
                                if int(coeff) % int(modulus) != 0:
                                    non_divisible.append(term)
                            else:
                                ok = False
                                break
                        if ok and len(non_divisible) < len(mapped.as_ordered_terms()):
                            if len(non_divisible) == 0:
                                replacements[atom] = sympy.Integer(0)
                            else:
                                remainder = sympy.Add(*non_divisible)
                                # If the surviving remainder is provably < modulus
                                # (e.g. x5 with range 64 <= modulus 64), the mod is
                                # the identity; else keep an explicit ModularIndexing
                                # on the smaller remainder.
                                var_ranges = self.var_ranges()
                                upper = remainder
                                try:
                                    subs = {v: var_ranges[v] - 1 for v in remainder.free_symbols if v in var_ranges}
                                    upper = sympy.expand(remainder.subs(subs)) if subs else remainder
                                except Exception:
                                    upper = None
                                replacements[atom] = remainder if upper is not None and sizevars.statically_known_lt(upper, modulus) else ModularIndexing(remainder, sympy.Integer(1), modulus)  # noqa: B950
                continue
            target_divisor = divisor * node.divisor
            inv_precomputed = sizevars.inv_precomputed_replacements
            target_expanded = sympy_subs(target_divisor, inv_precomputed) if inv_precomputed else target_divisor
            for other in tree.nodes.values():
                if other is node:
                    continue
                try:
                    other_div_expanded = sympy_subs(other.divisor, inv_precomputed) if inv_precomputed else other.divisor
                    if sizevars.statically_known_equals(other_div_expanded, target_expanded):
                        # other = base // divisor (within its length)
                        # So ModularIndexing(base, divisor, modulus) =
                        #    ModularIndexing(other, 1, modulus)
                        replacements[atom] = ModularIndexing(
                            other.symbol(), sympy.Integer(1), modulus
                        )
                        break
                except Exception:
                    continue

        for atom in index.atoms(FloorDiv):
            base, divisor = atom.args
            if not isinstance(base, sympy.Symbol):
                # Handle compound base: FloorDiv(c0*s0 + c1*s1 + ..., d)
                # Extract terms whose coefficients are divisible by d, leave
                # the rest under FloorDiv.
                # E.g. FloorDiv(384*x3 + x2, 64) → 6*x3 + FloorDiv(x2, 64)
                if isinstance(divisor, sympy.Integer) and base.is_Add:
                    terms = base.as_ordered_terms()
                    divisible_terms = []
                    remainder_terms = []
                    for term in terms:
                        coeff, rest = term.as_coeff_Mul()
                        if isinstance(coeff, sympy.Integer) and int(coeff) % int(divisor) == 0:
                            divisible_terms.append(sympy.Integer(int(coeff) // int(divisor)) * rest)
                        else:
                            remainder_terms.append(term)
                    if divisible_terms and remainder_terms:
                        extracted = sympy.Add(*divisible_terms)
                        remainder = sympy.Add(*remainder_terms)
                        replacements[atom] = extracted + FloorDiv(remainder, divisor)
                    elif divisible_terms and not remainder_terms:
                        replacements[atom] = sympy.Add(*divisible_terms)
                # Handle symbolic divisor: FloorDiv(sum_of_terms, D)
                # If one term has coeff == D and the rest have max < D,
                # fold to that variable.
                elif not isinstance(divisor, sympy.Integer) and base.is_Add:
                    var_ranges = self.var_ranges()
                    inv_precomputed = sizevars.inv_precomputed_replacements
                    divisor_expanded = sympy_subs(divisor, inv_precomputed) if inv_precomputed else divisor
                    terms = base.as_ordered_terms()
                    for i, term in enumerate(terms):
                        iter_vars_in_term = [v for v in term.free_symbols if v in var_ranges]
                        if len(iter_vars_in_term) != 1:
                            continue
                        var = iter_vars_in_term[0]
                        full_coeff = sympy.cancel(term / var)
                        coeff_expanded = sympy_subs(full_coeff, inv_precomputed) if inv_precomputed else full_coeff
                        try:
                            if not sizevars.statically_known_equals(coeff_expanded, divisor_expanded):
                                continue
                        except Exception:
                            continue
                        remainder_terms = terms[:i] + terms[i + 1:]
                        if not remainder_terms:
                            replacements[atom] = var
                            break
                        remainder = sympy.Add(*remainder_terms)
                        subs = {}
                        ok = True
                        for v in remainder.free_symbols:
                            if v in var_ranges:
                                subs[v] = var_ranges[v] - 1
                            else:
                                ok = False
                                break
                        if not ok:
                            continue
                        try:
                            upper_remainder = sympy.expand(remainder.subs(subs))
                            upper_expanded = sympy_subs(upper_remainder, inv_precomputed) if inv_precomputed else upper_remainder
                            if not sizevars.statically_known_lt(upper_expanded, divisor_expanded):
                                continue
                        except Exception:
                            continue
                        replacements[atom] = var
                        break
                continue
            node = self.range_tree_nodes.get(base)
            if node is None:
                # base might be a tree's index_sym (e.g. xindex)
                tree = None
                for t in self.range_trees:
                    if t.index_sym() == base:
                        tree = t
                        break
                if tree is None or tree.is_reduction:
                    continue
                inv_precomputed = sizevars.inv_precomputed_replacements
                divisor_expanded = sympy_subs(divisor, inv_precomputed) if inv_precomputed else divisor
                for other in tree.nodes.values():
                    try:
                        other_div_expanded = sympy_subs(other.divisor, inv_precomputed) if inv_precomputed else other.divisor
                        if sizevars.statically_known_equals(other_div_expanded, divisor_expanded):
                            replacements[atom] = other.symbol()
                            break
                    except Exception:
                        continue
                continue
            tree = node.root
            target_divisor = divisor * node.divisor
            inv_precomputed = sizevars.inv_precomputed_replacements
            target_expanded = sympy_subs(target_divisor, inv_precomputed) if inv_precomputed else target_divisor
            for other in tree.nodes.values():
                if other is node:
                    continue
                try:
                    other_div_expanded = sympy_subs(other.divisor, inv_precomputed) if inv_precomputed else other.divisor
                    if sizevars.statically_known_equals(other_div_expanded, target_expanded):
                        replacements[atom] = other.symbol()
                        break
                except Exception:
                    continue

        result = sympy_subs(index, replacements) if replacements else index

        # Second pass: split remaining FloorDiv(sym, c) / ModularIndexing(sym, 1, c)
        # by creating new sub-nodes in the tree (same logic as _maybe_split_fused_axes).
        split_subs: Dict[sympy.Expr, sympy.Expr] = {}
        split_candidates: Dict[sympy.Symbol, int] = {}
        for atom in result.atoms(FloorDiv):
            sym, c = atom.args
            if isinstance(sym, sympy.Symbol) and isinstance(c, sympy.Integer) and c > 1:
                split_candidates.setdefault(sym, int(c))
        for atom in result.atoms(ModularIndexing):
            base, divisor, modulus = atom.args
            if (
                isinstance(base, sympy.Symbol)
                and isinstance(divisor, sympy.Integer) and int(divisor) == 1
                and isinstance(modulus, sympy.Integer) and modulus > 1
            ):
                split_candidates.setdefault(base, int(modulus))

        for sym, c in split_candidates.items():
            if sym in split_subs:
                continue
            parent = self.range_tree_nodes.get(sym)
            if parent is None or parent.root.is_reduction:
                continue
            if parent.name in parent.root.tree_node_mapping:
                continue
            length = parent.length
            if not sizevars.statically_known_multiple_of(length, c):
                continue
            try:
                outer_len = length // c if isinstance(length, (int, sympy.Integer)) else FloorDiv(length, sympy.Integer(c))
            except Exception:
                continue
            if isinstance(outer_len, sympy.Integer) and int(outer_len) <= 1:
                continue
            tree = parent.root
            inner_entry = tree.lookup(parent.divisor, sympy.Integer(c))
            outer_entry = tree.lookup(parent.divisor * c, outer_len)
            outer_sym = outer_entry.symbol()
            inner_sym = inner_entry.symbol()
            tree.tree_node_mapping[parent.name] = outer_sym * c + inner_sym
            if hasattr(tree, 'var_tensor_dims'):
                tree.var_tensor_dims.pop(parent.name, None)
                next_dim = max(tree.var_tensor_dims.values(), default=-1) + 1
                tree.var_tensor_dims[outer_entry.name] = next_dim
                tree.var_tensor_dims[inner_entry.name] = next_dim + 1
            c_sym = sympy.Integer(c)
            split_subs[FloorDiv(sym, c_sym)] = outer_sym
            split_subs[ModularIndexing(sym, sympy.Integer(1), c_sym)] = inner_sym
            split_subs[sym] = outer_sym * c + inner_sym
            self._axis_split_subs[FloorDiv(sym, c_sym)] = outer_sym
            self._axis_split_subs[ModularIndexing(sym, sympy.Integer(1), c_sym)] = inner_sym
            self._axis_split_subs[sym] = outer_sym * c + inner_sym

        if split_subs:
            result = sympy_subs(result, split_subs)

        # Final simplification
        try:
            var_ranges = self.var_ranges()
            return sizevars.simplify_with_ranges(result, var_ranges)
        except Exception:
            return result

    def _fold_dualview_reduction_index(self, index: sympy.Expr) -> sympy.Expr:
        """Linearize a dual-view reduction sub-axis reconstruction in an address.

        A reduction range-tree may view its inner flat block two ways: as a flat
        node ``r0_1 = r0_index`` AND as a contiguous sub-axis chain
        ``r0_3 = r0_index % ks1``, ``r0_4 = (r0_index // ks1) % ks1`` that tiles
        the SAME block. Loads that index via the chain carry the reconstruction
        ``r0_3 + ks1*r0_4`` in their address. That sum is algebraically the
        linear inner index ``r0_1`` (since ``r0_index < ks1^2`` makes the outer
        ``% ks1`` an identity), but written with the chain symbols bishengir
        cannot see it as contiguous and degrades the load to a scalar gather.

        Fold the chain reconstruction back to the inner node symbol in the sympy
        index — order-independent (the chain terms may be interspersed with other
        axes, e.g. ``r0_3 + ks0*x0 + ks1*r0_4 + ...``), running before the address
        is rendered. Only fires for a reduction tree whose aliased nodes form a
        complete divisor chain tiling exactly the inner block; genuine
        independent reduction axes (span exceeds the inner block) never match.
        Gated by NPU_FOLD_DUALVIEW_RNODE (default on); mirrors the x-tree
        treatment in _fold_redundant_range_tree_decomposition.
        """
        if not ncfg.fold_dualview_rnode:
            return index
        if not getattr(self, "inside_reduction", False):
            return index
        sizevars = V.graph.sizevars
        free_syms = index.free_symbols
        # Reduction range symbols carry sympy assumptions (integer/nonnegative),
        # so a freshly built sympy.Symbol(name) is a DIFFERENT object that never
        # compares equal / hashes into free_syms. Match by NAME and reuse the
        # actual symbol object from the index so the algebraic fold cancels.
        free_by_name = {s.name: s for s in free_syms}

        def _hint(e):
            return int(sizevars.optimization_hint(e))

        for tree in self.range_trees:
            if not tree.is_reduction:
                continue
            nodes = list(tree.nodes.values())
            if len(nodes) < 3:
                # Need an inner flat node + at least a 2-node alias chain.
                continue

            nodes_sorted = sorted(nodes, key=lambda n: _hint(n.divisor))
            # Inner flat node = divisor-1 node with the LARGEST length (the flat
            # view of the whole inner block). A naive min-divisor pick is
            # ambiguous when the alias chain's low node ALSO has divisor 1.
            div1 = [n for n in nodes_sorted
                    if isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1]
            if not div1:
                continue
            inner = max(div1, key=lambda n: _hint(n.length))
            inner_span = _hint(inner.length)

            # Candidate alias nodes: present in the index (matched by NAME),
            # contained in the inner block (divisor*length <= inner_span),
            # excluding the inner node.
            candidates = [
                n for n in nodes_sorted
                if n is not inner
                and n.name in free_by_name
                and _hint(n.divisor) * _hint(n.length) <= inner_span
            ]
            if len(candidates) < 2:
                continue

            # The candidates must form a contiguous divisor chain tiling exactly
            # the inner block: divisors 1, L0, L0*L1, ... and product == inner.
            chain = sorted(candidates, key=lambda n: _hint(n.divisor))
            if not (isinstance(chain[0].divisor, (int, sympy.Integer))
                    and int(chain[0].divisor) == 1):
                continue
            expected = sympy.Integer(1)
            chain_ok = True
            for o in chain:
                if not sizevars.statically_known_equals(o.divisor, expected) and _hint(o.divisor) != _hint(expected):
                    chain_ok = False
                    break
                expected = o.divisor * o.length
            if not chain_ok:
                continue
            if not sizevars.statically_known_equals(expected, inner.length) and _hint(expected) != inner_span:
                continue

            # Reconstruction Σ alias_i * divisor_i == inner flat index. Build the
            # term from the index's OWN symbol object (assumptions intact) and the
            # node's stride/divisor as it appears in the address. The divisor may
            # itself be symbolic (e.g. the dynamic width s82), so multiply by the
            # node.divisor expression rather than its hint.
            terms = []
            for o in chain:
                sym = free_by_name[o.name]
                if isinstance(o.divisor, (int, sympy.Integer)) and int(o.divisor) == 1:
                    terms.append(sym)
                else:
                    terms.append(sym * o.divisor)
            chain_flat = sympy.Add(*terms)
            # If the flat alias is not already present in the address, reuse the
            # symbol owned by the range-tree entry.  Constructing a plain
            # ``sympy.Symbol(inner.name)`` here drops the integer/nonnegative
            # assumptions carried by iteration symbols.  The result prints with
            # the same name but does not compare equal to the registered key in
            # ``range_tree_nodes``, so Triton later reports an unregistered range
            # symbol while inferring the load's block shape.
            inner_sym = free_by_name.get(inner.name, inner.symbol())

            # Order-independent additive fold: index - chain_flat + inner_sym.
            # Only commit if it actually removes the chain symbols (i.e. the full
            # reconstruction was present), so partial matches are left alone.
            folded = sympy.expand(index - chain_flat + inner_sym)
            chain_names = {o.name for o in chain}
            residual = {s for s in folded.free_symbols if s.name in chain_names}
            if residual:
                continue  # reconstruction not fully present in this index
            index = folded
            free_syms = index.free_symbols
            free_by_name = {s.name: s for s in free_syms}

        return index

    def _guarded_int_value(self, expr: sympy.Expr) -> Optional[sympy.Integer]:
        """Return the concrete integer ``expr`` is *provably* equal to under the
        graph's existing guards, else None.

        Motivation: a dynamic->static reshape (e.g. ``[4, 8, s0, s1]`` viewed as
        ``[4, 8, 1280]``) guards ``Eq(32*s0*s1, 40960)``, so ``s0*s1 == 1280``
        holds. But that guard is *nonlinear*, so ``statically_known_lt`` cannot
        use it: value-range analysis on ``s0*s1`` only yields ``[4, oo)`` and the
        bound check fails, leaving a symbolic ``% (s0*s1)`` on the address.

        ``statically_known_equals``, in contrast, does discharge the nonlinear
        guard. So we propose the hint as a *candidate* and then demand a static
        proof of equality — the hint alone is never trusted. An unguarded
        symbolic size fails the proof and is left alone.
        """
        sizevars = V.graph.sizevars
        if isinstance(expr, sympy.Integer):
            return expr
        inv_precomputed = sizevars.inv_precomputed_replacements
        expanded = sympy_subs(expr, inv_precomputed) if inv_precomputed else expr
        try:
            candidate = expanded.xreplace(sizevars.backed_var_to_val)
        except Exception:
            return None
        if not isinstance(candidate, (sympy.Integer, int)) or isinstance(candidate, bool):
            return None
        candidate = sympy.Integer(int(candidate))
        try:
            if sizevars.statically_known_equals(expanded, candidate):
                return candidate
        except Exception:
            return None
        return None

    def _fold_trivial_modular_indexing(self, index: sympy.Expr) -> sympy.Expr:
        """Drop ``ModularIndexing(base, 1, modulus)`` when the substitution
        ``v -> upper(v) - 1`` for every iteration var in ``base`` produces a
        value strictly less than ``modulus`` — i.e. the wrap is statically a
        no-op even when symbolic shapes (e.g. ``s0``) defeat upstream
        ``simplify_with_ranges`` axioms. Each var range is treated as
        non-negative, which matches how Inductor names iteration vars.

        Also folds ``FloorDiv(base, divisor)`` to 0 when the max value of
        ``base`` is strictly less than ``divisor``.

        A symbolic modulus/divisor that the guards already pin to a constant
        (see ``_guarded_int_value``) is resolved to that constant first, so a
        dynamic->static reshape copy folds too instead of emitting a runtime
        ``% ks0`` that defeats vectorization on NPU.
        """
        if not isinstance(index, sympy.Basic):
            return index
        if not index.has(ModularIndexing) and not index.has(FloorDiv):
            return index
        var_ranges = self.var_ranges()
        if not var_ranges:
            return index
        sizevars = V.graph.sizevars
        replacements: Dict[sympy.Expr, sympy.Expr] = {}
        for atom in index.atoms(ModularIndexing):
            base, divisor, modulus = atom.args
            if divisor != 1:
                continue
            subs = {}
            ok = True
            for v in base.free_symbols:
                if v not in var_ranges:
                    ok = False
                    break
                subs[v] = var_ranges[v] - 1
            if not ok:
                continue
            try:
                upper = sympy.expand(base.subs(subs))
            except Exception:
                continue
            try:
                if sizevars.statically_known_lt(upper, modulus):
                    replacements[atom] = base
                    continue
            except Exception:
                pass
            # Symbolic modulus that the guards pin to a constant (dynamic->static
            # reshape): retry the bound check against that constant.
            if not isinstance(modulus, sympy.Integer):
                const_modulus = self._guarded_int_value(modulus)
                if const_modulus is None:
                    continue
                try:
                    if sizevars.statically_known_lt(upper, const_modulus):
                        replacements[atom] = base
                except Exception:
                    continue
        for atom in index.atoms(FloorDiv):
            base, divisor = atom.args
            if not isinstance(divisor, sympy.Integer):
                const_divisor = self._guarded_int_value(divisor)
                if const_divisor is None:
                    continue
                divisor = const_divisor
            if divisor <= 1:
                continue
            subs = {}
            ok = True
            for v in base.free_symbols:
                if v not in var_ranges:
                    ok = False
                    break
                subs[v] = var_ranges[v] - 1
            if not ok:
                continue
            try:
                upper = sympy.expand(base.subs(subs))
            except Exception:
                continue
            try:
                if sizevars.statically_known_lt(upper, divisor):
                    replacements[atom] = sympy.Integer(0)
            except Exception:
                continue
        if not replacements:
            return index
        return sympy_subs(index, replacements)

    # Bound for the split fixpoint: a 131072-flat axis needs <=4 rounds
    # (1024 -> 256 -> 16 -> 2); 6 leaves headroom without risking livelock.
    _SPLIT_FIXPOINT_MAX_ROUNDS = 6

    def _maybe_split_fused_axes(self, index: sympy.Expr) -> sympy.Expr:
        """Iterate ``_split_fused_axes_round`` to a fixpoint.

        One round splits each detected fused axis once, but a split can expose
        NEW fused symbols inside residual ModularIndexing/FloorDiv bases —
        e.g. a 131072-flat axis splits at c=1024 into batch-outer plus a
        1024-fused inner whose digits are still embedded as
        ``ModularIndexing(inner, 1, 256)``. Stopping after one round leaves
        those residues un-folded: the base keeps a fused node, ranges cannot
        collapse the mod, and a wrong address formula reaches the printed
        kernel (kernel-17 pass-3 miscompile: ``Mod(4*x0 + x1, 4, 16)`` with
        x1 a 512-fused node survived to output). Iterate until the index stops
        changing (bounded) so it converges to a pure affine expression of
        leaf axes.
        """
        prev = None
        for _ in range(self._SPLIT_FIXPOINT_MAX_ROUNDS):
            new_index = self._split_fused_axes_round(index)
            if new_index in (index, prev):
                break
            prev, index = index, new_index
        return index

    def _split_fused_axes_round(self, index: sympy.Expr) -> sympy.Expr:
        """Split a fused iteration axis into outer/inner sub-axes when an index
        accesses it via FloorDiv(x, c) or ModularIndexing(x, 1, c).

        Linearize-mode codegen otherwise emits `tl.load(... + (x // c) ... + (x % c))`,
        which the NPU backend lowers to scalar / indirect addressing. Splitting the
        node lets the index become a pure linear expression of independent axes.

        We trigger on the union of the two forms (rather than the intersection)
        because a single fused axis can show up in separate index expressions —
        e.g. select_scatter backward emits `x0 % c` in the load index and
        `x0 // c` in a separate `index_expr` for the equality predicate. Seeing
        either form is enough evidence that `x` is a flattened (inner * c +
        outer * 1)-style axis; once we register both substitutions in
        ``_axis_split_subs`` the other index that comes through later will be
        rewritten too.
        """
        if self._axis_split_subs:
            index = sympy_subs(index, self._axis_split_subs)

        candidates: Dict[sympy.Symbol, sympy.Expr] = {}
        for atom in index.atoms(FloorDiv):
            sym, c = atom.args
            if not isinstance(sym, sympy.Symbol):
                continue
            if isinstance(c, sympy.Integer) and c > 1:
                candidates.setdefault(sym, sympy.Integer(c))
            elif not c.is_number and c.is_positive:
                # Symbolic split factor (e.g. FloorDiv(y0, s98) on a fused axis
                # of length 2*s98). Splitting still produces a pure-affine index
                # provided c divides the axis length, which is checked below.
                candidates.setdefault(sym, c)
        for atom in index.atoms(ModularIndexing):
            base, divisor, modulus = atom.args
            if not (
                isinstance(base, sympy.Symbol)
                and isinstance(divisor, sympy.Integer) and int(divisor) == 1
            ):
                continue
            if isinstance(modulus, sympy.Integer) and modulus > 1:
                candidates.setdefault(base, sympy.Integer(modulus))
            elif not modulus.is_number and modulus.is_positive:
                # Symbolic modulus, e.g. ModularIndexing(y0, 1, s98): fused axis y0
                # (length 2*s98) carries an expand/broadcast sub-axis. Split y0 ->
                # outer(=2)*s98 + inner(=s98) so y0 % s98 folds to `inner` and the index
                # becomes affine (matches the un-merged separate-axis layout).
                candidates.setdefault(base, modulus)

        if not candidates:
            return index

        sizevars = V.graph.sizevars
        seen_syms = set()
        new_subs = {}
        for sym, c in sorted(candidates.items(), key=lambda p: (str(p[0]), str(p[1]))):
            if sym in seen_syms:
                continue
            parent = self.range_tree_nodes.get(sym)
            if parent is None:
                continue
            # Reduction axes are normally left unsplit (r-loop drives tiling). But a
            # fused reduction axis carrying a ModularIndexing (expand/broadcast read, e.g.
            # sum over p1=[0,s27*s33) with `p1 % s27`) leaves a non-linear `r % c` the NPU
            # lowers to a scalar gather. Split p1 into inner(c)/outer to fold `p1 % c` to
            # the inner axis → affine load. Gated; historical path unaffected when off.
            if parent.root.is_reduction and not ncfg.split_reduction_modulo:
                continue

            tree = parent.root

            # Root-modulo redirect: when `sym` is the fused ROOT the modulo arrives as
            # ModularIndexing(root, 1, c) though the tile is driven by the stride-1 LEAF
            # (AFN+ BN: root x2 = x0 + 58500*x1, gather x2 % 1500); splitting the root mints
            # colliding axes. Since every leaf divisor is a multiple of c, root % c == leaf
            # % c; redirect the split onto the leaf and fold root's modulo onto it. Gated.
            split_sym = sym
            split_node = parent
            root_mod_redirect = None  # (root_sym, inner) to also fold root % c
            _redirect_on = ncfg.split_root_modulo
            if (
                _redirect_on
                and isinstance(parent.divisor, (int, sympy.Integer)) and int(parent.divisor) == 1
                and isinstance(c, sympy.Integer)
                and isinstance(parent.length, (int, sympy.Integer))
            ):
                leaf = None
                for n in tree.nodes.values():
                    if n is parent or n.name in tree.tree_node_mapping:
                        continue
                    if not (isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1):
                        continue
                    if not isinstance(n.length, (int, sympy.Integer)):
                        continue
                    if int(n.length) >= int(parent.length) or int(n.length) <= int(c):
                        continue
                    if int(n.length) % int(c) != 0:
                        continue
                    # Every remaining leaf's stride must be a multiple of c so
                    # that root % c == leaf % c (the dropped terms vanish mod c).
                    others_ok = True
                    for m in tree.nodes.values():
                        if m is parent or m is n or m.name in tree.tree_node_mapping:
                            continue
                        if not (isinstance(m.divisor, (int, sympy.Integer))
                                and int(m.divisor) % int(c) == 0):
                            others_ok = False
                            break
                    if others_ok and (leaf is None or int(n.length) < int(leaf.length)):
                        leaf = n
                if leaf is not None:
                    split_sym = leaf.symbol()
                    split_node = leaf
                    root_mod_redirect = sym

            if split_sym in seen_syms:
                continue
            if split_node.name in tree.tree_node_mapping:
                continue
            length = split_node.length
            if not sizevars.statically_known_multiple_of(length, c):
                continue
            try:
                if isinstance(length, (int, sympy.Integer)) and isinstance(c, sympy.Integer):
                    outer_len = length // c
                else:
                    # c divides length exactly (guarded above); cancel to get a
                    # clean factor rather than an unevaluated FloorDiv residue.
                    outer_len = sympy.cancel(sympy.sympify(length) / sympy.sympify(c))
            except Exception:
                continue
            if isinstance(outer_len, sympy.Integer) and int(outer_len) <= 1:
                continue

            inner_entry = tree.lookup(split_node.divisor, c)
            outer_entry = tree.lookup(split_node.divisor * c, outer_len)
            outer_sym = outer_entry.symbol()
            inner_sym = inner_entry.symbol()

            tree.tree_node_mapping[split_node.name] = outer_sym * c + inner_sym

            if hasattr(tree, 'var_tensor_dims'):
                tree.var_tensor_dims.pop(split_node.name, None)
                next_dim = max(tree.var_tensor_dims.values(), default=-1) + 1
                tree.var_tensor_dims[outer_entry.name] = next_dim
                tree.var_tensor_dims[inner_entry.name] = next_dim + 1

            new_subs[FloorDiv(split_sym, c)] = outer_sym
            new_subs[ModularIndexing(split_sym, sympy.Integer(1), c)] = inner_sym
            new_subs[split_sym] = outer_sym * c + inner_sym
            seen_syms.add(split_sym)

            if parent.root.is_reduction:
                # A split reduction axis becomes an inner/outer nested loop, but the flat
                # parent stays live in loads emitted BEFORE the split (`768*r0_1`, no
                # FloorDiv/Mod → never picked up _axis_split_subs). Record its recon (flat =
                # inner + c*outer) so codegen_body rewrites `r0_1 = r0_index` → `r0_2 +
                # ks0*r0_3`. Keep it on the range-tree as structured SymPy IR;
                # the reduction-pass binding below decides where it is emitted.
                aliases = getattr(tree, "_npu_reduction_index_alias_exprs", None)
                if aliases is None:
                    aliases = {}
                    tree._npu_reduction_index_alias_exprs = aliases
                recon = inner_sym + outer_sym * c
                aliases[split_node.name] = recon

            if root_mod_redirect is not None:
                # root % c == leaf % c == inner sub-axis (dropped strides ≡ 0 mod c).
                new_subs[ModularIndexing(root_mod_redirect, sympy.Integer(1), c)] = inner_sym
                seen_syms.add(root_mod_redirect)

        if not new_subs:
            return index

        self._axis_split_subs.update(new_subs)
        index = sympy_subs(index, new_subs)
        # Re-run range-based simplification so that ``(outer*c + inner) % c``
        # collapses to ``inner`` and ``(outer*c + inner) // c`` to ``outer``
        # using the new sub-axes' var_ranges.
        try:
            index = sizevars.simplify_with_ranges(index, self.var_ranges())
        except Exception:
            pass
        return index

    def _maybe_split_strided_axis(self, index: sympy.Expr) -> sympy.Expr:
        """Split a collapsed pointwise axis carrying a strided (coeff>1) load.

        When a pointwise op's iteration domain fully collapses to a single flat
        x-axis (all input/output strides are concrete and uniformly proportional,
        e.g. ``out[...,1::2]`` over a contiguous buffer folds ``128*x1 + 2*x0``
        into ``2*x0``), the resulting kernel does ONE wide stride-``coeff`` gather
        over the whole axis inside a single XBLOCK loop tile. The NPU backend
        cannot vectorise a wide strided gather — it lowers to scalar/indirect
        addressing and runs ~7x slower than necessary (measured: 681us vs 100us
        on the qkv-rmsnorm-rope odd-lane slice, S=1024).

        The dynamic-shape variant of the same graph never collapses, because a
        symbolic reshape divisor keeps the strides non-proportional, so it keeps
        the strided gather bounded to a small inner axis and parallelises the
        rest across cores. This method reproduces that shape for static shapes:
        when the (single, unsplit) free x-leaf appears in ``index`` with a
        constant coefficient > 1, split it into ``outer*INNER + inner`` so the
        stride-``coeff`` access is confined to the INNER-wide innermost axis and
        the OUTER axis tiles across the 40 cores. INNER is the largest power-of-two
        divisor of the axis length that is <= 64 (matches the dynamic kernel's
        inner-tile width and stays within UB on bf16/fp32 tiles).

        Numerically a pure reindex (identity on the iteration domain) — only the
        loop nest shape changes. Gated by NPU_SPLIT_STRIDED_POINTWISE (default ON).
        """
        if not ncfg.split_strided_pointwise:
            return index
        # Pure pointwise only: a reduction kernel's tiling is shaped by the
        # r-axis, and splitting the x-axis there is handled elsewhere.
        if getattr(self, "inside_reduction", False):
            return index

        if self._axis_split_subs:
            index = sympy_subs(index, self._axis_split_subs)

        sizevars = V.graph.sizevars

        # Identify the free (non-reduction) x-leaf nodes that are NOT already
        # split. The collapse case we target has exactly one such leaf spanning
        # the whole xnumel; if there are already >= 2 axes the kernel is already
        # multi-axis and the strided gather is already bounded.
        free_leaves = []
        for sym in index.free_symbols:
            node = self.range_tree_nodes.get(sym)
            if node is None or node.root.is_reduction:
                continue
            if node.name in node.root.tree_node_mapping:
                continue
            free_leaves.append((sym, node))
        if len(free_leaves) != 1:
            return index

        sym, parent = free_leaves[0]

        # The load that motivates the split: index must be affine in ``sym`` with
        # an integer coefficient > 1. (A contiguous store has coeff 1 and won't
        # trigger; once the split is registered the store is rewritten via subs.)
        try:
            coeff = index.coeff(sym, 1)
        except Exception:
            return index
        if not (isinstance(coeff, (int, sympy.Integer)) and int(coeff) > 1):
            return index
        # Affine check: removing the linear term must leave sym out of the index.
        if (index - coeff * sym).has(sym):
            return index

        length = parent.length
        # Pick INNER = largest power-of-two divisor of length that is <= 64 and
        # leaves outer length > 1 (so the split is meaningful).
        inner = None
        for cand in (64, 32, 16, 8):
            if not sizevars.statically_known_multiple_of(length, cand):
                continue
            try:
                outer_len = (
                    length // cand
                    if isinstance(length, (int, sympy.Integer))
                    else sympy.cancel(sympy.sympify(length) / cand)
                )
            except Exception:
                continue
            if isinstance(outer_len, sympy.Integer) and int(outer_len) <= 1:
                continue
            inner = cand
            break
        if inner is None:
            return index

        c = sympy.Integer(inner)
        outer_len = (
            length // inner
            if isinstance(length, (int, sympy.Integer))
            else sympy.cancel(sympy.sympify(length) / c)
        )

        tree = parent.root
        inner_entry = tree.lookup(parent.divisor, c)
        outer_entry = tree.lookup(parent.divisor * c, outer_len)
        outer_sym = outer_entry.symbol()
        inner_sym = inner_entry.symbol()

        tree.tree_node_mapping[parent.name] = outer_sym * c + inner_sym

        if hasattr(tree, 'var_tensor_dims'):
            tree.var_tensor_dims.pop(parent.name, None)
            next_dim = max(tree.var_tensor_dims.values(), default=-1) + 1
            # OUTER tiles across cores (outermost dim), INNER stays innermost so
            # the contiguous store keeps unit stride on the last dim.
            tree.var_tensor_dims[outer_entry.name] = next_dim
            tree.var_tensor_dims[inner_entry.name] = next_dim + 1

        new_subs = {
            FloorDiv(sym, c): outer_sym,
            ModularIndexing(sym, sympy.Integer(1), c): inner_sym,
            sym: outer_sym * c + inner_sym,
        }
        self._axis_split_subs.update(new_subs)
        index = sympy_subs(index, new_subs)
        try:
            index = sizevars.simplify_with_ranges(index, self.var_ranges())
        except Exception:
            pass
        return index

    def initialize_range_tree(self, pid_cache):
        """Override to add tree_node_mapping for linearize mode."""
        super().initialize_range_tree(pid_cache)
        if self._npu_linearize:
            for tree in self.range_trees:
                if not hasattr(tree, 'tree_node_mapping'):
                    tree.tree_node_mapping = {}

    def gen_triton_ext_imports(self):
        imports = IndentedBuffer()
        # Keep the generated kernels on the repository-wide NPU decorator name.
        # Combo kernels and the reduction/pointwise/rsplit templates all resolve
        # through this single import; do not add a ``triton_heuristics`` alias
        # (upstream tests pin both the presence of ``@npu_triton_heuristics.``
        # and the absence of a bare ``@triton_heuristics.`` here).
        imports.splice(
            """
            from torch_npu._inductor.triton_experimental import npu_triton_heuristics
            from torch_npu._inductor.triton_experimental import npu_triton_helpers
            from torch._inductor.runtime import triton_helpers as upstream_triton_helpers
            from torch_npu._inductor.triton_experimental import npu_triton_helpers as triton_helpers
            from torch_npu._inductor.triton_experimental.npu_triton_helpers import libdevice, math as tl_math
            """
        )
        # Register-level slice op used by the stride-k select-lane load rewrite
        # (_maybe_extract_slice_lane_load). Only imported when the feature is on
        # so the vast majority of kernels keep their import block unchanged.
        if ncfg.select_extract_slice:
            imports.splice(
                """
                from triton.language.extra.cann.extension import extract_slice
                """
            )
        # A5 CANN register gather (embedding __builtin_index_select). The
        # ``extension`` module alias backs ops.index_select's codegen. Imported
        # only when the feature is enabled AND we are on A5 (the ops only lower
        # there), so non-A5 kernels keep their import block unchanged.
        if ncfg.cann_index_select and device_props.is_a5():
            imports.splice(
                """
                import triton.language.extra.cann.extension as extension
                """
            )
        return imports.getvalue()

    def triton_tensor_ndim(self):
        if self._npu_linearize and getattr(self, '_linearize_applied', False):
            ndim = 0
            for tree in self.range_trees:
                if getattr(tree, "tensor_dim", 0) is not None:
                    if not tree.is_reduction:
                        _scalar_odo = getattr(tree, '_npu_scalar_odometer', None) or set()
                        count = 0
                        for node in tree.nodes.values():
                            if (node.name not in getattr(tree, 'tree_node_mapping', {})
                                    and node.name not in _scalar_odo):
                                count += 1
                        ndim += count if count else 1
                    else:
                        # Promoted reduction trees occupy one slot PER surviving
                        # free sub-node (real-block multi-tile), mirroring the
                        # x-tree count above; non-promoted r-trees keep 1 slot.
                        promoted = getattr(self, "_npu_rtree_promoted", {}) or {}
                        slots = promoted.get(tree.prefix)
                        ndim += len(slots) if slots else 1
            return ndim
        return sum(
            int(getattr(tree, "tensor_dim", 0) is not None)
            for tree in self.range_trees
        )

    def dense_size_str(self):
        if self._npu_linearize:
            ndim = self.triton_tensor_ndim()
            if ndim == 0:
                return "[]"
            sizes = ["1"] * ndim
            for tree in self.range_trees:
                if tree.tensor_dim is None:
                    continue
                if not tree.is_reduction or self.inside_reduction:
                    sizes[tree.tensor_dim] = f"{tree.prefix.upper()}BLOCK"
            return f"[{', '.join(sizes)}]"
        sizes = self.dense_size_list()
        return f"[{', '.join(sizes)}]"

    def reduction_resize(self, value):
        if self._npu_linearize:
            if not self.no_x_dim and self.inside_reduction:
                ndims = self.triton_tensor_ndim()
                if ndims <= 1:
                    return f"triton_helpers.promote_to_tensor({value})"
                # Only deviate from the historical "None at last slot" layout
                # when the pre-body hook _npu_repermute_tensor_dims actually
                # moved the R-tree off the last slot. Touching this path for
                # un-permuted kernels has caused subtle slot mismatches in
                # multi-axis R-tree cases.
                if getattr(self, "_npu_tile_permuted", False):
                    r_slots = {
                        t.tensor_dim
                        for t in self.range_trees
                        if t.is_reduction and t.tensor_dim is not None
                    }
                    sizes = ["None" if i in r_slots else ":" for i in range(ndims)]
                else:
                    sizes = [":"] * (ndims - 1) + ["None"]
                return f"{value}[{', '.join(sizes)}]"
            return value
        ndims = self.triton_tensor_ndim()
        if ndims == 1:
            return f"triton_helpers.promote_to_tensor({value})"
        sizes = [":"] * ndims
        sizes[-1] = "None"
        return f"{value}[{', '.join(sizes)}]"

    def reduction_resize_and_shape(self, value, shape):
        # 2.9.0 split reduction_resize() into reduction_resize_and_shape() (slices the
        # result AND reports post-reduction shape to CSE). sum/min/max/prod now route HERE
        # (only argmax/argmin hit reduction_resize), so our permuted override no longer
        # covers sum → upstream emits "[:, None]", broadcasting the OUTER store to [XBLOCK,
        # XBLOCK] (~100x). Mirror the permuted-slot logic, deviating ONLY in permuted-linearize.
        if (
            self._npu_linearize
            and not self.no_x_dim
            and self.inside_reduction
            and getattr(self, "_npu_tile_permuted", False)
        ):
            ndims = self.triton_tensor_ndim()
            if ndims > 1:
                r_slots = {
                    t.tensor_dim
                    for t in self.range_trees
                    if t.is_reduction and t.tensor_dim is not None
                }
                if r_slots:
                    sizes = ["None" if i in r_slots else ":" for i in range(ndims)]
                    new_value = f"{value}[{', '.join(sizes)}]"
                    new_shape = tuple(
                        1 if i in r_slots else (shape[i] if i < len(shape) else 1)
                        for i in range(ndims)
                    ) if shape is not None else None
                    return new_value, new_shape
        return super().reduction_resize_and_shape(value, shape)

    def _combine_contiguous_dims(self, index, tree):
        # In linearize mode each x-tree dim is a separate node (x0, x1, …) with its own
        # arange slice and mask. Upstream _combine_contiguous_dims() merges [x0(100),
        # x1(4)] into one flat x2(400), which has no per-node shape and breaks the
        # broadcast. Disable entirely in linearize mode.
        if self._npu_linearize:
            return index
        return super()._combine_contiguous_dims(index, tree)

    def indexing(self, index, *, copy_shape=None, dense_indexing=False,
                 override_mask=None, block_ptr=False,
                 tma_compatibility_checker=None, mask_constant_index=False,
                 **kwargs):
        effective_block_ptr = block_ptr
        if getattr(self, "npu_rsplit_partial", False):
            effective_block_ptr = False
            tma_compatibility_checker = None
        # Forward unknown kwargs verbatim: upstream keeps adding keyword-only
        # parameters here (2.15 added allow_reduction_invariant_indexing).
        result = super().indexing(
            index, copy_shape=copy_shape, dense_indexing=dense_indexing,
            override_mask=override_mask, block_ptr=effective_block_ptr,
            tma_compatibility_checker=tma_compatibility_checker,
            mask_constant_index=mask_constant_index,
            **kwargs,
        )
        # Capture the prepared expression before tail rewrites. Broadcast or
        # masked-load indices no longer describe the expression actually emitted.
        index_expr_capture = getattr(self, "_npu_index_expr_capture", None)
        if (
            index_expr_capture is not None
            and isinstance(result, IndexingOptions)
            and result.expand_str is None
            and self._load_mask is None
        ):
            index_expr_capture.append(result.index)
        if getattr(self, "_npu_capture_prepared_load_index", False):
            self._npu_prepared_load_index = (
                result.index if isinstance(result, IndexingOptions) else None
            )
            self._npu_prepared_load_options = (
                result if isinstance(result, IndexingOptions) else None
            )
        if not self._npu_linearize:
            return result

        # Linearize mode emits per-node masks (x0mask, x1mask, …) and xmask = their AND,
        # but upstream indexing() always adds coarse "xmask" for any x-symbol. Rebuild
        # mask_vars from result.index.free_symbols: each x-tree symbol emits var.name+"mask"
        # ("x2mask") instead of "xmask"; r-tree symbols keep the prefix mask ("r0_mask").
        # Non-IndexingOptions (BlockPtrOptions) returned unchanged.
        if not isinstance(result, IndexingOptions):
            return result
        if override_mask:
            return result

        # Keep an unmasked scalar load scalar until it meets its consumer, and
        # keep constant-index loads honest 0-d in degenerate kernels (#5020):
        # - Degenerate kernels (all non-reduction trees provably unit via
        #   _npu_numel_is_one, or rank 0) match the constant-override predicate
        #   so pointwise-unit / non-unit-reduction kernels do not emit a
        #   rank-one broadcast that contradicts the 0-d shape record.
        # - Inside a reduction load, unmasked scalar loads stay 0-d so they
        #   splat directly to the consumer's actual tile after linearize.
        # - Other constant indices (including masked loads in non-degenerate
        #   kernels) keep the rank-one "[1]" contract so upstream load() enters
        #   its broadcast-and-where sequence.
        expand_str = result.expand_str
        expand_shape = result.expand_shape
        if is_sympy_integer_like(index) and copy_shape is None:
            if _npu_kernel_is_degenerate(self) or (
                getattr(self, "inside_reduction", False)
                and self._npu_emitting_load
                and not result.mask_vars
                and self._load_mask is None
            ):
                expand_str = ""
                expand_shape = ()
            else:
                expand_str = "[1]"
                expand_shape = (1,)

        # Upstream already rendered a constant index as
        # ``tl.full(<old_expand_str>, <value>, tl.int32)`` before the normalization
        # above ran. When the shape metadata changes, rewrite the rendered text too;
        # otherwise the CSE shape assertion (built from expand_shape) contradicts the
        # rank of the value actually emitted, and every triton config fails to compile.
        normalized_index_str = result.index_str
        if (
            is_sympy_integer_like(index)
            and copy_shape is None
            and not dense_indexing
            and not block_ptr
            and result.expand_str != expand_str
        ):
            old_prefix = f"tl.full({result.expand_str},"
            if normalized_index_str.startswith(old_prefix):
                normalized_index_str = (
                    f"tl.full({expand_str or '[]'},"
                    + normalized_index_str[len(old_prefix) :]
                )

        new_mask_vars = OrderedSet()
        # Pre-compute the inner reduction node per reduction tree. In nested-loop mode
        # only the innermost r-node is vectorized; outer r-nodes are Python scalars
        # (`for r0_2 in range(...)`). `{prefix}mask` covers the inner axis only, so an
        # index depending solely on an outer r-node must NOT carry it (else Triton can't
        # broadcast a [..., 1] address against a [..., R0_BLOCK] mask).
        inner_r_symbol_names = set()
        for tree in self.range_trees:
            if not tree.is_reduction:
                continue
            tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
            free_nodes = [
                n for n in tree.nodes.values()
                if n.name not in tree_node_mapping
            ]
            if len(free_nodes) < 2:
                # No split: all symbols share the single r-mask.
                for n in free_nodes:
                    inner_r_symbol_names.add(n.symbol().name)
                continue

            def _divisor_sort_key(n):
                if isinstance(n.divisor, (int, sympy.Integer)):
                    return int(n.divisor)
                return int(V.graph.sizevars.optimization_hint(n.divisor))

            inner = min(free_nodes, key=_divisor_sort_key)
            inner_sym = inner.symbol()
            inner_r_symbol_names.add(inner_sym.name)
            for fused_name, mapped in tree_node_mapping.items():
                if inner_sym in getattr(mapped, 'free_symbols', ()) or (
                    isinstance(mapped, str) and inner_sym.name in mapped
                ):
                    inner_r_symbol_names.add(fused_name)

        for var in result.index.free_symbols:
            assert isinstance(var, sympy.Symbol)
            if symbol_is_type(var, SymT.TMP):
                cse_var = self.cse.varname_map[var.name]
                new_mask_vars.update(cse_var.mask_vars)
            elif symbol_is_type(var, (SymT.UNBACKED_INT, SymT.SIZE,
                                      SymT.PRECOMPUTED_SIZE, SymT.INDEX,
                                      SymT.FLOAT, SymT.UNBACKED_FLOAT)):
                pass
            else:
                # x/y/z entry symbols (x0, x1, x2, …): use per-node mask
                # r-tree symbols: prefix-level mask (r0_mask, r1_mask, …) —
                # but only when the symbol corresponds to the innermost,
                # vectorized r-node. Outer r-nodes are scalar Python loop
                # vars and don't contribute to the mask.
                prefix_matches = [
                    prefix_str[symt]
                    for symt in TritonSymbols.block_types
                    if symbol_is_type(var, symt)
                ]
                if len(prefix_matches) == 1:
                    pfx = prefix_matches[0]
                    if pfx == 'r' or pfx.startswith('r'):
                        if var.name in inner_r_symbol_names:
                            new_mask_vars.add(f"{pfx}mask")
                    else:
                        new_mask_vars.add(f"{var.name}mask")

        if self._load_mask:
            new_mask_vars.add(self._load_mask)

        self.filter_masks(new_mask_vars)

        # Unmasked constant-index scalar loads stay 0-d so intermediate ops/casts
        # and multi-dim reduction broadcasts never carry a synthetic [1] block
        # rank; masked scalar loads keep "[1]" so upstream load() still enters
        # its append_broadcast + tl.where(mask, ...) branch.
        if (
            getattr(self, "_npu_in_scalar_load", False)
            and is_sympy_integer_like(index)
            and copy_shape is None
            and not new_mask_vars
            and expand_shape == (1,)
            and expand_str == "[1]"
        ):
            expand_str = ""
            expand_shape = ()

        # When _load_mask references axes the pointer index doesn't (constant_pad_nd emits
        # ``tmp = x0 < c`` but a load indexes only x1), tl.load broadcasts the mask and any
        # mask-only axis fails. Forcing the index to dense_size_str() fixes that but turns a
        # contiguous load into a gathered broadcast_to the ascend backend lowers worse. Skip
        # when the mask's axis-masks ⊆ the index's own: load stays linear, OOB safety kept.
        new_index_str = normalized_index_str
        new_expand_str = expand_str
        dense_broadcast_shape = None
        if (
            self._load_mask is not None
            and not is_sympy_integer_like(index)
            and not isinstance(result, BlockPtrOptions)
        ):
            # Axis-masks (xNmask / rN_mask) the index itself contributes, derived
            # from result.index's own free symbols (computed into new_mask_vars
            # above, minus the load_mask we appended).
            index_axis_masks = OrderedSet(
                m for m in new_mask_vars
                if isinstance(m, str) and m != self._load_mask
            )
            # Axis-masks the load_mask predicate depends on.
            mask_axis_masks = OrderedSet(
                m for m in getattr(self._load_mask, "mask_vars", ())
                if isinstance(m, str)
            )
            mask_axes_covered = mask_axis_masks.issubset(index_axis_masks)
            # NPU_SKIP_REDUNDANT_BROADCAST=0 restores the upstream always-broadcast
            # behavior (for A/B: it always re-adds the dense broadcast_to even when
            # the mask axes are already covered by the index).
            skip_redundant = ncfg.skip_redundant_broadcast
            if not (mask_axes_covered and skip_redundant):
                dense = self.dense_size_str()
                if new_expand_str != dense:
                    new_index_str = f"tl.broadcast_to({new_index_str}, {dense})"
                    new_expand_str = dense
                    if all(hasattr(tree, "tensor_dim") for tree in self.range_trees):
                        dense_broadcast_shape = tuple(self.dense_size_list())

        if _masked_index_needs_nonnegative_clamp(result, self):
            new_index_str = f"tl.maximum({new_index_str}, 0)"

        if (
            new_mask_vars == result.mask_vars
            and new_expand_str == result.expand_str
            and expand_shape == result.expand_shape
            and new_index_str == result.index_str
        ):
            return result
        emitted = IndexingOptions(
            new_index_str,
            new_mask_vars,
            new_expand_str,
            result._has_rindex,
            result.index,
            expand_shape=expand_shape,
        )
        if dense_broadcast_shape is not None:
            emitted._npu_dense_broadcast_shape = dense_broadcast_shape
        if getattr(self, "_npu_capture_prepared_load_index", False):
            # The select-lane guards read the address facts off the captured
            # IndexingOptions, so keep the capture pointing at the object that
            # is actually emitted: this tail can wrap the address in a dense
            # ``tl.broadcast_to`` (``new_expand_str`` above), which turns the
            # inner slot from "broadcast away" into a real block. The capture
            # in load() happens before this tail runs.
            self._npu_prepared_load_options = emitted
        return emitted

    def iteration_ranges_get_pid(self, entry: IterationRangesRoot) -> str:
        if not self._npu_linearize:
            return super().iteration_ranges_get_pid(entry)

        assert entry.grid_dim is not None
        # In linearize mode, (group_base + i) is the flat block index covering
        # all dimensions — yz grid overflow handling is not needed here.
        key = "(group_base + i)"
        pid = entry.pid_cache.get(key, key)
        return pid

    def codegen_range_tree(self):
        """
        Replacement for TritonKernel.codegen_range_tree() in linearize mode.
        For non-r dimensions, calls our custom codegen_header_npu instead of the
        default iteration_ranges_codegen_header.
        """
        if not self._npu_linearize:
            return super().codegen_range_tree()

        # The linearize rebuild in _apply_linearize resets the body and calls
        # codegen_range_tree() again, so the header written by this first pass
        # must be dropped from the saved body. Record exactly what this call
        # emits (not a text-prefix guess) so the rebuild can remove it without
        # touching identically-shaped lines that later passes emitted.
        _first_pass = not getattr(self, "_linearize_applied", False)
        _body_start = len(self.body._lines)

        # npu_header owns the large linearize header generator; import lazily to
        # avoid a load-time cycle (npu_header imports _FlatMapExpr from this module).
        from .npu_header import _codegen_header_npu_for_tree

        # In linearize mode all grid dimensions are flattened into (group_base+i).
        # For 2D+ pointwise kernels, higher grid_dim trees (e.g. y-tree) need to
        # first divide out the lower grid_dim tree's block count before taking %.
        # We accumulate outer_blocks across trees ordered by grid_dim so that
        # y0offset = (group_base+i) // x1_blocks % y0_blocks * real_block_y0.
        accumulated_blocks: list[str] = []
        for tree in self.range_trees:
            if not tree.is_loop:
                if not tree.is_reduction:
                    # Linearize mode: use NPU-specific header generator
                    outer = list(accumulated_blocks)
                    _codegen_header_npu_for_tree(self, tree, self.body, outer_blocks=outer)
                    # After processing this tree, append its node block names
                    # (in the same order as has_offset builds them) so that
                    # higher-dim trees will divide them out.
                    for node in tree.nodes.values():
                        if node.name not in tree.tree_node_mapping:
                            accumulated_blocks.append(f"{node.name}_blocks")
                else:
                    self.iteration_ranges_codegen_header(tree, self.body)
            elif self.inside_reduction:
                # r-tree loop workaround (gist.github.com/jansel/6527126f781559095c5531f98a4235a7):
                # bypass the NPU override of iteration_ranges_ranges_code (triton_tensor_ndim()
                # counts unmapped x-nodes, empty at __init__ (ndim=0) → crash). Build the r-tree
                # base arange directly: after _apply_linearize reassigns tensor_dim use
                # triton_tensor_ndim(), else fall back to orig_ndim.
                orig_ndim = sum(
                    int(t.tensor_dim is not None) for t in self.range_trees
                )
                npu_ndim = self.triton_tensor_ndim()
                total_ndim = max(orig_ndim, npu_ndim, tree.tensor_dim + 1)
                sizes = ["None"] * total_ndim
                sizes[tree.tensor_dim] = ":"
                # Arange tiles stay int32 (variant C): the pointer arithmetic
                # promotes only the overflow addend to int64 at the use site.
                ranges_code = f"tl.arange(0, {tree.prefix.upper()}BLOCK)[{', '.join(sizes)}]"
                self.body.writeline(
                    f"{tree.prefix}base = {ranges_code}"
                )

        if self.inside_reduction:
            if any(tree.is_loop for tree in self.range_trees):
                rn_bases = self._get_reduction_symbols(
                    "base", integer=True, nonnegative=True
                )
                rbase = self._flatten_reduction_indices(rn_bases)
                self.body.splice(f"rbase = {self.index_to_str(rbase)}")
            else:
                self.codegen_reduction_indices(self.body)

        if _first_pass:
            recorded = getattr(self, "_npu_first_pass_range_lines", None)
            if recorded is None:
                recorded = []
                self._npu_first_pass_range_lines = recorded
            recorded.extend(
                line
                for line in self.body._lines[_body_start:]
                if isinstance(line, str)
            )

    def codegen_iteration_ranges_entry(self, entry: IterationRangesEntry):
        """
        Linearize mode: for non-r entries, skip default codegen entirely — their
        assignments (x0 = x0index) are emitted by _codegen_header_npu_for_tree.
        Only r-tree (loop) entries use the default body/indexing_code path.
        """
        if not self._npu_linearize:
            return super().codegen_iteration_ranges_entry(entry)

        if not entry.root.is_reduction:
            # x-tree entries: assignments emitted in codegen_range_tree header, skip here
            return

        r_info = getattr(self, '_r_linearize_info', None) or getattr(self, 'linearize_info', None)
        if r_info and entry.root.is_loop:
            outer_nodes = r_info.get('outer_nodes', [])
            prefix = entry.root.prefix
            expr_str = str(self.rename_indexing(entry.expr))
            is_outer = any(entry.name == onode.name for onode in outer_nodes)
            has_index_ref = f"{prefix}index" in expr_str

            if entry.root.is_reduction and is_outer and has_index_ref:
                return

        # Default behavior for r-tree entries
        line = f"{entry.name} = {self.kexpr(self.rename_indexing(entry.expr))}"
        if entry.root.is_loop:
            self.indexing_code.writeline(
                ReductionIndexAssignmentLine(
                    self._npu_reduction_index_assignment_state,
                    entry.root.prefix,
                    entry.name,
                    line,
                )
            )
        else:
            self.body.writeline(line)

    def iteration_ranges_ranges_code(self, entry: IterationRangesRoot) -> str:
        """
        Linearize mode: override ranges_code to use prefix.upper()BLOCK.

        In linearize mode, NPUTritonKernel.triton_tensor_ndim() counts only
        unmapped x-tree nodes plus r-trees — the upstream tensor_dim value
        (which allocates slot 0 for x, slot 1 for r0_) no longer matches the
        effective ndim.  Recompute the correct slot index here.

        After _apply_linearize has run (``_linearize_applied`` set), ``entry.tensor_dim``
        is already re-anchored to the effective slot — it is the same value
        dense_size_str()/tl.full()/the r-tree base arange use to lay out the tensor.
        Honor it directly. This matters for permuted reductions (e.g. sum(dim=0),
        where _npu_repermute_tensor_dims pushes the R-tree to slot 0 and the X
        sub-axes to outer slots): the declaration-order ``effective_dim`` walk below
        would always place the X slots first and wrongly put the reduction in the
        LAST slot, producing a header ``rbase`` whose broadcast shape is the
        transpose of the in-loop ``r0_base`` (the latter built from tensor_dim) —
        a loop-carried-type conflict when a free X-axis takes the inner-loop path.
        """
        if not self._npu_linearize:
            return super().iteration_ranges_ranges_code(entry)

        if entry.tensor_dim is None:
            # Older torch / stripped stubs may build an entry without a tensor
            # slot; a flat tile is still valid Triton and avoids the upstream
            # assertion here.
            return f"tl.arange(0, {entry.prefix.upper()}BLOCK)"
        if getattr(self, "_linearize_applied", False):
            # tensor_dim is authoritative post-linearize; same slot dense_size_str uses.
            effective_dim = entry.tensor_dim
        else:
            # Pre-linearize: tensor_dim is still the stale upstream default, so
            # recompute the effective tensor slot from declaration order, matching
            # triton_tensor_ndim() (count the slots each preceding tree contributes).
            # Derived roots (staged / sub-parent / nested families) never
            # reach this linearize path: every producer enters the
            # non-linearize scope in
            # NPUTritonScheduling._npu_codegen_derived_tree_reduction, so
            # every entry below is a member of range_trees.
            effective_dim = 0
            for tree in self.range_trees:
                if tree.tensor_dim is None:
                    continue
                if tree is entry:
                    break
                if tree.prefix != 'r':
                    # x/y/z tree: count unmapped nodes only; before nodes are
                    # populated (e.g. persistent reduction header during __init__),
                    # each active tree contributes 1 slot.
                    n_unmapped = sum(
                        1 for node in tree.nodes.values()
                        if node.name not in getattr(tree, 'tree_node_mapping', {})
                    )
                    effective_dim += n_unmapped if tree.nodes else 1
                else:
                    effective_dim += 1
        orig_ndim = sum(int(t.tensor_dim is not None) for t in self.range_trees)
        total_ndim = max(orig_ndim, self.triton_tensor_ndim(), effective_dim + 1)
        sizes = ["None"] * total_ndim
        sizes[effective_dim] = ":"
        size = f"[{', '.join(sizes)}]"
        # Arange tiles stay int32 (variant C); see codegen_range_tree.
        return f"tl.arange(0, {entry.prefix.upper()}BLOCK){size}"

    def iteration_ranges_scalar_code(self, entry: IterationRangesRoot, value) -> str:
        """
        Linearize mode: override scalar_code.
        """
        if not self._npu_linearize:
            return super().iteration_ranges_scalar_code(entry, value)

        # Scalar odometer offsets stay int32 (variant C): the int64 cast for
        # overflow addends rides on the scalar/latent tile at the use site.
        ndim = self.triton_tensor_ndim()
        size = [1] * ndim
        if self.no_x_dim:
            return f"tl.full([1, 1], {value}, tl.int32)"
        return f"tl.full({size}, {value}, tl.int32)"

    def _npu_rsplit_rprefix(self) -> str:
        """Reduction-tree prefix (e.g. 'r0_') for the rsplit partial kernel."""
        for tree in self.range_trees:
            if tree.is_reduction:
                return tree.prefix
        return "r0_"

    def _npu_rsplit_axis_numel(self) -> str:
        """Code string for the length of the axis the rsplit window slices.

        Static sub-node lengths emit as literals; symbolic sub-node lengths emit
        as their runtime ``<axis>numel`` kernel arg (emitted in codegen_kernel /
        add_numel_to_call_args because reduction tree prefixes are ``r0_`` !=
        ``'r'``). Never hardcodes an unguarded optimization_hint.
        """
        axis = getattr(self, "npu_rsplit_axis", None)
        if not axis:
            return f"{self._npu_rsplit_rprefix()}numel"
        for tree in self.range_trees:
            if not tree.is_reduction:
                continue
            for node in tree.nodes.values():
                if node.name != axis:
                    continue
                if isinstance(node.length, (int, sympy.Integer)):
                    return str(int(node.length))
                return f"{axis}numel"
        return f"{self._npu_rsplit_rprefix()}numel"

    def _npu_rsplit_split_tokens(self):
        axis = getattr(self, "npu_rsplit_axis", None)
        rprefix = self._npu_rsplit_rprefix()
        if axis:
            return axis, self._npu_rsplit_axis_numel(), f"{axis}inner", axis
        return rprefix, f"{rprefix}numel", f"{rprefix}offset", f"{rprefix}index"

    def _npu_rsplit_x_total_numel(self) -> str:
        """Code string for the total x (output) element count used as the
        per-core workspace row stride. Derived from non-reduction tree numels
        so it is invariant before and after _apply_linearize."""
        parts = []
        for tree in self.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            if isinstance(tree.numel, (int, sympy.Integer)):
                val = int(tree.numel)
                if val != 1:
                    parts.append(str(val))
            else:
                parts.append(f"{tree.prefix}numel")
        if not parts:
            return "1"
        return " * ".join(parts)

    def _npu_rsplit_out_dtype(self):
        """Element dtype of the per-core partial workspace.

        The workspace is the only place the r-axis split loses precision: the
        partial kernel accumulates in fp32 and then stores one partial per core,
        so a bf16/fp16 workspace rounds every partial before the combine sees it
        and the final result drifts up to 2 ulp from the single-kernel fp32
        reduction. Keep the workspace in fp32 for low-precision outputs; fp32
        and integer outputs already are that dtype.

        Returns None if the dtype cannot be resolved cleanly (callers must
        decline rsplit rather than assume float32).
        """
        try:
            target = getattr(self, "_npu_rsplit_target_out", None)
            if target is not None:
                out_dtype = V.graph.get_dtype(target)
            else:
                feats = self.features
                rnode = feats.reduction_nodes()[0]
                name = rnode.node.get_name()
                out_dtype = V.graph.get_dtype(name)
        except Exception:  # noqa: BLE001 - decline instead of guessing
            log.debug(
                "rsplit workspace dtype probe failed; declining rsplit",
                exc_info=True,
            )
            return None
        if ncfg.rsplit_fp32_partials and out_dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            return torch.float32
        return out_dtype

    def _npu_ensure_rsplit_workspace(self):
        """Idempotently allocate the per-core partial workspace arg."""
        if self.npu_rsplit_ws is not None:
            return self.npu_rsplit_ws
        from torch._inductor.codegen.common import WorkspaceArg, WorkspaceZeroMode

        total_cores = device_props.get_npu_vector_core_count()
        ws_dtype = self._npu_rsplit_out_dtype()
        if _npu_rsplit_combine_acc_types(ws_dtype) is None:
            return None
        x_total = self._npu_rsplit_x_total_numel()
        x_numel_expr = sympy.Integer(1)
        for tree in self.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            x_numel_expr = x_numel_expr * tree.numel
        count = total_cores * x_numel_expr
        ws_arg = WorkspaceArg(
            count=count,
            # UNINITIALIZED, not ZERO_ON_CALL: every rsplit-partial program
            # unconditionally stores its (possibly zero) accumulator to its own
            # workspace slot -- ``_acc = tl.full([R0_BLOCK, real_block_x0], 0,
            # ...)`` is written to ``ws_ptr`` even when its [r0_lo, r0_hi)
            # window is empty and the loop runs zero times. So no slot is left
            # holding stale memory, and the combine kernel's full-core sum is
            # correct without an extra workspace zeroing pass. ZERO_ON_CALL
            # would launch an extra aclnnInplaceZero before every rsplit call
            # for no correctness benefit and a measurable steady-state
            # slowdown.
            zero_mode=WorkspaceZeroMode.UNINITIALIZED,
            device=V.graph.get_current_device_or_throw(),
            outer_name=WorkspaceArg.unique_name(),
            inner_name="ws_ptr",
            dtype=ws_dtype,
        )
        self.args.workspace_args.append(ws_arg)
        self.npu_rsplit_ws = (ws_arg.inner_name, 0, x_total, ws_dtype)
        return self.npu_rsplit_ws

    def iteration_ranges_codegen_header(
        self,
        entry: IterationRangesRoot,
        code: IndentedBuffer,
    ) -> None:
        if (
            getattr(self, "npu_rsplit_partial", False)
            and entry.is_reduction
            and entry.is_loop
            and not getattr(self, "_npu_rtree_promoted", {}).get(entry.prefix)
        ):
            x = entry.prefix
            code.writeline(f"{entry.name} = {x}offset + {x}base")
            code.writeline(f"{entry.mask_name()} = {entry.name} < {x}_hi")
            return
        super().iteration_ranges_codegen_header(entry, code)

    def _npu_emit_rsplit_store_line(self, name, index, value, indexing):
        from torch._inductor.codegen.common import DeferredLine

        ws_name, _, x_total, _ = self._npu_ensure_rsplit_workspace()
        indexing_str = indexing.index_str
        if (
            is_sympy_integer_like(index)
            and value.shape is not None
            and not all(str(x) == "1" for x in value.shape)
        ):
            value_shape = ", ".join(map(str, value.shape))
            indexing_str += f".broadcast_to({value_shape})"
        # Bound the partial store: only lanes with rsplit_id < rsplit_nsplit
        # may write, otherwise an out-of-range program id writes past its
        # workspace row into the next core's live data (issue #5371). Guard the
        # WHOLE mask expression in parentheses so an existing "|" in the mask
        # cannot let the bound bind only to the last operand (a | b & bound).
        mask_str = indexing.mask_str
        bound = "rsplit_id < rsplit_nsplit"
        if mask_str and mask_str != "None":
            store_mask = f"({mask_str}) & ({bound})"
        else:
            store_mask = bound
        return DeferredLine(
            name,
            f"tl.store({ws_name} + (rsplit_id * ({x_total})) + ({indexing_str}), {value}, {store_mask})",
        )

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable):
        if (
            getattr(self, "npu_rsplit_partial", False)
            and name == getattr(self, "_npu_rsplit_target_out", None)
        ):
            assert self.inside_reduction
            self.inside_reduction = False
            # block_ptr=True is filtered back to False inside indexing() while
            # npu_rsplit_partial is set, so this matches the store() override
            # below. The index is consumed as a plain tl.store pointer
            # expression, never as a block pointer.
            indexing = self.indexing(index, block_ptr=True)
            self.inside_reduction = True
            var = self.args.output(name)
            self._handle_pdl_before_access(self.post_loop_store, var)
            self.post_loop_store.writeline(
                self._npu_emit_rsplit_store_line(name, index, value, indexing)
            )
            return
        super().store_reduction(name, index, value)

    def store(self, name: str, index: sympy.Expr, value: CSEVariable, mode=None):
        if (
            mode is None
            and getattr(self, "npu_rsplit_partial", False)
            and name == getattr(self, "_npu_rsplit_target_out", None)
        ):
            var = self.args.output(name)
            indexing = self.indexing(
                index,
                dense_indexing=True,
                block_ptr=False,
            )
            self._handle_pdl_before_access(self.stores, name, consider_reads=True)
            self.stores.writeline(
                self._npu_emit_rsplit_store_line(name, index, value, indexing)
            )
            if not self.inside_reduction:
                self.outside_loop_vars.add(value)
            return
        super().store(name, index, value, mode=mode)

    def _npu_tile_coarsen_tiers(self):
        """Return ordered ``[(k, threshold), ...]`` for hardware-agnostic tile
        coarsening on >= Ascend950 (keeps grid >= physical cores under AutoBlockify)."""
        if not device_props.is_a5() or self.npu_rsplit_partial:
            return None
        cores = device_props.get_npu_vector_core_count()
        if self.inside_reduction and any(t.is_reduction for t in self.range_trees):
            k = int(ncfg.reduction_coarsen_factor)
            return [(k, max(512, cores * k))] if k > 1 else None
        if (
            not self.inside_reduction and self.num_reduction == 0
            and not getattr(self, "is_combo_kernel", False)
            and not getattr(self, "atomic_add_found", False)
            and len(self._npu_free_blocks_names()) == 1
        ):
            k = int(ncfg.pointwise_coarsen_factor)
            if k <= 1:
                return None
            tiers = [(k, max(1024 if k >= 16 else 512, cores * k))]
            if k >= 16:
                tiers.append((k // 2, max(512, cores * (k // 2))))
            return tiers
        return None

    def _npu_build_grid_recipe(self):
        """Build the host-side recipe the A5 launcher uses to reproduce the
        kernel's ``total_blocks`` (the exact program count for one-program-per-
        tile dispatch). Returns ``None`` when the recipe would not be usable
        (rsplit, no free x-axes, or a pre_loop line referencing a name the
        launcher cannot see), in which case dispatch falls back to group-based.

        The recipe is a dict::

            {"lines": [<python assignment strings>, ...],
             "factors": [<x>_blocks names in product order],
             "block_names": {<x>_blocks: True}}

        ``lines`` are the pre_loop block-count computations (real_block_<x>,
        <x>numel, <x>_blocks, the greedy x_g_tile chain, cumblk) with the
        ``: tl.constexpr`` annotation stripped so they exec as plain Python.
        They reference only ``XBLOCK`` (bound as a literal by the launcher) and
        the per-node ``<x>numel`` runtime args (present in the launcher's
        def_args). total_blocks = product(factors).
        """
        if self.npu_rsplit_partial and not device_props.is_a5():
            return None

        factors = []
        lines = []
        for tree in self.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            pre = getattr(tree, 'pre_loop_code', None)
            if pre is not None and pre._lines:
                for entry in pre._lines:
                    line = entry if isinstance(entry, str) else getattr(entry, "line", None)
                    if not isinstance(line, str):
                        return None
                    parsed = _npu_parse_generated_line(line)
                    if parsed is None:
                        return None
                    _, statement = parsed
                    if (
                        isinstance(statement, ast.AnnAssign)
                        and isinstance(statement.target, ast.Name)
                        and _npu_qualified_name(statement.annotation)
                        == "tl.constexpr"
                        and statement.value is not None
                    ):
                        statement = ast.Assign(
                            targets=[statement.target], value=statement.value
                        )
                    elif _npu_assignment_parts(statement) is None:
                        return None
                    lines.append(ast.unparse(ast.fix_missing_locations(statement)))
            tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
            for node in tree.nodes.values():
                if node.name not in tree_node_mapping:
                    factors.append(f"{node.name}_blocks")

        if self.npu_rsplit_partial:
            lines.append(
                f"rsplit_nsplit = {device_props.get_npu_vector_core_count()}"
            )
            factors.append("rsplit_nsplit")

        if not factors:
            return None
        tiers = self._npu_tile_coarsen_tiers()
        if tiers:
            product = " * ".join(factors)
            # Hardware-agnostic tile coarsening: shrink high-tile-count grids
            # by constant factor K while keeping grid >= physical cores for
            # AutoBlockify. Emits flat simple ternaries (no nesting) so both
            # Python launcher and cpp_wrapper._expr_to_cpp accept them.
            prev_expr = product
            for idx, (k, threshold) in enumerate(reversed(tiers)):
                target = "grid_blocks" if idx == len(tiers) - 1 else f"grid_blocks_{idx}"
                lines.append(
                    f"{target} = ({product} + {k - 1}) // {k} if {product} >= {threshold} else {prev_expr}"
                )
                prev_expr = target
            factors = ["grid_blocks"]
        return {"lines": lines, "factors": factors}

    def _npu_free_blocks_names(self):
        """The ``<node>_blocks`` variable names that make up this kernel's tile count.

        One entry per free (non-reduction, non-loop) x-tree node, in tree order.
        Auxiliary axes -- a node whose length is the product of other free nodes'
        lengths, i.e. a flattened view -- are excluded via ``tree_node_mapping`` so
        they don't double-count. The product of these is the kernel's total tile
        count, and the same list is what the combo path needs per sub-kernel
        (``num_blocks_<k>``), so it is factored out of the dispatch prologue.
        """
        all_blocks_names = []
        for tree in self.range_trees:
            if not tree.is_reduction and not tree.is_loop:
                tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                all_blocks_names.extend(
                    f"{n.name}_blocks" for n in tree.nodes.values()
                    if n.name not in tree_node_mapping
                )
        return all_blocks_names

    def _npu_emit_total_blocks(self, code, var_name="total_blocks"):
        """Emit ``<var_name> = a * b * ...`` and return the name/expr of the product.

        Returns ``var_name`` when a statement was emitted, a bare ``<node>_blocks``
        name when there is exactly one factor (no statement needed), and ``"1"``
        when there are none. Normal kernels keep ``var_name="total_blocks"`` so the
        generated dispatch is byte-identical; the combo path passes
        ``"num_blocks_<k>"`` to get one tile count per sub-kernel.
        """
        all_blocks_names = self._npu_free_blocks_names()
        if not all_blocks_names:
            return "1"
        expr = " * ".join(all_blocks_names)
        if len(all_blocks_names) > 1:
            code.writeline(f"{var_name} = {expr}")
            return var_name
        return expr

    def _codegen_npu_dispatch_prologue(self, code):
        """Emit the per-kernel intra-core block->core dispatch prologue.

        Runs inside ``codegen_kernel``'s ``def <kernel>(...):`` body, before the
        ``for i in range(group_size):`` loop. In order it emits:
          1. the hoisted pre_loop_code (real_block_<x>, <x>_blocks) for each free
             x-tree, lifted out of the per-core loop;
          2. ``total_blocks`` = product of all free-node ``<x>_blocks`` (auxiliary
             flattened-view axes are already excluded upstream by tree_node_mapping);
          3. one of three dispatch shapes that set ``group_size`` / ``group_base``
             (the flat-tile range each core walks as ``(group_base + i)``).

        Only the normal branch's dispatch math lives here algorithmically; the
        rsplit and no-free-node shapes are emitted verbatim.
        """

        # 1. Hoist loop-invariant x-tree computations (real_block_x0, x0_blocks)
        # out of the "for i" loop to avoid redundant scalar div/mod per iteration.
        for tree in self.range_trees:
            if not tree.is_reduction and not tree.is_loop:
                pre = getattr(tree, 'pre_loop_code', None)
                if pre is not None and pre._lines:
                    code.splice(pre)

        # 2. total_blocks = product of all free-node _blocks. Auxiliary axes (a
        # node whose length is the product of other free nodes' lengths, i.e. a
        # flattened view) are excluded via tree_node_mapping so they don't
        # double-count. Factored into _npu_emit_total_blocks so the combo path
        # can emit one tile count per sub-kernel (num_blocks_<k>).
        all_blocks_names = self._npu_free_blocks_names()

        def emit_total_blocks():
            """Emit ``total_blocks = a * b * ...`` if needed; return the var/expr
            naming the product (a bare single name when there's only one factor,
            ``"1"`` when there are none)."""
            return self._npu_emit_total_blocks(code, "total_blocks")

        # 3. dispatch shape
        if self.npu_rsplit_partial:
            total_blocks_var = emit_total_blocks()
            base, _numel, _loop_var, _index_var = self._npu_rsplit_split_tokens()
            if device_props.is_a5():
                code.writeline("group_size = 1")
                code.writeline("group_base = group_id")
                code.writeline(
                    f"rsplit_nsplit = {device_props.get_npu_vector_core_count()}"
                )
                if total_blocks_var == "1":
                    code.writeline("rsplit_id = group_id")
                else:
                    code.writeline(f"rsplit_id = group_id // {total_blocks_var}")
            else:
                code.writeline("group_base = 0")
                code.writeline(f"group_size = {total_blocks_var}")
                code.writeline("rsplit_nsplit = total_thread")
                code.writeline("rsplit_id = group_id")
            # Slice along the length of the axis actually being split, NOT the
            # whole reduction tree's numel. When the split axis is a promoted
            # sub-node, its loop only covers that node's own length: sizing the
            # window by the tree numel makes p = ceil(tree_numel / nsplit) far
            # larger than most nodes, so only the first core or two get any
            # work and the rest add zeros.
            axis_numel = self._npu_rsplit_axis_numel()
            code.writeline(
                f"{base}_per_core = ({axis_numel} + rsplit_nsplit - 1) // rsplit_nsplit"
            )
            code.writeline(f"{base}_lo = rsplit_id * {base}_per_core")
            code.writeline(
                f"{base}_hi = tl.minimum({base}_lo + {base}_per_core, {axis_numel})"
            )
        elif all_blocks_names and self._npu_tile_coarsen_tiers():
            # >= Ascend950 hardware-agnostic tile coarsening (reductions & large
            # 1D pointwise): below threshold keep one tile per program; at/above
            # threshold each logical program walks K contiguous X-tiles (keeping
            # grid = ceil(total/K) >= physical cores under AutoBlockify). When
            # total_blocks is a compile-time multiple of K, Triton constant-folds
            # to a static ``for i in range(K):`` loop for full pipelining.
            tiers = self._npu_tile_coarsen_tiers()
            total_blocks_var = emit_total_blocks()
            for idx, (k, threshold) in enumerate(tiers):
                branch_kw = "if" if idx == 0 else "elif"
                code.writeline(f"{branch_kw} {total_blocks_var} >= {threshold}:")
                code.writeline(f"    group_base = group_id * {k}")
                code.writeline(f"    if {total_blocks_var} % {k} == 0:")
                code.writeline(f"        group_size = {k}")
                code.writeline("    else:")
                code.writeline(f"        _coarsen_rem = {total_blocks_var} - group_base")
                code.writeline(
                    f"        group_size = tl.minimum("
                    f"tl.maximum(_coarsen_rem, 0), {k}).to(tl.int32)"
                )
            code.writeline("else:")
            code.writeline("    group_size = 1")
            code.writeline("    group_base = group_id")
        elif all_blocks_names and device_props.is_a5():
            # A5 (910_95): runtime schedules programs across cores, so launch one per tile,
            # skip the group loop. group_base==program_id, group_size==1. Odometer decodes
            # (group_base+i) modulo each <x>_blocks (period total_blocks), so the launcher
            # MUST size the grid to exactly total_blocks (npu_dispatch_recipe) or pid aliases;
            # over 65535 coreDim the backend folds logical→physical (all_blocks_parallel).
            code.writeline("group_size = 1")
            code.writeline("group_base = group_id")
        elif all_blocks_names:
            # Normal x-axis dispatch: spread total_blocks tiles over the 40 cores. The
            # first `group_tail` cores take one extra tile each, shifting every later
            # core's base by group_tail. Branch:
            #   tail core   -> group_size+1 tiles from group_id*(group_size+1)
            #   normal core -> group_size tiles from group_id*group_size + group_tail
            total_blocks_var = emit_total_blocks()
            code.writeline(f"group_size = {total_blocks_var} // total_thread")
            code.writeline(f"group_tail = {total_blocks_var} % total_thread")
            code.writeline("if group_id < group_tail:")
            code.writeline("    group_size = group_size + 1")
            code.writeline("    group_base = group_id * group_size")
            code.writeline("else:")
            code.writeline("    group_base = group_id * group_size + group_tail")
        else:
            # No free x-tree nodes (all mapped): total_blocks collapses to 1, so
            # only program 0 owns a tile. Guard the rest (group_size=0) so that
            # when the launcher sizes the grid to total_thread cores the idle
            # cores skip the body — otherwise an in-place scalar op (store at a
            # fixed address with no in-bounds mask) is run by every core and they
            # race on the same location (read-modify-write hazard).
            total_blocks_var = emit_total_blocks()
            code.writeline(f"group_size = 1 if group_id < {total_blocks_var} else 0")
            code.writeline("group_base = group_id")

    def codegen_kernel(self, name=None):
        """
        Override codegen_kernel to:
        1. Import npu_triton_heuristics instead of upstream triton_heuristics
        2. Add total_size arg for NPU 40CU group dispatch
        3. Wrap kernel body in group-based loop
        """
        from torch._inductor.codegen.triton_utils import (
            config_of,
            equal_1_arg_indices,
            non_constexpr_signature,
            signature_to_meta,
        )

        # r-axis cross-core split: allocate the per-core partial workspace BEFORE
        # python_argdefs() so ws_ptr shows up in the signature. It holds total_thread *
        # x_total partials (each core writes its own row), allocated in the workspace
        # dtype (fp32 for fp16/bf16 outputs, see _npu_rsplit_out_dtype) so ws_ptr is
        # already typed — NPU rejects the bitwidth-changing cast a uint8 workspace
        # needs. zero_fill=False: every element is fully written, not accumulated.
        if self.npu_rsplit_partial and self.npu_rsplit_ws is None:
            self._npu_ensure_rsplit_workspace()

        code = IndentedBuffer()

        size_hints = {}
        for prefix, numel in self.numels.items():
            if prefix_is_reduction(prefix) and not self.inside_reduction:
                continue
            # 2.13: sizevars.symbolic_hint was removed. The old call returned a
            # concrete int when statically/backed-resolvable and a symbolic expr
            # otherwise; guarding_hint_or_throw resolves backed symbols to their
            # hint int and raises only for unbacked (data-dependent) symbols, so
            # try/except-falling-back to 8192 preserves the original branch.
            try:
                size_hint = int(V.graph.sizevars.guarding_hint_or_throw(numel))
            except Exception:
                size_hint = 8192
            size_hints[prefix] = size_hint

        # Collect block hints for linearize mode
        block_hints = {}
        axis_hints = []
        if self._npu_linearize:
            for tree in self.range_trees:
                if tree.prefix != 'r':
                    block_hints[f"{tree.prefix.upper()}BLOCK_HINT"] = tree.get_block_hint()
                    tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                    for node in tree.nodes.values():
                        if node.name in tree_node_mapping:
                            continue
                        length_hint = int(node.length) if isinstance(node.length, (int, sympy.Integer)) else -1
                        if isinstance(node.divisor, (int, sympy.Integer)):
                            divisor_hint = int(node.divisor)
                        else:
                            try:
                                divisor_hint = V.graph.sizevars.optimization_hint(node.divisor)
                            except Exception:
                                divisor_hint = -1
                            divisor_hint = int(divisor_hint) if isinstance(divisor_hint, int) and divisor_hint > 0 else -1
                        # The alignment npu_header actually applied to this
                        # axis (1 = none), recorded by
                        # _codegen_header_npu_for_tree. The autotune-side
                        # fulltile-x0 predicate consumes this fact instead of
                        # re-deriving the alignment rules; -1 marks "unknown"
                        # (no header pass recorded it) and keeps the predicate's
                        # own conservative derivation in charge.
                        applied_align = (
                            getattr(self, "_npu_axis_align_applied", None) or {}
                        ).get(node.name)
                        align_hint = (
                            int(applied_align)
                            if isinstance(applied_align, int) and applied_align >= 1
                            else -1
                        )
                        axis_hints.append({
                            "name": node.name,
                            "length": length_hint,
                            "divisor": divisor_hint,
                            "seed": 2 if divisor_hint > 1 and length_hint != 1 else 1,
                            "align": align_hint,
                        })

        if name is None:
            code.splice(TritonKernel.gen_common_triton_imports())
            # Replace upstream triton_heuristics import with npu version
            code.splice(self.gen_triton_ext_imports())

            if config.benchmark_kernel:
                code.splice(self.imports_for_benchmark_kernel())

        # 2.7.1: python_argdefs returns (argdefs, call_args, signature, arg_types)
        argdefs, _, signature, _ = self.args.python_argdefs()

        for i, arg in enumerate(signature):
            if isinstance(arg, SizeArg):
                symbol = cast(sympy.Symbol, arg.expr)
                if symbol in V.graph.sizevars.inv_precomputed_replacements:
                    signature[i] = SizeArg(
                        arg.name, V.graph.sizevars.inv_precomputed_replacements[symbol]
                    )

        mutated_args = OrderedSet()
        for mutation in self.mutations:
            if mutation in self.args.input_buffers:
                mutated_args.add(self.args.input_buffers[mutation])
            if (
                mutation in self.args.inplace_buffers
                and mutation not in V.graph.removed_buffers
                and mutation not in self.removed_buffers
            ):
                from torch._inductor.codegen.common import InplacedBuffer
                mutated_args.add(
                    cast(InplacedBuffer, self.args.inplace_buffers[mutation]).inner_name
                )
            if mutation in self.args.output_buffers:
                mutation_arg = self.args.output_buffers[mutation]
                from torch._inductor.codegen.common import RemovedArg
                assert not isinstance(mutation_arg, RemovedArg)
                mutated_args.add(mutation_arg)
        mutated_args = sorted(mutated_args)

        for tree in self.active_range_trees():
            sizearg = SizeArg(f"{tree.prefix}numel", tree.numel)
            signature.append(sizearg)
            argdefs.append(ArgName(sizearg.name))

            # Linearize mode: add per-node dynamic numel args. (Per-node divisor
            # is no longer emitted as a runtime arg: the greedy-via-unify tile
            # scheme computes real_block from XBLOCK + size hints and never
            # references <node>divisor in the body, so the arg was dead.)
            if tree.prefix != 'r' and self._npu_linearize:
                tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                for node in tree.nodes.values():
                    if node.name in tree_node_mapping:
                        continue
                    if not isinstance(node.length, (int, sympy.Integer)):
                        node_sizearg = SizeArg(f"{node.name}numel", node.length)
                        signature.append(node_sizearg)
                        argdefs.append(ArgName(node_sizearg.name))

        # 2.7.1: signature_to_meta needs argdefs parameter
        triton_meta_signature = signature_to_meta(
            signature, size_dtype=self.index_dtype, argdefs=argdefs
        )
        # NPU does not support fp64/i64; downcast to fp32/i32. RNG kernels
        # (scheduling-level randint whitelist) are exempt from the *i64
        # demotion: they need true i64 pointers/values or bounds and outputs
        # wrap silently past 2**31. With no downcast_args the launcher
        # shadow-buffer path is skipped automatically (npu_triton_heuristics
        # bypasses on empty downcast_args).
        npu_int64_exempt = getattr(self, "_npu_int64_exempt", False)
        downcast_args = {}
        for k, v in triton_meta_signature.items():
            if v == "fp64":
                downcast_args[k] = v
                triton_meta_signature[k] = "fp32"
            elif v == "*fp64":
                downcast_args[k] = v
                triton_meta_signature[k] = "*fp32"
            elif v == "*i64":
                if self._npu_has_wide_i64_const:
                    # A native tl.int64 constant lives in this kernel; leaving
                    # the *i64 pointers untouched avoids the second truncation
                    # (result re-wrapped through the *i32 output on store).
                    continue
                if npu_int64_exempt:
                    # RNG kernels need true i64 pointers/values or bounds;
                    # demotion truncates seeds/bounds and outputs wrap
                    # silently past 2**31.
                    continue
                downcast_args[k] = v
                triton_meta_signature[k] = "*i32"

        # Record the demotion on the kernel; the scheduling layer reports it
        # once the descriptive kernel name is resolved (see
        # _check_fp64_downcast).  Strict mode is fatal here so a direct
        # codegen_kernel() caller cannot bypass it; _finalize_kernels defers
        # this raise until after define_kernel() knows the real kernel name.
        self._npu_fp64_downcast_args = downcast_args
        if ncfg.strict_fp64 and not getattr(self, "_npu_fp64_strict_deferred", False):
            _check_fp64_downcast(
                downcast_args,
                "codegen",
                getattr(self, "_npu_demoted_fp64_ops", False),
                warn=False,
            )

        triton_meta: dict = {
            "signature": triton_meta_signature,
            **({"downcast_args": downcast_args} if downcast_args else {}),
            # 2.7.1: DeviceProperties instead of raw device index
            "device": DeviceProperties.create(V.graph.get_current_device_or_throw()),
            "constants": {},
            "mix_mode": "aiv",  # NPU: force vector kernel generation
        }
        triton_meta["configs"] = [config_of(signature)]
        if self._npu_linearize:
            triton_meta['block_hints'] = block_hints
            triton_meta['axis_hints'] = axis_hints

        optimize_mem = V.graph.is_inference or V.graph.is_backward
        npu_num_x_nodes = 0
        if self._npu_linearize:
            for tree in self.range_trees:
                if not tree.is_reduction and not tree.is_loop:
                    tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                    free_nodes = [n for n in tree.nodes.values()
                                  if n.name not in tree_node_mapping]
                    npu_num_x_nodes += len(free_nodes)
        # IR-stage op marker for the 3.2.x fulltile-x0 candidate filter (see
        # _npu_schedule_has_upsample_nearest2d_backward). Computed on
        # scheduler nodes, never on generated kernel text.
        #
        # Both the schedule origin and the emitted indirect loads decide the
        # marker; see _npu_upsample_nearest2d_backward_marker for why the
        # schedule origin alone over-approximates the probed danger.
        npu_has_upsample2d_bwd = _npu_upsample_nearest2d_backward_marker(
            getattr(self, "_npu_num_indirect_loads", 0),
            getattr(self.features, "node_schedule", None),
        )
        self._npu_has_upsample_nearest2d_backward = npu_has_upsample2d_bwd
        # inductor_meta_per_kernel() / inductor_meta_common() come from the tree
        # that introduced upstream mix-order support; guard for older trees so a
        # missing helper degrades to the explicit keys below instead of an
        # AttributeError during codegen.
        per_kernel_meta = getattr(self, "inductor_meta_per_kernel", None)
        # Merge the upstream per-kernel keys first so the NPU-only entries
        # below cannot be silently overwritten by a later update.
        inductor_meta = (
            dict(per_kernel_meta())
            if per_kernel_meta is not None
            else {}
        )
        inductor_meta.update({
            "grid_type": self._get_grid_type().__name__,
            # Sorted like upstream inductor_meta_per_kernel: enum-set
            # iteration order is identity based, so a raw set would make the
            # generated source non-deterministic across processes.
            "autotune_hints": tuple(
                sorted(self.autotune_hints, key=lambda hint: hint.value)
            ),
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": mutated_args,
            "optimize_mem": optimize_mem,
            "no_x_dim": self.no_x_dim,
            "num_load": self.num_load,
            "num_store": self.num_store,
            "num_reduction": self.num_reduction,
            "atomic_add_found": self.atomic_add_found,
            "npu_num_x_nodes": npu_num_x_nodes,
            **self.inductor_meta_common(),
        })
        # Serialize the te dispatch flag only when active: the key contains
        # "rsplit", which the kernel-form FileChecks treat as the upstream
        # cooperative-reduction rsplit/RSPLIT tokens. All readers consume the
        # kernel attribute, not this meta entry.
        if self.npu_rsplit_partial:
            inductor_meta["npu_rsplit_partial"] = True
        # Write the fulltile-x0 marker only when set, like npu_rsplit_partial
        # above: inductor_meta feeds the AutotuneCache key, so an
        # unconditional "False" would change the cache metadata of every
        # non-nearest kernel in the graph.
        if npu_has_upsample2d_bwd:
            inductor_meta["has_upsample_nearest2d_backward"] = True
        # Mirror upstream inductor_meta_per_kernel: nested/staged codegen pins
        # these on the kernel object (kernel.min_rblock = sub_parent_factor /
        # local_reduction_size_hint) and the internals tests FileCheck them out
        # of the generated decorator meta. getattr keeps older torch / stripped
        # test stubs (no such attributes) working.
        min_xblock = getattr(self, "min_xblock", None)
        if min_xblock is not None:
            inductor_meta["min_xblock"] = min_xblock
        min_rblock = getattr(self, "min_rblock", None)
        if min_rblock is not None:
            inductor_meta["min_rblock"] = min_rblock
        # 2.13: upstream codegen_kernel stores inductor_meta on self so that
        # call_kernel (TritonKernel.call_kernel) can pass it to
        # generate_kernel_call. Mirror that here.
        self.inductor_meta = inductor_meta

        num_gb = None
        if config.benchmark_kernel or config.profile_bandwidth:
            num_gb = self.estimate_kernel_num_bytes() / 1e9
            inductor_meta["kernel_num_gb"] = num_gb

        # 2.7.1: equal_1_arg_indices uses arg names as keys
        for arg_num in equal_1_arg_indices(signature):
            triton_meta["constants"][signature[arg_num].name] = 1

        self.triton_meta = triton_meta

        # Add BLOCK constexpr args
        def add_constexpr_arg(arg_name):
            if IS_TRITON_36_PLUS:
                signature.append(ConstexprArg(arg_name))
            argdefs.append(ArgName(arg_name, is_constexpr=True))  # pre-3.6: constexprs stay out of signature

        for tree in self.range_trees:
            if tree.is_reduction and self.persistent_reduction:
                # Rn_BLOCK for persistent_reduction is defined in
                # codegen_static_numels (mirrors upstream); adding it as a
                # constexpr arg here would collide with that definition.
                continue
            if tree.tensor_dim is None:
                continue
            if tree.is_reduction and self.persistent_reduction:
                continue
            add_constexpr_arg(f"{tree.prefix.upper()}BLOCK")

        if getattr(self, "mix_order_reduction", False):
            add_constexpr_arg("RSPLIT_SIZE")
            add_constexpr_arg("NUM_STAGES")

        self.codegen_body()
        if self._npu_hoisted_1d_load_names:
            inductor_meta["npu_hoisted_1d_loads"] = len(self._npu_hoisted_1d_load_names)
        if self._npu_vec_argreduce_used:
            inductor_meta["npu_vec_argreduce"] = True

        # Permute-gather rewrite (ncfg.enable_permute_gather): after the body text
        # exists, swap the strided reduction load for a contiguous DMA + tl.gather,
        # and record the forced (XBLOCK, R0_BLOCK) so reduction() pins exactly the
        # config the rewrite was validated against (a sweep would hit other
        # (XBLOCK, R0_BLOCK) pairs whose real_block_row != 1 silently miscompile
        # the gather). Validation failure -> no marker -> strided load stays.
        # Also require self._npu_linearize: staged/sub-parent kernels are built
        # non-linearized (NPUTritonScheduling.codegen_staged_reduction) and the
        # gather rewrite (and the (XBLOCK, R0_BLOCK) config pin it emits) was
        # validated only for the linearized tile model.
        if (
            ncfg.codegen_linearize
            and self._npu_linearize
            and getattr(self, "_npu_pg_candidates", None)
        ):
            _pg_marker = self._npu_pg_rewrite_body()
            if _pg_marker is not None:
                triton_meta["npu_permute_gather"] = _pg_marker

        # A5 one-program-per-tile: attach the host-side block-count recipe so the launcher
        # reproduces total_blocks (exact program count) and sizes the grid to it.
        # codegen_body() has populated pre_loop_code, so the recipe reads finished
        # block-count lines. A5 only (other chips keep group dispatch). Must run before the
        # heuristics decorator serializes inductor_meta.
        if self._npu_linearize and device_props.is_a5():
            _recipe = self._npu_build_grid_recipe()
            if _recipe is not None:
                inductor_meta["npu_dispatch_recipe"] = _recipe

        # Linearize flag for the launcher grid: the heuristics grid_0 defaults to
        # NPU_CU_COUNT (persistent 48-core dispatch) for reduction kernels, which
        # is only valid under the linearize structure's group logic. A
        # non-linearize kernel emits xoffset = pid*XBLOCK with an always-true
        # xmask (xnumel % XBLOCK == 0) and one tile per pid, so the grid must be
        # exactly ceil(xnumel/XBLOCK): larger reads past the input (MTE fault
        # 507035, verified at XBLOCK=512/grid=48 on a 8192-xnumel sum), smaller
        # silently drops tiles. The heuristics launches the exact tile count
        # when this flag is False.
        inductor_meta["npu_linearize"] = self._npu_linearize

        # codegen_body() above can demote in-kernel fp64 (to_dtype/constant)
        # after triton_meta was built; serialize that flag for the runtime
        # reload path (FX graph cache hits skip codegen and only run the
        # cached_autotune decorator).
        if getattr(self, "_npu_demoted_fp64_ops", False):
            triton_meta["has_demoted_fp64_ops"] = True

        for helper in self.helper_functions:
            code.writeline("")
            code.splice(helper)

        # Build heuristics decorator — redirected to npu_triton_heuristics
        heuristics = self._get_heuristic()
        if self.inside_reduction:
            reduction_hint = self.features.get_reduction_hint()
            heuristics_line = f"""
                @npu_triton_heuristics.{heuristics}(
                    size_hints={size_hints!r},
                    reduction_hint={reduction_hint},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        else:
            tile_hint = ""
            if len(size_hints) == 2:
                tile_hint = "tile_hint=TileHint.SQUARE," if len(non_constexpr_signature(signature)) == 4 else "tile_hint=TileHint.DEFAULT,"  # noqa: B950
            heuristics_line = f"""
                @npu_triton_heuristics.{heuristics}(
                    size_hints={size_hints!r}, {tile_hint}
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r},
                    min_elem_per_thread={self.min_elem_per_thread}
                )
                @triton.jit
            """
        code.splice(heuristics_line)
        code.writeline(
            f"def {name or str(Placeholder.KERNEL_NAME)}({', '.join(x.full_name() for x in argdefs)}):"
        )
        with code.indent():
            code.writeline(f"total_thread = {device_props.get_npu_vector_core_count()}")
            code.writeline("group_id = tl.program_id(0)")
            self.codegen_static_numels(code)
            for old, new in self.args.aliases():
                code.writeline(f"{old} = {new}")
            # Named constants (e.g. nested_R0_LOCAL_REDUCTION_SIZE emitted by
            # the nested/staged codegen's derived iteration families) belong
            # inside the def body before the range-tree header/body; the
            # upstream codegen_kernel splices them here and this override
            # previously dropped them -> NameError in the Triton compiler.
            # _named_constant_defs only exists on 2.15+.
            named_constant_defs = getattr(self, "_named_constant_defs", None)
            if named_constant_defs:
                code.splice(named_constant_defs)
            if self._npu_linearize:
                # Emit the intra-core block->core dispatch prologue (pre_loop
                # hoists, total_blocks, group_size/group_base), optional hoisted
                # x-invariant 1D loads (e.g. LayerNorm weight/bias), then the
                # body inside the per-program "for i" loop.
                self._codegen_npu_dispatch_prologue(code)
                if self._npu_pre_group_loads:
                    for r_tree in self.range_trees:
                        if r_tree.is_reduction and not r_tree.is_loop:
                            self.iteration_ranges_codegen_header(r_tree, code)
                            for r_node in r_tree.nodes.values():
                                code.writeline(
                                    f"{r_node.name} = {self.kexpr(self.rename_indexing(r_node.expr))}"
                                )
                    code.splice(self._npu_pre_group_loads)
                code.writeline("for i in range(group_size):")
                with code.indent():
                    code.splice(self.body)
            else:
                code.splice(self.body)

        if config.benchmark_kernel:
            code.splice(self.codegen_kernel_benchmark(num_gb))

        src = code.getvalue()
        # NPU has no warps — debug_barrier is unnecessary
        lines = src.split("\n")
        src = "\n".join(line for line in lines if "tl.debug_barrier()" not in line)

        return src

    def _codegen_npu_rsplit_flat_body(self):
        """Emit the flat reduction loop directly with [<prefix>_lo, <prefix>_hi)
        bounds and per-core masked header, avoiding post-hoc source rewriting."""
        loop_trees = [tree for tree in self.range_trees if tree.is_loop]
        for level, tree in enumerate(loop_trees):
            with self.body.indent(offset=level):
                prefix = tree.prefix
                self.body.writeline(
                    f"for {prefix}offset in range({prefix}_lo, {prefix}_hi, {prefix.upper()}BLOCK):"
                )
            with self.body.indent(offset=level + 1):
                self.iteration_ranges_codegen_header(tree, self.body)

        with self.body.indent(offset=len(loop_trees)):
            self.codegen_reduction_indices(self.body)
            self.body.splice(self.indexing_code)
            self.body.splice(self.loads)
            self.body.splice(self.compute)
            self.body.splice(self.stores)

        for tree in reversed(loop_trees):
            self.cse.invalidate(self.outside_loop_vars)
            tree.cache_clear()

        self.body.splice(self.post_loop_combine)
        self.body.splice(self.post_loop_store)
        self.indexing_code.clear()
        self.loads.clear()
        self.compute.clear()
        self.stores.clear()
        self.post_loop_combine.clear()
        self.post_loop_store.clear()


    def codegen_body(self):
        """
        Override codegen_body to generate nested reduction loops when the
        r-tree has been split into inner/outer nodes by _apply_linearize.
        This eliminates modulo/divide in address calculations.
        """
        r_info = getattr(self, 'linearize_info', None)
        if r_info is None:
            has_pending = bool(
                self.indexing_code
                or self.loads
                or self.compute
                or self.stores
                or self.post_loop_combine
                or self.post_loop_store
            )
            records_pass = self.inside_reduction and any(
                tree.is_loop for tree in self.range_trees
            ) and has_pending
            if (
                has_pending
                and getattr(self, "npu_rsplit_partial", False)
                and self.inside_reduction
                and not getattr(self, "_npu_rtree_promoted", {})
                and any(tree.is_loop for tree in self.range_trees)
            ):
                self._codegen_npu_rsplit_flat_body()
            else:
                super().codegen_body()
            if records_pass:
                self._record_reduction_loop_pass()
            self._apply_redundant_range_tree_address_substitutions()
            # Real-block multi-axis reduction rewrite: a promoted r-tree has no
            # linearize_info; super().codegen_body() just materialized the upstream flat
            # ``for r0_offset`` loop into self.body. Rewrite here into per-node real_block
            # tile aranges + reshape-collapsed tl.sum. The loop is absent at _apply_linearize
            # time, so this later hook is correct. Guarded to fire once.
            rw = getattr(self, '_npu_rtree_rewrite_info', None)
            if (
                rw is not None
                and getattr(self, "_npu_rtree_promoted", {})
                and not getattr(self, "_npu_rtree_rewrite_done", False)
            ):
                _npu_rewrite_promoted_rtree_body(
                    self, rw["real_sizes"], rw["real_ndim"],
                )
                self._npu_rtree_rewrite_done = True
            self._maybe_rewrite_select_lane_load()
            self.body._lines = _npu_rewrite_bool_vector_comparisons(self.body._lines)

            return

        # If buffers are empty, the body was already generated and lives in
        # self.body._lines (from _apply_linearize re-injection). Rewrite it
        # in-place to use nested loops.
        if not (
            self.indexing_code
            or self.loads
            or self.compute
            or self.stores
            or self.post_loop_combine
            or self.post_loop_store
        ):
            # Body already assembled — rewrite the flat r-loop in body._lines
            tree = r_info['tree']
            inner_node = r_info['inner_node']
            inner_len = r_info['inner_len']
            outer_nodes = r_info['outer_nodes']
            prefix = tree.prefix
            inner_name = inner_node.name

            # Check if nested loops already exist (avoid duplicate rewrite)
            has_outer_loop = any(
                isinstance(line, str) and any(
                    f"for {onode.name} in range(" in line for onode in outer_nodes
                )
                for line in self.body._lines
            ) if outer_nodes else False
            if has_outer_loop:
                return

            def _len_str(length, node):
                if isinstance(length, (int, sympy.Integer)):
                    return str(int(length))
                return f"{node.name}numel"

            inner_len_str = _len_str(inner_len, inner_node)
            extra_indent = "    " * len(outer_nodes)
            reduction_passes = tuple(self._reduction_loop_passes_for_prefix(prefix))
            reduction_pass = None
            pass_index = 0
            generated_indices = (inner_name,) + tuple(
                node.name for node in outer_nodes
            )

            new_lines = []
            inside_r_loop = False
            for line in self.body._lines:
                if not isinstance(line, str):
                    if inside_r_loop:
                        # The online-softmax flush pair renders POST-LOOP: the
                        # consuming pass runs in its own loop and needs the
                        # FINAL accumulator state. Sweeping these deferred
                        # lines into the nested tile loops leaves them defined
                        # inside one loop and consumed in another -- bisheng
                        # rejects the cross-scope use (#5146). Emit them
                        # unswept at their own prefix and close the r-loop.
                        if (
                            isinstance(line, _NPUDeferredLine)
                            and getattr(line, "_is_post_loop_flush", False)
                        ):
                            inside_r_loop = False
                            new_lines.append(line)
                            continue
                        if (
                            isinstance(line, ReductionIndexAssignmentLine)
                            and line.index_name in superseded_reduction_index_names(
                                reduction_pass, generated_indices
                            )
                        ):
                            continue
                        from torch._inductor.codegen.common import DeferredLineBase
                        if isinstance(line, DeferredLineBase):
                            new_lines.append(line.with_prefix(extra_indent))
                        else:
                            new_lines.append(line)
                    else:
                        new_lines.append(line)
                    continue
                stripped = line.strip()
                indent = line[:len(line) - len(line.lstrip())] if stripped else ""

                # Detect the flat r-loop start
                if not inside_r_loop and _is_flat_rloop_header(stripped, prefix):
                    try:
                        reduction_pass = reduction_passes[pass_index]
                        pass_index += 1
                    except IndexError as exc:
                        raise RuntimeError(
                            f"missing reduction-pass metadata for {prefix}"
                        ) from exc
                    cur_indent = indent
                    for onode in outer_nodes:
                        olen_str = _len_str(onode.length, onode)
                        new_lines.append(f"{cur_indent}for {onode.name} in range({olen_str}):")
                        cur_indent += "    "
                    new_lines.append(f"{cur_indent}for {prefix}offset in range(0, {inner_len_str}, {prefix.upper()}BLOCK):")
                    inside_r_loop = True
                    continue

                if inside_r_loop:
                    if stripped.startswith(f"{prefix}index = "):
                        new_lines.append(f"{extra_indent}{line}")
                        new_lines.append(
                            f"{indent}{extra_indent}{inner_name} = {prefix}index"
                        )
                        new_lines.extend(
                            render_reduction_index_aliases(
                                reduction_pass,
                                self.index_to_str,
                                indent + extra_indent,
                            )
                        )
                        continue
                    # Replace: r0_mask = r0_index < r0_numel
                    if f"{prefix}mask = {prefix}index < " in stripped:
                        new_lines.append(f"{indent}{extra_indent}{prefix}mask = {prefix}index < {inner_len_str}")
                        continue
                    # All other lines inside the loop get extra indent
                    new_lines.append(f"{extra_indent}{line}")
                    continue

                new_lines.append(line)

            self.body._lines = new_lines
            if pass_index != len(reduction_passes):
                raise RuntimeError(
                    f"reduction-pass metadata for {prefix} has no emitted loop: "
                    f"{[p.scope_id for p in reduction_passes[pass_index:]]}"
                )
            self.body._lines = _npu_rewrite_bool_vector_comparisons(self.body._lines)
            return

        tree = r_info['tree']
        inner_node = r_info['inner_node']
        inner_len = r_info['inner_len']
        outer_nodes = r_info['outer_nodes']
        prefix = tree.prefix

        # Render lengths as code strings (handles both int and sympy expressions).
        # For dynamic lengths, use the kernel parameter name ({node.name}numel).
        def _len_str(length, node):
            if isinstance(length, (int, sympy.Integer)):
                return str(int(length))
            return f"{node.name}numel"

        inner_len_str = _len_str(inner_len, inner_node)

        # Rewrite indexing_code: replace modulo/divide decomposition with
        # direct variable references from the nested loop structure.
        new_indexing = IndentedBuffer()
        inner_name = inner_node.name
        reduction_pass = self._record_reduction_loop_pass()
        generated_indices = (inner_name,) + tuple(
            node.name for node in outer_nodes
        )
        for line in self.indexing_code._lines:
            if (
                isinstance(line, ReductionIndexAssignmentLine)
                and line.index_name in superseded_reduction_index_names(
                    reduction_pass, generated_indices
                )
            ):
                continue
            if not isinstance(line, str):
                new_indexing._lines.append(line)
                continue
            new_indexing._lines.append(line)

        # Emit outer scalar loops for each outer r-node
        for level, onode in enumerate(outer_nodes):
            oname = onode.name
            olen_str = _len_str(onode.length, onode)
            with self.body.indent(offset=level):
                self.body.writeline(f"for {oname} in range({olen_str}):")

        outer_depth = len(outer_nodes)

        # Emit inner vectorized loop
        with self.body.indent(offset=outer_depth):
            self.body.writeline(
                f"for {prefix}offset in range(0, {inner_len_str}, {prefix.upper()}BLOCK):"
            )

        # Emit loop body inside all nested loops
        with self.body.indent(offset=outer_depth + 1):
            self.body.writeline(f"{prefix}index = {prefix}offset + {prefix}base")
            self.body.writeline(f"{prefix}mask = {prefix}index < {inner_len_str}")
            self.body.writeline(f"{inner_name}_index = {prefix}index")
            self.body.writeline(f"{inner_name} = {inner_name}_index")
            for line in render_reduction_index_aliases(
                reduction_pass, self.index_to_str, ""
            ):
                self.body.writeline(line)

            self.body.splice(new_indexing)
            self.body.splice(self.loads)
            self.body.splice(self.compute)
            self.body.splice(self.stores)

        self.cse.invalidate(self.outside_loop_vars)
        tree.cache_clear()

        self.body.splice(self.post_loop_combine)
        self.body.splice(self.post_loop_store)
        self.indexing_code.clear()
        self.loads.clear()
        self.compute.clear()
        self.stores.clear()
        self.post_loop_combine.clear()
        self.post_loop_store.clear()
        self._apply_redundant_range_tree_address_substitutions()
        self.body._lines = _npu_rewrite_bool_vector_comparisons(self.body._lines)

    def _apply_redundant_range_tree_address_substitutions(self):
        """Rewrite redundant range-tree addresses to their contiguous basis.

        The secondary decomposition's flat reconstruction (e.g. `x2 + 16384*x3`)
        is algebraically equal to the basis flat index but, written as
        `(flat%m) + m*(flat//m)`, bishengir cannot recognize it as contiguous
        and degrades the access to a scalar gather/scatter. Substitute it with
        the basis flat text on tl.load/tl.store lines so the burst stays
        contiguous (i.e. linearization is preserved after the dual-decomp fold).
        Restricted to address lines — the dead `tmpN = x2 + ...` scalar-compute
        lines keep their original symbols. Idempotent.
        """
        addr_subs = getattr(
            self, "_npu_redundant_range_tree_address_substitutions", None
        )
        if not addr_subs:
            return
        from torch._inductor.utils import DeferredLineBase

        def _rewrite(text):
            if not (isinstance(text, str) and ("tl.load" in text or "tl.store" in text)):
                return text
            for recon_text, flat_text in addr_subs.items():
                if recon_text in text:
                    text = text.replace(recon_text, flat_text)
            return text

        new_lines = []
        for line in self.body._lines:
            # The permuted store into a reused buffer is emitted as a
            # DeferredLine (rendered later by codegen_kernel), not a plain str,
            # so rewrite its `.line` in place; plain-string loads are rebuilt.
            if isinstance(line, DeferredLineBase):
                line.line = _rewrite(line.line)
            elif isinstance(line, str):
                line = _rewrite(line)
            new_lines.append(line)
        self.body._lines = new_lines

    def _select_index_node_relation(self, index: sympy.Expr, node_name: str):
        if not isinstance(index, sympy.Expr):
            return False, False

        direct_names = {symbol.name for symbol in index.free_symbols}
        if node_name in direct_names:
            return True, False

        mappings = {}
        for tree in self.range_trees:
            for name, expr in (getattr(tree, "tree_node_mapping", {}) or {}).items():
                mappings[str(name)] = expr

        pending = list(direct_names)
        visited = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            mapped = mappings.get(name)
            if mapped is None:
                continue
            for symbol in getattr(mapped, "free_symbols", ()):
                dependency = getattr(symbol, "name", str(symbol))
                if dependency == node_name:
                    return False, True
                if dependency not in visited:
                    pending.append(dependency)
        return False, False

    def _maybe_rewrite_select_lane_load(self):
        """Rewrite a stride-k select-lane load into a contiguous full load +
        register-level ``extract_slice``.

        A ``x[..., 0]`` select on the innermost *input* axis of size K collapses
        into a flat address ``K*x2 + ...`` with no coeff-1 leaf. bishengir sees a
        strided, sub-16B inner run and degrades the access to an element-granular
        gather (the freqs / row-broadcast slowness). Re-adding a local lane
        arange ``[0, K)`` in the innermost *tensor* slot makes the inner run
        contiguous (one StridedSlice DMA burst); ``extract_slice`` then squeezes
        the lane back out, restoring the original tile shape so every downstream
        op is byte-for-byte unchanged.

        Detection is done structurally at load() time on the sympy index (see
        ``_maybe_record_select_lane_load``), which records each qualifying load
        by its result-var name in ``self._npu_select_lane_loads``. This method
        only has to (a) find that exact line by ``lhs == var`` — no text
        classification, no affine re-parse — and (b) emit the rewrite, reusing
        the line's own already-rendered ptr/addr/mask so the address text is
        never reconstructed. Gated on NPU_SELECT_EXTRACT_SLICE, once per kernel.

        Only fires in real-block linearize mode (needs the per-slot tile tokens
        and ``var_tensor_dims``); non-linearize kernels are left untouched.
        """
        if not ncfg.select_extract_slice:
            return
        if getattr(self, "_npu_select_slice_done", False):
            return
        if self.inside_reduction:
            return
        if not (self._npu_linearize and getattr(self, "_linearize_applied", False)):
            return
        targets = getattr(self, "_npu_select_lane_loads", None)
        if not targets:
            return

        # slot -> node-name and node-name -> tile token across all free
        # (non-reduction) trees. These two tables are the whole vocabulary the
        # rewrite needs: the per-load extents come from the axis-sym facts
        # recorded at load() time, not from the generated text.
        slot_to_name = {}
        name_to_token = {}
        for tree in self.range_trees:
            if tree.is_reduction:
                continue
            for nm, slot in (getattr(tree, "var_tensor_dims", {}) or {}).items():
                slot_to_name[slot] = nm
            name_to_token.update(getattr(tree, "node_block_constexpr", {}) or {})
        if not slot_to_name:
            return

        ndim = self.triton_tensor_ndim()
        inner_slot = ndim - 1
        inner_name = slot_to_name.get(inner_slot)
        if inner_name is None:
            return

        # Every non-inner slot needs its tile token; the per-load sizes below
        # pick between that token and 1. A missing token means this layout
        # cannot be sliced at all → leave every load untouched.
        for s in range(ndim):
            if s != inner_slot and name_to_token.get(slot_to_name.get(s)) is None:
                return
        offsets = ", ".join(["0"] * ndim)
        strides = ", ".join(["1"] * ndim)
        bcast = self.indexing_size_str(inner_slot)

        new_lines = []
        counter = 0
        changed = False
        for line in self.body._lines:
            if not isinstance(line, str):
                new_lines.append(line)
                continue
            parsed = _npu_parse_tl_load_assignment(line)
            if parsed is None or parsed[1] not in targets:
                new_lines.append(line)
                continue
            indent, lhs, value_ast, load_ast = parsed
            target = targets[lhs]
            lane = target["lane"]
            prepared_index = target["index"]
            direct_inner, indirect_inner = self._select_index_node_relation(
                prepared_index, inner_name
            )
            #   * Case B (strided SLICE, x[:, ::k]): inner axis kept, iterated at stride k,
            #   * Case A (select, x[..., 0]): inner axis absent/broadcast, squeeze to size 1.
            if direct_inner:
                # Case B (strided slice) reads K× the inner bytes, discards K-1/K — a net
                # loss for a bandwidth-bound plain slice (0.98× vs strided gather). Unlike
                # Case A, the dropped lanes are REAL distinct elements, no free burst to win.
                # Gated by select_extract_slice_strided (default ON): target is a strided
                # sub-16B run feeding a broadcast store (freqs); disable when slice BW wins.
                if not ncfg.select_extract_slice_strided:
                    new_lines.append(line)
                    continue
                rewritten = self._emit_strided_slice_extract(
                    indent, lhs, value_ast, load_ast, target, inner_name,
                    inner_slot, ndim, slot_to_name, name_to_token, bcast,
                    offsets, counter,
                )
                if rewritten is None:
                    # Precondition unmet (not a clean k*inner term, missing tile
                    # token, or no inner mask to bound the widened tail) → leave
                    # the strided load untouched rather than risk truncation.
                    new_lines.append(line)
                else:
                    new_lines.extend(rewritten)
                    counter += 1
                    changed = True
                continue
            if indirect_inner or target.get("slice_offset", 0):
                new_lines.append(line)
                continue
            if not self._select_lane_widened_bounds_ok(target, lane):
                new_lines.append(line)
                continue

            # Lane-vector precondition: the lane append assumes the inner slot
            # contributes no vector extent to the address (Case A: the inner
            # axis is broadcast away), so `_es_laneN`'s trailing `:` is the
            # only real extent at that slot. When the address is broadcast to a
            # non-1 real block at the inner slot (multi-real-block fused
            # layouts), appending the lane vector collides there (real_block vs
            # lane) and triton rejects the kernel with "Cannot
            # make_shape_compatible". The fact is captured from the load's
            # IndexingOptions / CSE shapes in _maybe_record_select_lane_load,
            # not re-parsed from the emitted address. Leave such loads
            # untouched: the plain gather stays correct, just not rewritten
            # into a contiguous burst.
            if target.get("addr_real_inner", False):
                new_lines.append(line)
                continue

            # Size the non-inner slots from THIS load's value, not from the
            # kernel tile: every slot the value's axis-sym fact places (address
            # axes, mask terms, ``other`` fill) plus any slot the pointer's
            # tl.broadcast_to widened keeps its tile token; unplaced slots take
            # 1. An unknown fact or a real inner extent fails safe (None).
            load_sizes = self._select_lane_extract_sizes(
                target, ndim, inner_slot, slot_to_name, name_to_token, "1",
                require_inner_unspanned=True,
            )
            if load_sizes is None:
                new_lines.append(line)
                continue

            lane_var = f"_es_lane{counter}"
            full_var = f"_es_full{counter}"
            counter += 1
            new_lines.append(f"{indent}{lane_var} = tl.arange(0, {lane}){bcast}")
            original_pointer = ast.unparse(load_ast.args[0])
            load_ast.args[0] = ast.parse(
                f"({original_pointer}) + {lane_var}", mode="eval"
            ).body
            ast.fix_missing_locations(value_ast)
            new_lines.append(f"{indent}{full_var} = {ast.unparse(value_ast)}")
            # Emit the slice via the registered first-class op (single source of
            # truth for the extract_slice text; see NPUTritonKernelOverrides).
            slice_expr = self.overrides.extract_slice(
                full_var,
                "[" + offsets + "]",
                "[" + ", ".join(load_sizes) + "]",
                "[" + strides + "]",
            )
            new_lines.append(f"{indent}{lhs} = {slice_expr}")
            changed = True

        if changed:
            self.body._lines = new_lines
        self._npu_select_slice_done = True

    def _emit_strided_slice_extract(
        self, indent, lhs, value_ast, load_ast, target, inner_name, inner_slot,
        ndim, slot_to_name, name_to_token, bcast, offsets, counter,
    ):
        """Case B: rewrite a strided SLICE load (``x[:, ::k]`` — inner axis kept
        and iterated at stride k) into a k*-wide CONTIGUOUS load + a stride-k
        ``extract_slice``.

        The strided address is ``k*<inner> + <rest-of-addr>``; bishengir sees a
        sub-16B strided inner run and degrades to an element gather (same root
        cause as the select case). Instead we:

          * widen the inner arange to ``k * real_block_inner`` contiguous lanes,
          * drop the ``k*<inner>`` term from the base and re-add ``k*<inner>offset``
            plus the widened lane so the DMA is one contiguous burst,
          * bound the widened tail with a fresh mask ``k*off + lane < k*numel``
            (the ``extract_slice`` then keeps every k-th lane), and
          * ``extract_slice`` with the inner stride set to k and the inner size
            kept at its real tile block, so the output axis is unchanged.

        Returns the replacement line list, or ``None`` if a precondition is
        unmet (no clean ``k*inner`` term, missing tile token, or no inner mask
        to bound the widened tail) — the caller then leaves the load as-is.
        """
        inner_tok = name_to_token.get(inner_name)
        if inner_tok is None:
            return None

        prepared_index = target["index"]
        inner_symbol = next(
            (s for s in prepared_index.free_symbols if s.name == inner_name),
            None,
        )
        if inner_symbol is None:
            return None
        coeff = prepared_index.coeff(inner_symbol, 1)
        if not isinstance(coeff, (int, sympy.Integer)):
            return None
        k = int(coeff)
        # triton-ascend 3.2.x mis-lowers extract_slice with strides > 2 (it
        # returns the contiguous lanes instead of every k-th element), which
        # silently corrupts the widened-load rewrite for k in {4, 8}. Only
        # widen where the backend honours the stride; older pins keep the
        # plain stride-k gather.
        allowed = (2, 4, 8) if IS_TRITON_36_PLUS else (2,)
        if k not in allowed:
            return None
        if not self._select_lane_widened_bounds_ok(target, k):
            return None
        slice_offset = target.get("slice_offset", 0)
        expected_residue = target.get("residue", slice_offset)
        if slice_offset or expected_residue:
            const_term = prepared_index.as_coeff_Add()[0]
            if (
                not isinstance(const_term, (int, sympy.Integer))
                or int(const_term) != expected_residue
            ):
                return None
        if slice_offset:
            if k != target["lane"]:
                return None
            offsets = ", ".join(str(slice_offset) if s == inner_slot else "0" for s in range(ndim))
        base_index = sympy.expand(prepared_index - coeff * inner_symbol - slice_offset)
        if base_index.has(inner_symbol):
            return None
        # Mixed-layout guard: the widened lane vector occupies the inner slot,
        # so every remaining base term must broadcast against it from OTHER
        # slots ([tok, 1]-style vs [1, k*tok]). An axis symbol that belongs to
        # no slot of this layout (a foreign axis mixed into this buffer's
        # addressing by a fused multi-layout graph) carries its own extent on
        # the inner slot; arange(k*real_block_inner) then collides with it
        # ("incompatible dimensions at index N: <extent> and k*tok"). Leave
        # such loads untouched: the plain stride-k gather stays correct.
        if self._select_lane_base_index_has_foreign_axis(
            base_index, inner_name, set(slot_to_name.values())
        ):
            return None
        base_addr = self.index_to_str(base_index)

        # Case B reconstructs the pointer directly from base_addr + lane, so it
        # would silently drop the address broadcast indexing() asked for. The
        # fact is the load's own ``append_broadcast`` (recorded at load() time
        # as has_ptr_broadcast), not a scan of the emitted pointer.
        if target.get("has_ptr_broadcast"):
            return None

        # The inner mask token (e.g. ``x1mask``) must be present so we can
        # replace it with a widened-tail mask. Without it we cannot safely
        # bound the extra lanes the k*-wide load pulls in.
        # Positional form only, exactly as upstream's load emission builds it
        # (``tl.load(ptr, mask, other=...)``; see CSEPython / codegen_loader:
        # the mask is always the second positional argument). Inductor never
        # emits ``mask=`` as a keyword for its own loads, so a keyword form is
        # a shape this rewrite did not generate and cannot vouch for:
        # recognizing and rewriting it would be a post-generation AST edit of
        # an unknown shape. Leave such a line untouched (fail safe, no
        # rewrite) instead of extending the parse-and-rewrite chain to it.
        inner_mask_tok = f"{inner_name}mask"
        if len(load_ast.args) < 2:
            return None
        mask_ast = load_ast.args[1]
        if not _npu_ast_has_name(mask_ast, inner_mask_tok):
            return None

        # Widening the inner lane also widens its mask, but every OTHER mask
        # operand keeps its original shape. A per-node outer ``<name>mask``
        # broadcasts against the widened lane; a derived predicate or coarse
        # mask spanning the inner slot (e.g. ``tmp2 = ge(x0, 4)``, ``xmask``,
        # or ``tmp0mask``) does not and collides with the k*-wide lane mask.
        slot_of_name = {nm: slot for slot, nm in slot_to_name.items()}
        if self._select_lane_other_mask_spans_inner(
            target, inner_slot, inner_mask_tok, slot_of_name
        ):
            return None

        # Transitive inner-index guard: the widened mask swap below replaces
        # only the inner mask TOKEN. Any other mask term that carries a real
        # inner extent (e.g. a select-lane predicate ``tmpK = (x0 >= c)``)
        # keeps its [1, real_block_inner] extent; ANDing it with the k*-wide
        # lane mask collides at the inner slot ("incompatible dimensions at
        # index N: real_block_inner and k*real_block_inner"). The load's
        # ``mask_vars`` are captured at load() time together with the CSEProxy
        # block shapes, so the check is a shape query, not a text scan: skip
        # when any non-replaced term's trailing extent is not 1.
        if self._select_lane_mask_has_real_inner(
            target.get("mask_terms", ()), inner_name, inner_mask_tok
        ):
            return None

        # extract_slice geometry: inner slot keeps its real tile block but with
        # stride k; every other slot is identity stride 1, sized from THIS
        # load's value — its tile token when the value's axis-sym fact places
        # it on that slot and 1 when it does not (see
        # _select_lane_spanned_slots).
        sizes = self._select_lane_extract_sizes(
            target, ndim, inner_slot, slot_to_name, name_to_token, inner_tok,
            require_inner_unspanned=False,
        )
        if sizes is None:
            return None
        strides = [str(k) if s == inner_slot else "1" for s in range(ndim)]

        lane_var = f"_es_slane{counter}"
        full_var = f"_es_sfull{counter}"
        fmask_var = f"_es_smask{counter}"

        # Widened contiguous lane arange over k * real_block_inner elements.
        # Bound the tail: absolute inner position k*off + lane < k*numel keeps
        # every kept (k-th) lane in-row and masks the dropped tail lanes so the
        # widened load never reads past the row on the last block.
        inner_off = f"{inner_name}offset"
        inner_numel = f"{inner_name}numel"
        widened_mask = f"({k}*{inner_off} + {lane_var}) < {k}*{inner_numel}"
        replaced_mask = _npu_ast_replace_name(mask_ast, inner_mask_tok, fmask_var)
        load_ast.args[1] = replaced_mask
        pointer = target["pointer"]
        load_ast.args[0] = ast.parse(
            f"{pointer} + ({base_addr} + {k}*{inner_off} + {lane_var})",
            mode="eval",
        ).body
        ast.fix_missing_locations(value_ast)

        out = [
            f"{indent}{lane_var} = tl.arange(0, {k}*{inner_tok}){bcast}",
            f"{indent}{fmask_var} = {widened_mask}",
            f"{indent}{full_var} = {ast.unparse(value_ast)}",
        ]
        slice_expr = self.overrides.extract_slice(
            full_var,
            "[" + offsets + "]",
            "[" + ", ".join(sizes) + "]",
            "[" + ", ".join(strides) + "]",
        )
        out.append(f"{indent}{lhs} = {slice_expr}")
        return out



    def add_numel_to_call_args(self, name, call_args, arg_types):
        """
        Override to add per-tree numel args, plus per-node dynamic
        numel/divisor args in linearize mode.
        In 2.7.1 the method is add_numel_to_call_args (no _and_grid suffix).
        """
        if not self._npu_linearize:
            # Non-linearize: upstream behavior
            for tree in self.range_trees:
                expr = tree.numel if isinstance(tree.numel, (sympy.Integer, sympy.Symbol)) else V.graph.wrapper_code.generate_numel_expr(name, tree)  # noqa: B950
                if not tree.is_reduction or self.inside_reduction:
                    call_args.append(expr)
                    arg_types.append(type(expr))
            return

        # Linearize mode: per-tree numel, then per-node dynamic numel/divisor
        for tree in self.range_trees:
            expr = tree.numel if isinstance(tree.numel, (sympy.Integer, sympy.Symbol)) else V.graph.wrapper_code.generate_numel_expr(name, tree)  # noqa: B950

            if not tree.is_reduction or self.inside_reduction:
                call_args.append(expr)
                arg_types.append(type(expr))

            # Per-node dynamic numel for x trees. (Per-node divisor is no longer
            # passed: the greedy-via-unify tile scheme never references
            # <node>divisor in the kernel body, so it was a dead runtime arg.)
            if tree.prefix != 'r':
                tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                for node in tree.nodes.values():
                    if node.name in tree_node_mapping:
                        continue
                    if not isinstance(node.length, (int, sympy.Integer)):
                        wrapper = V.graph.wrapper_code
                        var_name = f"{name}_{node.name}numel"
                        if (var_name, V.graph) not in wrapper.kernel_numel_expr:
                            wrapper.kernel_numel_expr.add((var_name, V.graph))
                            wrapper.writeline(
                                f"{wrapper.declare}{var_name} = "
                                f"{wrapper.codegen_sizevar(node.length)}{wrapper.ending}"
                            )
                        else:
                            wrapper.writeline(
                                f"{var_name} = "
                                f"{wrapper.codegen_sizevar(node.length)}{wrapper.ending}"
                            )
                        call_args.append(SymbolicCallArg(var_name, node.length))
                        arg_types.append(type(node.length))


# Triton element types supported by the two-stage rsplit workspace and combine
# template. This table is the single source of truth shared by pre-Pass-2
# admission (_npu_rsplit_outer_applicable / _npu_rsplit_dtype_blocked) and
# combine codegen (_npu_rsplit_combine_acc_types).
#
# Deliberately excluded:
# - torch.int64 / torch.float64: the partial's ws_ptr is rewritten (*i64 ->
#   *i32 / *fp64 -> *fp32) by the kernel-wide 64-bit pointer downcast in
#   codegen_kernel, so a 64-bit workspace only works if the combine mirrors
#   that rewrite exactly. Keeping the two stages in step would mean carrying a
#   second, independent downcast path in this template (the earlier version
#   carried one for *fp64 only, via downcast_args, and none for *i64, which is
#   how the int64 width mismatch got through). This path keeps one workspace
#   element type per dtype instead and declines 64-bit outputs outright; the
#   ordinary single-kernel reduction keeps handling them.
# - torch.bool: the combine template accumulates with arithmetic addition
#   (_acc + tmp0, tl.sum(_acc, 0)); in tl.int1 modular arithmetic 1 + 1 wraps
#   to 0 (False) instead of PyTorch's bool sum semantics (True).
# - complex / float8 / other dtypes not expressible by the combine template.
#
# Deliberately avoids torch._inductor.utils.triton_type(), because TE patches
# that table for ordinary kernels.
_NPU_RSPLIT_TL_TYPE = {
    torch.float32: "tl.float32",
    torch.float16: "tl.float16",
    torch.bfloat16: "tl.bfloat16",
    torch.int32: "tl.int32",
    torch.int16: "tl.int16",
    torch.int8: "tl.int8",
    torch.uint8: "tl.uint8",
}


def _npu_rsplit_dtype_blocked(buf_name) -> bool:
    """True when a buffer's dtype is unsupported by the two-stage rsplit
    workspace/combine path (64-bit pointer downcast mismatch, bool modular-add
    mismatch, complex/unsupported dtypes, or unresolvable buffer dtype).

    Checked again after ``_npu_rsplit_live_output_name`` resolves
    ``target_out`` because ``_npu_rsplit_outer_applicable`` can only see the
    reduction node's dtype; a homogeneous epilogue could retype the live
    output.
    """
    try:
        dtype = V.graph.get_dtype(buf_name)
    except Exception:
        return True
    return _npu_rsplit_combine_acc_types(dtype) is None


def _npu_rsplit_combine_acc_types(out_dtype):
    """(accumulator tl type, stored-value tl type, zero literal) for the rsplit
    combine kernel, or None for a dtype the two-stage rsplit path must decline.

    Floating outputs accumulate in fp32 (upstream's reduction convention: an
    fp16/bf16 output is summed in fp32 and narrowed on store). Supported
    integer outputs accumulate natively -- fp32 cannot hold an int32 partial
    sum exactly, and storing an fp32 block through an integer pointer relies on
    an implicit conversion.
    """
    out_tl = _NPU_RSPLIT_TL_TYPE.get(out_dtype)
    if out_tl is None:
        return None
    if out_dtype.is_floating_point:
        return "tl.float32", out_tl, "0.0"
    return out_tl, out_tl, "0"


def _npu_rsplit_out_binding(kernel):
    from torch._inductor.codegen.common import RemovedArg

    bindings = []
    for outer, arg in kernel.args.output_buffers.items():
        if isinstance(arg, RemovedArg):
            continue
        inner = getattr(arg, "inner_name", arg)
        inner = inner if isinstance(inner, str) else str(arg)
        if inner.startswith("REMOVED"):
            continue
        bindings.append((outer, inner))
    seen = set()
    for arg in kernel.args.inplace_buffers.values():
        if isinstance(arg, RemovedArg):
            continue
        inner = getattr(arg, "inner_name", None)
        if not isinstance(inner, str) or inner.startswith("REMOVED"):
            continue
        if inner in seen:
            continue
        seen.add(inner)
        others = getattr(arg, "other_names", None) or []
        if not others:
            return None
        bindings.append((others[-1], inner))
    if len(bindings) != 1:
        return None
    return bindings[0]


def _npu_rsplit_epilogue_is_homogeneous(feats) -> bool:
    try:
        red_bufs: set = set()
        for rnode in feats.reduction_nodes():
            red_bufs |= set(rnode.get_buffer_names())
        if not red_bufs:
            return False
        for node in feats.scheduler_nodes():
            if node.is_reduction():
                continue
            body = getattr(node, "_body", None)
            root = getattr(body, "root_block", None)
            if root is None:
                return False
            if getattr(body, "subblocks", None):
                return False
            tainted: set = set()
            for fx in root.graph.nodes:
                if fx.op in ("placeholder", "output"):
                    continue
                if fx.op == "call_module":
                    if isinstance(fx.target, str) and fx.target.startswith("get_index"):
                        continue
                    return False
                if fx.op != "call_method":
                    return False
                target = fx.target
                args = fx.args
                if target == "load":
                    if len(args) >= 2 and args[1] in red_bufs:
                        tainted.add(fx)
                    continue
                hot = [a for a in args if isinstance(a, torch.fx.Node) and a in tainted]
                if not hot:
                    continue
                if target == "store":
                    continue
                if target == "neg":
                    pass
                elif target == "mul":
                    if len(hot) != 1:
                        return False
                elif target in ("truediv", "div"):
                    if len(hot) != 1 or len(args) < 3 or args[1] not in tainted:
                        return False
                else:
                    return False
                tainted.add(fx)
        return True
    except Exception:
        return False


def _npu_rsplit_pick_split_axis(kernel, require_dynamic: bool):
    total_cores = device_props.get_npu_vector_core_count()
    tree = None
    for t in kernel.range_trees:
        if t.is_reduction:
            tree = t
            break
    if tree is None:
        return None
    mapping = getattr(tree, "tree_node_mapping", {}) or {}
    free_r = [n for n in tree.nodes.values() if n.name not in mapping]
    if len(free_r) < 2:
        return None
    node_dyn = getattr(kernel, "_npu_rtree_node_dynamic", {}) or {}
    best = None
    for n in free_r:
        if require_dynamic and not node_dyn.get(n.name, False):
            continue
        try:
            hint = int(V.graph.sizevars.optimization_hint(n.length))
        except Exception:
            continue
        if hint < total_cores:
            continue
        if best is None or hint > best[1]:
            best = (n.name, hint)
    return best


def _npu_rsplit_live_output_name(kernel, node_schedule):
    """Return the unique live output buffer name written by node_schedule, or None.

    Used between Pass 1 (finalize_indexing / decide_inplace_update) and Pass 2
    (node.codegen), before kernel.args.output_buffers is populated.
    """
    sched_nodes = [
        n for n in node_schedule
        if n is not DisableReduction and n is not EnableReduction
    ]
    node_set = set(sched_nodes)
    live = []
    seen = set()
    for node in sched_nodes:
        for buf in node.get_outputs():
            name = buf.get_name()
            if name in seen or name in V.graph.removed_buffers:
                continue
            buf_node = getattr(buf, "node", None)
            has_mutation = bool(
                buf.get_mutations()
                or (buf_node is not None and buf_node.get_mutation_names())
            )
            is_live = (
                not buf.can_free()
                or has_mutation
                or any(getattr(u, "node", None) not in node_set for u in buf.users)
            )
            if is_live:
                seen.add(name)
                live.append(name)
    if len(live) != 1:
        return None
    return live[0]


def _npu_rsplit_outer_applicable(kernel, *, require_output_binding: bool = True) -> bool:
    """True iff the partial+combine r-axis cross-core split should fire for this
    kernel. Conditions (all required):
      1. Single looped reduction tree (non-persistent, non-cooperative,
         non-mix-order) with INNER or OUTER reduction hint.
      2. Exactly one sum reduction in the schedule (no welford); any fused
         epilogue must be homogeneous (neg / scalar mul / scalar div).
      3. A unique live output buffer can be identified safely.
      4. The non-reduction x-axis size hint product is small enough that
         x-axis splitting under-fills cores, while r >= 2048 and r >= x.
      5. ``ncfg.rsplit_outer`` is enabled (the default).
    """
    if not ncfg.rsplit_outer:
        return False
    if (
        getattr(kernel, "persistent_reduction", False)
        or getattr(kernel, "cooperative_reduction", False)
        or getattr(kernel, "mix_order_reduction", False)
    ):
        return False
    loop_r_trees = [t for t in kernel.range_trees if t.is_reduction and t.is_loop]
    if len(loop_r_trees) != 1:
        return False
    feats = getattr(kernel, "features", None)
    if feats is None:
        return False
    try:
        reduction_hint = feats.get_reduction_hint()
        _sched_nodes = list(feats.scheduler_nodes())

        if reduction_hint not in (ReductionHint.INNER, ReductionHint.OUTER):
            return False
        if len(_sched_nodes) != 1:
            if not _npu_rsplit_epilogue_is_homogeneous(feats):
                return False
    except Exception:
        return False
    rnodes = feats.reduction_nodes()
    if len(rnodes) != 1:
        return False
    rnode = rnodes[0]
    try:
        if is_welford_reduction(rnode.node.data.reduction_type):
            return False
        if rnode.node.data.reduction_type != "sum":
            return False
    except Exception:
        return False

    if require_output_binding and _npu_rsplit_out_binding(kernel) is None:
        return False

    # Decline rsplit for any output dtype not supported by the workspace and
    # combine template (e.g. int64/float64 whose ws_ptr is downcast in the
    # partial kernel, bool where tl.int1 addition wraps 1+1 to 0, complex, or
    # unresolvable dtypes). Let the ordinary single-kernel path run instead.
    try:
        rsplit_out_dtype = kernel._npu_rsplit_out_dtype()
    except Exception:
        return False
    if _npu_rsplit_combine_acc_types(rsplit_out_dtype) is None:
        return False

    total_cores = device_props.get_npu_vector_core_count()
    # x (output) size hint: product of all non-reduction tree numels (invariant
    # before and after _apply_linearize / tree_node_mapping).
    x_hint_product = 1
    for tree in kernel.range_trees:
        if tree.is_reduction or tree.is_loop:
            continue
        try:
            length_hint = V.graph.sizevars.optimization_hint(tree.numel)
        except Exception:
            length_hint = -1
        if not isinstance(length_hint, int) or length_hint <= 0:
            # Can't reason about it — bail out conservatively.
            return False
        x_hint_product *= length_hint

    try:
        rnumel_hint = V.graph.sizevars.optimization_hint(feats.reduction_numel)
    except Exception:
        return False
    if not isinstance(rnumel_hint, int) or rnumel_hint <= 0:
        return False

    # Trigger on the slow OUTER pattern: small output, dominant reduction axis. Small x
    # collapses the x-split to few blocks (autotune favors large XBLOCK), idling most
    # cores while each busy core serially walks the long strided r-axis. r-axis split
    # fills all cores and makes each load a contiguous x-wide burst. For INNER reductions,
    # loads along r are already contiguous bursts, so splitting into two kernels plus a
    # GM workspace only pays off when x alone cannot saturate all vector cores
    # (x < total_cores).
    max_x = (
        total_cores - 1
        if reduction_hint == ReductionHint.INNER
        else total_cores * 256
    )
    if x_hint_product > max_x:
        return False
    if rnumel_hint < 2048:
        return False
    if rnumel_hint < x_hint_product:
        return False

    return True


def _has_upstream_combo_hooks() -> bool:
    """Whether upstream Inductor exposes the 2.15+ ComboKernel extension hooks."""
    from torch._inductor.codegen.triton_combo_kernel import ComboKernel

    return hasattr(TritonScheduling, "_build_combo_kernel") and hasattr(
        ComboKernel, "_codegen_sub_kernel_bodies"
    )


# Dtypes whose pointer argument a noinline device function can legalize below
# Ascend950. Measured on triton-ascend 3.6.0 (910B2): float32, float16, bfloat16,
# int64, int32, int16, int8, uint8, bool all compile; float64 fails MLIR
# compilation. Only float64 is rejected. (rmch P0: the old empty set rejected
# float32 too, contradicting test_generic_static_float_noinline_linearized_dispatch.)
# On Ascend950 (soc >= 260) noinline pointers fail for every dtype;
# _triton_supports_noinline_pointers() gates that SoC out before this table.
_NOINLINE_PTR_OK_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)


def _npu_noinline_ptr_unsupported(dtype) -> bool:
    return dtype not in _NOINLINE_PTR_OK_DTYPES


def _dep_is_unsupported_noinline_ptr(dep) -> bool:
    """True when a dependency has a pointer dtype CANN noinline cannot legalize."""
    try:
        return _npu_noinline_ptr_unsupported(V.graph.get_dtype(dep.name))
    except (AttributeError, RuntimeError, KeyError):
        return False


class NPUNonLinearizedComboKernel(NPUTritonKernel):
    """Emit upstream range headers from construction for generic combo members."""

    _npu_disable_linearize = True


_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


class NPUTritonScheduling(TritonScheduling):
    kernel_type = NPUTritonKernel
    supports_sub_parent_epilogue = False

    def __init__(self, scheduler):
        super().__init__(scheduler)

    def _te_combo_reject_reason(self, nodes):
        if not ncfg.enable_te_combo_kernel:
            return "disabled"
        if device_props.is_a5():
            return "A5 dispatch is not supported"
        if not ncfg.codegen_linearize:
            return "linearize is required"
        if not 2 <= len(nodes) <= ncfg.te_combo_max_members:
            return "member count outside phase-one limit"
        if V.graph.cpp_wrapper:
            return "C++ wrapper is not supported"

        dtypes = []
        block_shapes = []
        output_shapes = []
        all_reads = []
        all_writes = []
        rw_arg_count = 0
        for pn in nodes:
            members = pn.get_nodes()
            if not members or any(n.is_foreach() or n.is_template() for n in members):
                return "foreach and template members are not supported"
            has_reduction = any(n.is_reduction() for n in members)
            if has_reduction and not ncfg.te_combo_allow_reduction:
                return "reduction members need te_combo_allow_reduction"
            numel, rnumel = members[0].group[1]
            if not isinstance(numel, (int, sympy.Integer)) or not isinstance(
                rnumel, (int, sympy.Integer)
            ):
                return "only static member shapes are supported"
            if has_reduction and int(rnumel) <= 1:
                return "degenerate reduction member"
            if not has_reduction and int(rnumel) != 1:
                # Pointwise members are rnumel==1 by construction today; an
                # explicit rejection keeps a future grouping change from
                # silently admitting rnumel>1 non-reduction members into a
                # path whose padding semantics assume no reduction axis.
                return "non-reduction member with rnumel > 1"
            if int(numel) >= 2**31:
                return "oversized static axis needs runtime numel argument"
            if int(rnumel) >= 2**31:
                return "oversized static reduction axis needs runtime numel argument"
            if any(n.group[1] != (numel, rnumel) for n in members):
                return "mixed member shapes"
            block_shapes.append((int(numel), int(rnumel), has_reduction))
            rw = pn.read_writes
            reads = {dep.name for dep in rw.reads}
            writes = {dep.name for dep in rw.writes}
            rw_arg_count += len(rw.reads) + len(rw.writes)
            if reads & writes or getattr(pn, "mutations", None):
                return "mutation or in-place access"
            all_reads.append(reads)
            all_writes.append(writes)
            member_dtypes = set()
            member_output_shapes = set()
            for name in reads | writes:
                try:
                    dtype = V.graph.get_dtype(name)
                    member_dtypes.add(dtype)
                    layout = V.graph.get_buffer(name).get_layout()
                    if not layout.is_contiguous():
                        return "non-contiguous layout"
                    if name in writes:
                        member_output_shapes.add(tuple(layout.size))
                except (AttributeError, RuntimeError, KeyError):
                    return "unknown buffer layout or dtype"
            if len(member_dtypes) != 1:
                return "mixed dtype within member"
            if len(member_output_shapes) != 1:
                return "mixed output shapes within member"
            dtypes.append(next(iter(member_dtypes)))
            output_shapes.append(next(iter(member_output_shapes)))
        if len(set(block_shapes)) != 1 or len(set(output_shapes)) != 1 or len(set(dtypes)) != 1:
            return "mixed shapes or dtypes"
        if any(dtype in (torch.int64, torch.float64) for dtype in dtypes):
            return "dtype requires TE argument conversion"
        for i, writes in enumerate(all_writes):
            if any(writes & (reads | other_writes)
                   for j, (reads, other_writes) in enumerate(zip(all_reads, all_writes))
                   if i != j):
                return "cross-member read/write dependency"
        if rw_arg_count + 1 >= config.combo_kernel_max_num_args:
            return "combined ABI exceeds argument limit"
        if not any(n.is_reduction() for pn in nodes for n in pn.get_nodes()):
            # Estimate UB use for the fixed 256-element tile before codegen;
            # reduction members derive their tile from the formula instead.
            ub_bytes = device_props.get_npu_ub_size_bytes()
            live_vectors = max(len(r) + len(w) for r, w in zip(all_reads, all_writes))
            if 256 * dtypes[0].itemsize * max(2, live_vectors) * 2 > ub_bytes:
                return "estimated UB use exceeds capacity"
        return None

    def _build_combo_kernel(
        self,
        fusion_pns,
        node_schedule_map,
        enable_autotune,
        mixed_sizes,
        per_subkernel_blocks,
        only_gen_src_code,
    ):
        """Build upstream generic combos with the NPU linearize preamble."""
        from .triton_combo_kernel import (
            NPUComboKernel,
            _triton_supports_noinline_pointers,
        )

        if per_subkernel_blocks and not _triton_supports_noinline_pointers():
            # Keep the combo on inline dispatch instead of emitting a device
            # function the backend cannot compile. Demote before constructing
            # NPUComboKernel and its sub-kernels so outer dispatch, higher-dim
            # fallback, and pid_cache agree.
            per_subkernel_blocks = False

        dynamic_numel_nodes = {
            pn: any(
                not isinstance(numel, (int, sympy.Integer))
                for prefix, numel in node_schedule_map[pn].tiling.items()
                if not prefix_is_reduction(prefix)
            )
            for pn in fusion_pns
        }
        if per_subkernel_blocks and any(dynamic_numel_nodes.values()):
            # The current CANN noinline path rejects dynamic generic combos in
            # MLIR. Keep the generic combo, but use its working inline dispatch.
            per_subkernel_blocks = False

        if per_subkernel_blocks and any(
            _dep_is_unsupported_noinline_ptr(dep)
            for pn in fusion_pns
            for dep in pn.read_writes.reads | pn.read_writes.writes
        ):
            # Below Ascend950, CANN legalizes pointer args for float32/float16/
            # bfloat16/int64/int32/int16/int8/uint8/bool on noinline device calls;
            # only float64 fails MLIR compilation (Ascend950 is already demoted
            # by _triton_supports_noinline_pointers above). Keep the generic combo,
            # but use its inline dispatch when any dependency is float64.
            per_subkernel_blocks = False

        kernel = NPUComboKernel(
            triton_kernel_cls=self.kernel_type,
            enable_autotune=enable_autotune,
            mixed_sizes=mixed_sizes,
            per_subkernel_blocks=per_subkernel_blocks,
        )
        for pn in fusion_pns:
            node_info = node_schedule_map[pn]
            free_numels = [
                (prefix, numel)
                for prefix, numel in node_info.tiling.items()
                if not prefix_is_reduction(prefix)
            ]
            has_dynamic_numel = dynamic_numel_nodes[pn]
            has_higher_grid_dim = any(
                prefix in ("y", "z") for prefix, _ in free_numels
            )
            use_upstream_codegen = has_dynamic_numel or (
                not per_subkernel_blocks and has_higher_grid_dim
            )
            if use_upstream_codegen:
                # Generic combos do not yet plumb per-node dynamic numel args
                # through the NPU preamble. Inline dispatch is also x-only,
                # whereas linearized NPU indexing expects a flattened x/y tile.
                # Select the class before construction: range headers are emitted
                # by NPUTritonKernel.__init__, so toggling the flag later is too late.
                triton_kernel_cls = NPUNonLinearizedComboKernel
            else:
                triton_kernel_cls = self.kernel_type
            subkernel = NPUComboKernel.create_triton_kernel(
                node_info.tiling,
                features=node_info.features,
                optimize_mask=not mixed_sizes,
                triton_kernel_cls=triton_kernel_cls,
                tiling_scores=node_info.tiling_scores,
                per_subkernel_blocks=per_subkernel_blocks,
            )
            self.process_kernel(
                kernel.create_sub_kernel(subkernel),
                node_info.node_schedule,
                only_gen_src_code,
            )
        return kernel

    @staticmethod
    def _npu_has_64bit_non_linearizable_member(nodes, effective_per_subkernel_blocks):
        """True if any member both requires 64-bit indexing and cannot linearize
        inside generic ``NPUComboKernel`` (dynamic numel or 2D+ inline dispatch).

        Past 2**31 elements (or unbacked dynamic shapes), non-linearized NPU
        indexing upcasts tile aranges to int64 and doubles UB / miscomputes,
        while generic combos cannot yet linearize dynamic or 2D+ inline
        members. Fall back to standalone ``NPUTritonKernel`` where
        ``force_linearize`` runs safely.
        """
        for pn in nodes:
            members = pn.get_nodes()
            if not members:
                continue
            _, (numel, rnumel) = max(
                members, key=lambda n: int(n.is_reduction())
            ).group
            is_dynamic = not isinstance(numel, (int, sympy.Integer))
            buffer_names = OrderedSet()
            for node in members:
                buffer_names.update(node.get_buffer_names())
                buffer_names.update(node.used_buffer_names())
            try:
                buffers = [V.graph.get_buffer(name) for name in buffer_names]
                needs_64bit = not TritonScheduling.can_use_32bit_indexing(
                    numel * rnumel, buffers
                )
            except Exception:
                needs_64bit = True
                buffers = []
            if not needs_64bit:
                # ``force_linearize`` keys off ``select_index_dtype``, which
                # returns ``tl.int64`` for a 64-bit *element* dtype just as it
                # does past 2**31 elements. Such a member has the linearize
                # structure forced back on after construction, so it cannot be
                # linearized inside the generic combo either and needs the same
                # fallback even though the numel gate says int32 suffices.
                if not any(
                    buf.get_dtype() in (torch.int64, torch.float64)
                    for buf in buffers
                ):
                    continue
                needs_64bit = True
            if is_dynamic:
                return True
            if not effective_per_subkernel_blocks:
                # 1D static tensors stay linearized on NPUTritonKernel (single x
                # axis); multi-dim tensors may tile onto y/z and would require
                # NPUNonLinearizedComboKernel.
                for buf in buffers:
                    try:
                        non_unit_dims = sum(
                            1
                            for s in buf.get_size()
                            if not V.graph.sizevars.statically_known_equals(s, 1)
                        )
                        if non_unit_dims > 1:
                            return True
                    except Exception:
                        return True
        return False

    @classmethod
    def _npu_should_fallback(cls, nodes, per_subkernel_blocks):
        """Keep the NPU fallback when upstream generic combo cannot safely fuse.

        Falls back on:
          1. PyTorch < 2.15 lacking upstream ``_build_combo_kernel`` /
             ``_codegen_sub_kernel_bodies`` hooks (needed by ``NPUComboKernel``).
          2. Members that simultaneously need 64-bit indexing (requiring
             linearize on NPU) and non-linearized upstream combo codegen
             (dynamic shapes or 2D+ inline dispatch).
          3. Mismatched ``max``/``min`` arg-reduction r-axes under effective
             inline dispatch (single shared ``R0_BLOCK`` clamps indices).
        """
        from .triton_combo_kernel import _triton_supports_noinline_pointers

        if not _has_upstream_combo_hooks():
            return True

        effective_per_subkernel_blocks = (
            bool(per_subkernel_blocks) and _triton_supports_noinline_pointers()
        )
        if effective_per_subkernel_blocks:
            for pn in nodes:
                members = pn.get_nodes()
                if members:
                    _, (numel, _) = max(
                        members, key=lambda n: int(n.is_reduction())
                    ).group
                    if not isinstance(numel, (int, sympy.Integer)):
                        effective_per_subkernel_blocks = False
                        break
                if any(
                    _dep_is_unsupported_noinline_ptr(dep)
                    for dep in pn.read_writes.reads | pn.read_writes.writes
                ):
                    effective_per_subkernel_blocks = False
                    break

        if cls._npu_has_64bit_non_linearizable_member(
            nodes, effective_per_subkernel_blocks
        ):
            return True
        if effective_per_subkernel_blocks:
            return False
        return cls._npu_reduction_rnumels_disagree(nodes)

    @staticmethod
    def _npu_reduction_rnumels_disagree(nodes):
        """Whether arg-reduction combo members' r-axes differ in length.

        Handing these combos to upstream ``ComboKernel`` produces one
        ``size_hints`` entry and one shared ``R0_BLOCK`` for the whole kernel:
        ``ComboKernel.select_combo_heuristics`` only keeps the hints of the
        reduction member with the largest x hint. When two reduction members
        have different r-axes, one of them then runs its reduction loop with the
        other's block width, and the index accumulator of ``max``/``min`` is
        clamped to the shorter r-axis. ``values`` stay correct, so only
        ``indices`` are wrong -- silently, with no error.

        Such combos keep using the NPU fallback until per-subkernel block
        arguments are wired up; everything else still delegates upstream, so the
        kernel-count semantics this MR restores are unaffected.
        """
        rnumels = []
        needs_index = False
        for pn in nodes:
            members = pn.get_nodes()
            if not any(n.is_reduction() for n in members):
                continue
            red = max(members, key=lambda n: int(n.is_reduction()))
            _, (_, rnumel) = red.group
            rnumels.append(V.graph.sizevars.simplify(rnumel))
            # ``max``/``min`` go through ArgReduction and also produce in-axis
            # indices (``argmax_with_value`` at the IR level); ``sum``/``mean``
            # only fold to a scalar.
            buf = getattr(getattr(red, "node", None), "data", None)
            if "arg" in str(getattr(buf, "reduction_type", "")):
                needs_index = True
        if len(rnumels) < 2:
            return False
        first = rnumels[0]
        if not any(r != first for r in rnumels[1:]):
            return False
        return needs_index

    def codegen_combo_kernel(self, combo_kernel_node):
        from .triton_combo_kernel import (
            TEComboKernel,
            TEComboSubKernel,
            te_combo_reduction_tile,
        )
        from torch._inductor.codegen.simd import NodeInfo
        from torch._inductor.codegen.triton_combo_kernel import ComboKernel
        from torch._inductor.codegen.simd_kernel_features import NodeScheduleMarker

        nodes = combo_kernel_node.get_subkernel_nodes()
        reason = self._te_combo_reject_reason(nodes)
        if reason is not None:
            log.debug("TE combo rejected: %s", reason)
            if self._npu_should_fallback(nodes, combo_kernel_node.per_subkernel_blocks):
                log.debug("combo has mismatched reduction r-axes, keep NPU fallback")
                self._codegen_combo_fallback(nodes)
            else:
                super().codegen_combo_kernel(combo_kernel_node)
            return

        infos = {}
        for pn in nodes:
            members = pn.get_nodes()
            _, (numel, rnumel) = max(members, key=lambda n: int(n.is_reduction())).group
            schedule = self.generate_node_schedule(members, numel, rnumel)
            features = SIMDKernelFeatures(schedule, numel, rnumel)
            tiling = self.select_tiling(schedule, numel, rnumel)
            infos[pn] = NodeInfo(schedule, tiling, None, numel, rnumel, features, False)

        xblock = 256
        r_block = None
        r_warps = 8
        has_reduction = any(
            info.features.is_reduction() for info in infos.values()
        )

        # The upstream partition heuristic separates long reductions
        # (rnumel > 2048); TE combo admission already bounds members, so
        # reduction partitions skip it and keep same-shape members united.
        partitions = ComboKernel.horizontal_partition(
            nodes, self, infos,
            custom_algorithm=(
                combo_kernel_node.use_custom_partition_algo
                and not any(
                    info.features.is_reduction() for info in infos.values()
                )
            ),
        )
        # Per-partition tile derivation: the admission enforces uniform
        # (numel, rnumel, has_reduction) so the formula inputs are shared,
        # but each partition's member count differs after the split - the
        # x-shrink and the core-utilization check run per partition (a
        # partition whose programs fall below the core count falls back to
        # standalone together with the rest).
        cores = device_props.get_npu_vector_core_count()
        tiles = []
        if has_reduction:
            for partition in partitions:
                info = next(iter(infos[pn] for pn in partition))
                num_load = max(len(pn.read_writes.reads) for pn in partition)
                out_name = next(
                    iter(next(iter(partition)).read_writes.writes)
                ).name
                itemsize = V.graph.get_dtype(out_name).itemsize
                tile = te_combo_reduction_tile(
                    int(info.numel), int(info.rnumel), itemsize, num_load,
                    len(partition),
                )
                if tile is None:
                    # No candidate fits the UB budget / r-trips cap:
                    # standalone kernels remain the only feasible emission.
                    log.debug(
                        "TE combo rejected: no feasible reduction tile"
                    )
                    self._codegen_combo_fallback(nodes)
                    return
                xblock, r_block, r_warps = tile
                programs = len(partition) * -(-int(info.numel) // xblock)
                if programs < cores:
                    log.debug(
                        "TE combo rejected: tile utilization below core "
                        "count (%d programs)", programs,
                    )
                    self._codegen_combo_fallback(nodes)
                    return
                tiles.append((xblock, r_block, r_warps))
        else:
            # Pure-pointwise partitions keep the legacy fixed tile: the zip
            # below must yield one entry per partition or the combo node
            # silently emits nothing.
            tiles = [(xblock, r_block, r_warps)] * len(partitions)
        # Phase one accepts only one free x axis. The admission decision still
        # precedes any node codegen or mark_run, including partition rejection.
        if (
            not partitions
            or sum(map(len, partitions)) != len(nodes)
            or any(
                len(p) < 2
                or len(p) > ncfg.te_combo_max_members
                or any(
                    set(infos[n].tiling) != {"x", "r0_"}
                    or infos[n].tiling != infos[p[0]].tiling
                    for n in p
                )
                for p in partitions
            )
        ):
            log.debug("TE combo rejected: unsupported tiling or partition")
            if self._npu_should_fallback(nodes, combo_kernel_node.per_subkernel_blocks):
                log.debug("combo has mismatched reduction r-axes, keep NPU fallback")
                self._codegen_combo_fallback(nodes)
            else:
                super().codegen_combo_kernel(combo_kernel_node)
            return

        generated = []
        for partition, (xblock, r_block, r_warps) in zip(partitions, tiles):
            combo = TEComboKernel(xblock=xblock, num_warps=r_warps)
            schedules = []
            for slot, pn in enumerate(partition):
                info = infos[pn]
                sub = ComboKernel.create_triton_kernel(
                    info.tiling, info.features, True, TEComboSubKernel
                )
                if info.features.is_reduction():
                    sub._combo_r_blocks = {
                        name: min(int(bound), r_block)
                        for name, bound in info.tiling.items()
                        if name != "x"
                    }
                    sub._combo_r_numel = int(info.rnumel)
                if not sub._npu_linearize or sub.no_x_dim:
                    raise AssertionError("TE combo admission allowed a non-linearized member")
                sub.set_combo_slot(slot, f"local_tile_{slot}")
                combo.create_sub_kernel(sub)
                schedules.append(info.node_schedule)
            for sub, schedule in zip(combo.sub_kernels, schedules):
                # re-permute + linearize preamble is emitted inside
                # codegen_node_schedule_with_kernel, which is the single entry
                # point shared by this path, codegen_node_schedule and upstream's
                # benchmark codegen.
                self.codegen_node_schedule_with_kernel(schedule, sub)

            with V.set_kernel_handler(combo):
                src = combo.codegen_kernel()
            generated.append((src, combo, schedules))

        defined = [
            (self.define_kernel(src, [combo_kernel_node], combo), combo, schedules)
            for src, combo, schedules in generated
        ]
        for kernel_name, combo, schedules in defined:
            self.codegen_comment(combo_kernel_node.snodes, kernel_name)
            for sub, schedule in zip(combo.sub_kernels, schedules):
                with V.set_kernel_handler(sub):
                    for node in NodeScheduleMarker.only_nodes(schedule):
                        node.mark_run()
                V.graph.removed_buffers |= sub.removed_buffers
                V.graph.inplaced_to_remove |= sub.inplaced_to_remove
            combo.call_kernel(kernel_name)
        self.free_buffers_in_scheduler()

    def _codegen_combo_fallback(self, nodes):
        # The scheduler queues frees for the whole foreach node before calling
        # us. Standalone codegen frees after each kernel, so keep those frees
        # pending until every member has been launched.
        pending_frees = self.scheduler.buffer_names_to_free.copy()
        self.scheduler.buffer_names_to_free.clear()
        try:
            for node in nodes:
                self.codegen_node(node)
        finally:
            self.scheduler.buffer_names_to_free.update(pending_frees)
        self.free_buffers_in_scheduler()

    # NOTE: ``benchmark_combo_kernel`` is deliberately NOT overridden.  The
    # upstream benchmark and (after #47844) the TE-reject final codegen both
    # reach ``_build_combo_kernel``; using one construction path keeps their
    # dispatch semantics aligned.  The benchmark's generic ComboKernel needs
    # the NPU preamble independently of the final TE-reject routing.
    def create_kernel_choices(
        self, kernel_features, kernel_args, kernel_kwargs, *, allow_tma_variants=False
    ):
        """Override to always use NPUTritonKernel.

        Upstream ``add_multi_kernel_choices`` marks every returned genuine
        candidate with ``_in_multi_kernel = True`` only in newer PyTorch
        (verified on 2.16); the 2.13 implementation returns the same candidate
        list without the marker. Normalize that membership fact on the actual
        returned choices so candidate-only layout handling does not depend on
        the torch version. A single choice (MK disabled, singleton, or no
        persistent/cooperative sibling) stays unmarked, matching the newer
        upstream contract.
        """
        kernel = self.kernel_type(*kernel_args, **kernel_kwargs)
        if config.triton.multi_kernel:
            choices = self.add_multi_kernel_choices(
                kernel, kernel_args, dict(kernel_kwargs)
            )
            if len(choices) > 1:
                for choice in choices:
                    choice._in_multi_kernel = True
            return choices
        return [kernel]

    def _npu_writes_permuted_output(self, node):
        """True iff `node` writes an output buffer with a non-contiguous,
        permuted stride — the layout signature of a transpose/permute store.

        This is the fuse-time characteristic of the T5 position-bias backward
        scatter kernel: a softmax-bw + sum(0) reduction (producer, writes a
        CONTIGUOUS [H,Sq,Sk] buffer) is horizontally/vertically fused with the
        permute+where+index_put consumer, which writes the SAME data through a
        permuted view [Sq,Sk,H] stride [S,1,S**2]. Once fused into one kernel
        the permuted write becomes a div/mod scatter store (every cache line
        only 1/H utilized) and dominates runtime ~8x over the equivalent
        unfused path (contiguous reduction + a cheap permuted copy).

        Detect it structurally from the output Layout: a stride vector that is
        NOT a descending contiguous chain (i.e. some inner dim does not have
        the smallest stride) means the store is permuted. Available at fuse
        time (no kernel body needed). Symbolic strides are compared via the
        sizevar optimization hints so dynamic shapes are handled.
        """
        sizevars = V.graph.sizevars
        scheduler = self.scheduler
        name_to_buf = getattr(scheduler, "name_to_buf", {})
        for sub in node.get_nodes():
            rw = getattr(sub, "read_writes", None)
            if rw is None:
                continue
            for dep in rw.writes:
                buf = name_to_buf.get(dep.name)
                ir_node = getattr(buf, "node", None) if buf is not None else None
                if ir_node is None:
                    continue
                try:
                    layout = ir_node.get_layout()
                    strides = list(layout.stride)
                    sizes = list(layout.size)
                except Exception:
                    continue
                if len(strides) < 2:
                    continue
                # Hint-evaluate the symbolic strides; collapse size-1 dims
                # (their stride is arbitrary and must not flag a permute).
                pairs = [
                    (int(sizevars.optimization_hint(st)), int(sizevars.optimization_hint(sz)))
                    for st, sz in zip(strides, sizes)
                ]
                eff = [st for st, sz in pairs if sz != 1]
                if len(eff) < 2:
                    continue
                # Contiguous (row-major) layout has strictly descending strides
                # with the innermost == 1. A permuted store breaks that order.
                if eff[-1] != 1 or any(eff[i] < eff[i + 1] for i in range(len(eff) - 1)):
                    return True
        return False

    def can_fuse(self, node1, node2):
        """Gate fusion on the *combined read (load) count*, not just node count.

        The upstream caps (max_fusion_size, realize_opcount_threshold,
        realize_acc_reads_threshold) all measure either the number of scheduler
        nodes or the read count of a *single* node. None of them bound the
        loads of the FUSED kernel. The T5 position-bias backward exposes this:
        many independent softmax-backward subgraphs share the same attention
        operands and all reduce into one [H,Sq,Sk] buffer, so the scheduler
        horizontally fuses them. Each subgraph is a tiny node (2-3 read deps),
        so every per-node cap passes — yet 8 fused nodes produce a kernel with
        ~20 input pointers and ~86 loads, whose ~700-line body makes bishengir
        compile time explode.

        We add a backend gate: once the union of read dependencies across the
        would-be-fused node set exceeds NPU_MAX_FUSED_READS, refuse the fuse.
        This bounds the per-kernel load count directly (read deps are
        monotonic with emitted loads), splitting the monster into several
        small kernels each fast to compile. Gated by NPU_MAX_FUSED_READS
        (default 24; set 0 / unset-high to disable). Fusion is a pure perf
        heuristic, so refusing here never affects correctness.
        """
        if not super().can_fuse(node1, node2):
            return False

        # Don't constrain templates (matmul/attention prologue-epilogue fusion)
        # — those are handled by their own heuristics and aren't the blowup.
        for n in (node1, node2):
            if any(sub.is_template() for sub in n.get_nodes()):
                return True

        # Permuted-store guard (no_fuse_permuted_store, default on). Refuse to fuse a
        # reduction producer with a consumer writing a permuted output: fusing collapses
        # the permuted copy into a div/mod scatter store that dominates runtime (T5
        # position-bias bwd ~8x). Kept separate, the reduction stays a contiguous burst
        # and the permute is a cheap copy. Pure perf heuristic — never affects correctness.
        if ncfg.no_fuse_permuted_store:
            has_reduction = any(
                sub.is_reduction()
                for n in (node1, node2)
                for sub in n.get_nodes()
            )
            if has_reduction and (
                self._npu_writes_permuted_output(node1)
                or self._npu_writes_permuted_output(node2)
            ):
                from torch._inductor.scheduler import WhyNoFuse
                WhyNoFuse(node1, node2)(
                    "NPU: refusing reduction+permuted-store fuse (scatter store)"
                )
                return False

        max_reads = ncfg.max_fused_reads
        if max_reads <= 0:
            return True

        read_names = set()
        for n in (node1, node2):
            for sub in n.get_nodes():
                rw = getattr(sub, "read_writes", None)
                if rw is None:
                    continue
                for dep in rw.reads:
                    read_names.add(dep.name)

        if len(read_names) > max_reads:
            from torch._inductor.scheduler import WhyNoFuse
            WhyNoFuse(node1, node2)(
                "NPU: combined read count %d exceeds NPU_MAX_FUSED_READS=%d",
                len(read_names),
                max_reads,
            )
            return False
        return True

    # SIMDScheduling binds can_fuse_vertical/can_fuse_horizontal = can_fuse as CLASS-BODY
    # aliases pointing at SIMDScheduling.can_fuse, so overriding can_fuse here does NOT
    # redirect them. The Scheduler dispatches through those two, so without re-binding our
    # gate is never consulted. Re-alias both to this subclass's can_fuse.
    can_fuse_vertical = can_fuse
    can_fuse_horizontal = can_fuse

    # --- multi-stage reduction codegen (derived iteration trees) -----------
    #
    # Two upstream entry points build a kernel out of derived iteration
    # families, and BOTH have to enter the same non-linearize scope:
    #
    #   codegen_staged_reduction -- FusedStagedReduction (staged / sub-parent)
    #       from torch 2.14 on. On the torch builds where
    #       FusedNestedReductions is a subclass of FusedStagedReduction this
    #       hook also carries the nested-reduction node.
    #   codegen_nested_reduction -- the standalone nested-reduction hook, which
    #       exists on the torch builds that dispatch FusedNestedReductions
    #       through it (torch >= 2.13). Covering only the staged hook leaves
    #       those nested kernels compiling with self._npu_linearize=True, which
    #       drops the derived r-tree definitions and dies in the Triton
    #       compiler with "NameError: r0_1 is not defined" (reviewer repro on
    #       the mainline test_nested_reduction_inner_hint.py).
    #
    # Either way the kernels carry derived iteration trees whose tile geometry
    # (block_size = R0_BLOCK//factor) conflicts with the NPU linearize model
    # (one fixed R0_BLOCK tile per r-slot) and with the 40-core group-dispatch
    # prologue (which reads <x>_blocks variables that only the linearize header
    # path populates; these paths never run _apply_linearize). They are also
    # outside every other linearize-mode dependency (no
    # codegen_node_schedule_with_kernel, no index_vars_per_node). They run in
    # the upstream kernel form instead: regular header/indexing with
    # grid = block count and one tile per program (all-blocks-parallel
    # dispatch), which the Ascend backend schedules across cores natively.
    def _npu_codegen_derived_tree_reduction(self, hook, node, *args, **kwargs):
        import torch_npu._inductor.triton_experimental.codegen.triton as _npumod

        # Resolve the parent explicitly: on torch versions without the hook this
        # override is unreachable (the scheduler never dispatches to it, and the
        # builds that keep the nested stage private dispatch it through
        # codegen_staged_reduction), but a future/incorrect caller gets a clear
        # message instead of a bare
        # `AttributeError: 'super' object has no attribute ...`.
        parent = getattr(super(), hook, None)
        if parent is None:
            raise NotImplementedError(
                f"{hook} requires a newer torch (running torch "
                f"{torch.__version__})"
            )

        # ContextVar token: isolates the scope from any concurrent
        # torch.compile in another thread and restores the enclosing scope on
        # exit (including nested calls -- one hook can dispatch into the other)
        # instead of stashing a boolean. NPUTritonKernel.__init__ snapshots the
        # same ContextVar for the linearize decision and the int64 fail-closed
        # guard, so staged and nested kernels share one definition of "staged".
        _token = _npumod._npu_force_nonlinearize.set(True)
        try:
            return parent(node, *args, **kwargs)
        finally:
            _npumod._npu_force_nonlinearize.reset(_token)

    def codegen_staged_reduction(self, node, *args):
        return self._npu_codegen_derived_tree_reduction(
            "codegen_staged_reduction", node, *args
        )

    def codegen_nested_reduction(self, node, *args):
        return self._npu_codegen_derived_tree_reduction(
            "codegen_nested_reduction", node, *args
        )

    def codegen_node_schedule(self, kernel_features: SIMDKernelFeatures):
        """
        2.7.1: codegen_node_schedule receives SIMDKernelFeatures instead of
        (node_schedule, buf_accesses, numel, reduction_numel).
        """
        node_schedule = kernel_features.node_schedule

        tiling = self.select_tiling(
            node_schedule, kernel_features.numel, kernel_features.reduction_numel
        )

        def _codegen_kernels(allow_rsplit: bool):
            ks = self.create_kernel_choices(
                kernel_features, [tiling], {"features": kernel_features}
            )
            for k in ks:
                k._npu_allow_rsplit = allow_rsplit and len(ks) == 1
                self.codegen_node_schedule_with_kernel(node_schedule, k)
            return ks

        def _finalize_kernels(ks):
            MultiKernel.merge_workspaces_inplace(ks)
            for k in ks:
                with V.set_kernel_handler(k):
                    # Defer strict_fp64's raise in codegen_kernel() so the
                    # error uses the descriptive name from define_kernel().
                    k._npu_fp64_strict_deferred = True
                    src_code = k.codegen_kernel()
                kernel_name = self.define_kernel(src_code, node_schedule, k)
                log.debug("Generating kernel code with kernel_name: %s", kernel_name)
                # Strict mode is fatal with the descriptive name; the default
                # warning is emitted when the kernel module loads through
                # cached_autotune, which also covers FX graph cache hits.
                _check_fp64_downcast(
                    getattr(k, "_npu_fp64_downcast_args", {}),
                    kernel_name,
                    getattr(k, "_npu_demoted_fp64_ops", False),
                    warn=False,
                )
                k.kernel_name = kernel_name

        kernels = _codegen_kernels(allow_rsplit=True)
        # r-axis cross-core split was decided before Pass 2 codegen so masks,
        # loops, and workspace stores were emitted natively without source
        # rewriting. Pair it with the combine kernel below.
        rsplit_kernel = (
            kernels[0]
            if len(kernels) == 1 and getattr(kernels[0], "npu_rsplit_partial", False)
            else None
        )

        # Combine source + launch info are PREPARED before any kernel is
        # registered. _npu_prepare_rsplit_combine builds the template and the
        # launch descriptor but registers nothing, so a bailout here leaves no
        # partial kernel behind: a discarded partial never reaches
        # define_kernel, hence never reaches the wrapper's compile path, and a
        # compile or load failure of a kernel nobody launches can no longer
        # break the single-kernel fallback.
        prepared_combine = None
        if rsplit_kernel is not None:
            prepared_combine = self._npu_prepare_rsplit_combine(rsplit_kernel)
            if prepared_combine is None:
                # Never launch the partial kernel alone: it wrote only to
                # ws_ptr and left the real output unwritten. Discard the
                # unregistered partial and re-codegen a clean single-kernel
                # choice with rsplit disabled.
                log.debug(
                    "[NPU] rsplit combine could not be prepared after Pass 2; "
                    "re-codegening single-kernel path with rsplit disabled"
                )
                rsplit_kernel = None
                kernels = _codegen_kernels(allow_rsplit=False)

        # Registration order is unchanged: partial first, combine second.
        _finalize_kernels(kernels)

        combine_info = None
        if rsplit_kernel is not None:
            combine_info = self._npu_register_rsplit_combine(
                prepared_combine, node_schedule, rsplit_kernel
            )

        final_kernel: Any
        if len(kernels) > 1:
            final_kernel = MultiKernel(kernels)
        else:
            (final_kernel,) = kernels

        with V.set_kernel_handler(final_kernel):
            for node in kernel_features.scheduler_nodes():
                node.mark_run()

        self.codegen_comment(node_schedule)
        if rsplit_kernel is not None and combine_info is not None:
            self._npu_call_rsplit_kernels(rsplit_kernel, combine_info)
        else:
            final_kernel.call_kernel(final_kernel.kernel_name)

        if config.nan_asserts:
            final_kernel.codegen_nan_check()
        if config.warn_mix_layout:
            final_kernel.warn_mix_layout(kernels[0].kernel_name)

        V.graph.removed_buffers |= final_kernel.removed_buffers
        V.graph.inplaced_to_remove |= final_kernel.inplaced_to_remove

        if (
            V.graph.wrapper_code.supports_intermediate_hooks
            and config.generate_intermediate_hooks
        ):
            live_outs = kernels[0].args.live_output_buffers()
            for node in kernel_features.scheduler_nodes():
                name = node.get_name()
                if name not in live_outs:
                    continue
                assert node.node is not None
                origin_node = node.node.get_origin_node()
                if origin_node is not None:
                    counters["inductor"]["intermediate_hooks"] += 1
                    V.graph.wrapper_code.writeline(
                        f"run_intermediate_hooks({origin_node.name!r}, {name})"
                    )

        self.free_buffers_in_scheduler()

    def _npu_prepare_rsplit_combine(self, partial):
        """Build the combine kernel source + launch descriptor for the r-axis
        split, WITHOUT registering anything.

        The combine reads the per-core partials workspace[total_thread, x_total]
        and sums over the total_thread axis into the real output[x_total]. This
        is a tiny static OUTER reduction (reduce dim == total_thread == the vector
        core count), so
        its loads are fully contiguous and it never hits the dynamic-mask
        non-linearization. The shape is fixed, so it is a literal templated
        kernel.

        This function must stay free of side effects on the wrapper: it is
        called before the partial kernel is defined precisely so that a None
        return can discard the partial before it enters the wrapper's compile
        path. Registration happens afterwards in
        ``_npu_register_rsplit_combine``.

        Returns a dict carrying the source and the info needed to launch it, or
        None when this split cannot be combined (missing workspace, no output
        binding, or an output dtype the template does not support).
        """
        ws = getattr(partial, "npu_rsplit_ws", None)
        if ws is None:
            return None
        ws_name, ws_offset, x_total, ws_dtype = ws
        total_cores = device_props.get_npu_vector_core_count()

        # Real output buffer (outer graph name) + its inner arg name.
        binding = _npu_rsplit_out_binding(partial)
        if binding is None:
            return None
        out_outer = binding[0]
        # The combine loads the (possibly fp32) workspace and stores the real
        # output, whose dtype follows the graph buffer, not the workspace.
        try:
            out_dtype = V.graph.get_dtype(out_outer)
        except Exception:
            out_dtype = ws_dtype

        # x_total as an int when static (the common case); else symbolic name.
        x_numel_expr = sympy.Integer(1)
        for tree in partial.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            x_numel_expr = x_numel_expr * tree.numel
        x_total_hint = V.graph.sizevars.optimization_hint(x_numel_expr)

        combine_name = str(Placeholder.KERNEL_NAME)
        desc_name = str(Placeholder.DESCRIPTIVE_NAME)
        # x size hint for the heuristic; r is the static core count.
        size_hints = {"x": int(x_total_hint), "r0_": total_cores}
        from torch._inductor.codegen.triton_utils import _type_of
        ws_star = _type_of(ws_dtype)  # e.g. "*fp32"
        out_star = _type_of(out_dtype)  # e.g. "*bf16"
        acc_types = _npu_rsplit_combine_acc_types(out_dtype)
        if acc_types is None:
            log.debug(
                "[NPU] rsplit combine: unsupported output dtype %s", out_dtype
            )
            return None
        acc_tl, store_tl, acc_zero = acc_types
        # Narrow back to the output dtype on store when the accumulator is
        # wider (fp32 accumulator for an fp16/bf16 output). 64-bit outputs are
        # declined outright by the shared dtype allowlist before the combine is
        # built: this meta bypasses the signature downcast loop in
        # codegen_kernel, so a 64-bit pointer here could not be handled by
        # _wrap_launcher_with_downcast and must never reach this template.
        store_val = "tmp2" if store_tl == acc_tl else f"tmp2.to({store_tl})"
        # Build the combine-kernel attrs config directly (config_of() resolves alignment
        # via scheduler.name_to_buf, but our "in_ptr0"/"out_ptr0" aren't real graph buffers).
        # Mark pointers (0,1) and static xnumel (2) 16-divisible: workspace+output are
        # fresh aligned allocations and xnumel is a multiple of 16. r0_numel (3) is the
        # constexpr core count.
        div16 = [0, 1]
        if int(x_total_hint) % 16 == 0:
            div16.append(2)
        if IS_TRITON_36_PLUS:
            # triton-ascend >= 3.6 (vendored core >= 3.5.0): AttrsDescriptor is removed;
            # configs entries are plain dicts keyed by (arg_idx,) with
            # [["tt.divisibility", 16]] payloads, consumed by triton's
            # ASTFunction.deserialize. Mirrors torch AttrsDescriptorWrapper's dict branch.
            combine_attrs = {(i,): [["tt.divisibility", 16]] for i in div16}
        else:
            # triton-ascend 3.2.x: V2 AttrsDescriptor object.
            from triton.compiler.compiler import AttrsDescriptor
            combine_attrs = AttrsDescriptor.from_dict({
                "arg_properties": {"tt.divisibility": tuple(div16), "tt.equal_to": ()},
                "cls": "AttrsDescriptor",
            })
        triton_meta = {
            "signature": {
                "in_ptr0": ws_star,
                "out_ptr0": out_star,
                "xnumel": "i32",
                "r0_numel": "i32",
            },
            "device": DeviceProperties.create(V.graph.get_current_device_or_throw()),
            "constants": {"r0_numel": total_cores},
            "mix_mode": "aiv",
            "configs": [combine_attrs],
        }
        inductor_meta = {
            "grid_type": "Grid1D",
            "autotune_hints": set(),
            "kernel_name": desc_name,
            "mutated_arg_names": [],
            "optimize_mem": V.graph.is_inference or V.graph.is_backward,
            "no_x_dim": False,
            "num_load": 1,
            "num_store": 1,
            "num_reduction": 1,
            "atomic_add_found": False,
            "npu_num_x_nodes": 1,
            **partial.inductor_meta_common(),
        }

        # Oversized block counts: a literal >= 2^31 types as uint32 in [2^31, 2^32) and poisons
        # the div/mod dispatch chain with signedness errors; alias the i64
        # runtime arg instead (x_total_hint is the sole x axis here).
        x0numel_def = (
            "x0numel = xnumel"
            if int(x_total_hint) >= 2**31
            else f"x0numel = {int(x_total_hint)}"
        )
        pre_loop_lines = [
            x0numel_def,
            "real_block_x0 = x0numel if x0numel <= XBLOCK else XBLOCK",
            "x0_blocks = (x0numel + real_block_x0 - 1) // real_block_x0",
        ]
        if device_props.is_a5():
            dispatch = """    group_size = 1
    group_base = group_id"""
            inductor_meta["npu_dispatch_recipe"] = {
                "lines": pre_loop_lines,
                "factors": ["x0_blocks"],
            }
        else:
            dispatch = """    group_size = x0_blocks // total_thread
    group_tail = x0_blocks % total_thread
    group_base = group_id * group_size + group_tail
    if group_id < group_tail:
        group_size = group_size + 1
    if group_id < group_tail:
        group_base = group_id * group_size"""

        imports = TritonKernel.gen_common_triton_imports() + partial.gen_triton_ext_imports()
        src = f'''
{imports}
@npu_triton_heuristics.reduction(
    size_hints={size_hints!r},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={triton_meta!r},
    inductor_meta={inductor_meta!r}
)
@triton.jit
def {combine_name}(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    total_thread = {total_cores}
    group_id = tl.program_id(0)
    xnumel = {int(x_total_hint)}
    x0numel : tl.constexpr = {int(x_total_hint)}
    real_block_x0 : tl.constexpr = x0numel if x0numel <= XBLOCK else XBLOCK
    x0_blocks : tl.constexpr = (x0numel + real_block_x0 - 1) // real_block_x0
{dispatch}
    for i in range(group_size):
        x0offset = (group_base + i) * real_block_x0
        x0index = x0offset + tl.arange(0, real_block_x0)[None, :]
        x0 = x0index
        x0mask = x0index < x0numel
        _acc = tl.full([R0_BLOCK, real_block_x0], {acc_zero}, {acc_tl})
        for r0_offset in range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + tl.arange(0, R0_BLOCK)[:, None]
            r0_mask = r0_index < r0_numel
            tmp0 = tl.load(in_ptr0 + (x0 + {int(x_total_hint)}*r0_index), r0_mask & x0mask, eviction_policy='evict_first', other={acc_zero}).to({acc_tl})  # noqa: B950
            tmp1 = _acc + tmp0
            _acc = tl.where(r0_mask & x0mask, tmp1, _acc)
        tmp2 = tl.sum(_acc, 0)[None, :]
        tl.store(out_ptr0 + (x0), {store_val}, x0mask)
'''
        return {
            "src": src,
            "ws_name": ws_name,
            "ws_offset": ws_offset,
            "out_outer": out_outer,
            "x_total_hint": int(x_total_hint),
            "total_cores": total_cores,
            "ws_dtype": ws_dtype,
            "out_dtype": out_dtype,
            "triton_meta": triton_meta,
        }

    def _npu_register_rsplit_combine(self, prepared, node_schedule, partial):
        """Register the prepared combine kernel with the wrapper and return the
        launch descriptor.

        Called only after the partial kernel has been defined, so the two
        kernels keep their original registration order (partial, then combine)
        and the launch order in ``_npu_call_rsplit_kernels`` is unchanged.
        """
        combine_info = dict(prepared)
        src = combine_info.pop("src")
        combine_info["kernel_name"] = self.define_kernel(src, node_schedule, partial)
        return combine_info

    def _npu_call_rsplit_kernels(self, partial, combine_info):
        """Emit the two-stage launch into the wrapper:
            alloc workspace
            partial(... , ws)        # writes per-core partials
            combine(ws, real_out)    # sums partials -> real output
            free workspace
        We bypass each kernel's auto alloc/dealloc (which would free the
        workspace between the two launches) and manage it once around both.
        """
        wrapper = V.graph.wrapper_code
        wrapper.write_triton_header_once()

        # Partial launch args (includes the workspace outer_name + real output,
        # the latter unused by the partial but harmless).
        _, p_call_args, _, p_arg_types = partial.args.python_argdefs()
        partial.add_numel_to_call_args(partial.kernel_name, p_call_args, p_arg_types)

        # Allocate workspace(s) once, before the partial.
        for wsarg in partial.args.workspace_args:
            wrapper.generate_workspace_allocation(wsarg)

        wrapper.generate_kernel_call(
            partial.kernel_name,
            p_call_args,
            triton=True,
            arg_types=p_arg_types,
            triton_meta=partial.triton_meta,
        )

        # Combine launch: explicit args [ws_ptr, real_out, xnumel, r0_numel].
        ws_outer = None
        for wsarg in partial.args.workspace_args:
            if wsarg.inner_name == combine_info["ws_name"]:
                ws_outer = wsarg.outer_name
                break
        if ws_outer is None and partial.args.workspace_args:
            ws_outer = partial.args.workspace_args[0].outer_name
        c_call_args = [
            ws_outer,
            combine_info["out_outer"],
            combine_info["x_total_hint"],
            combine_info["total_cores"],
        ]
        c_arg_types = [
            combine_info["ws_dtype"],
            combine_info["out_dtype"],
            int,
            int,
        ]
        wrapper.generate_kernel_call(
            combine_info["kernel_name"],
            c_call_args,
            triton=True,
            arg_types=c_arg_types,
            triton_meta=combine_info["triton_meta"],
        )

        # Free workspace(s) once, after the combine.
        for wsarg in reversed(partial.args.workspace_args):
            wrapper.generate_workspace_deallocation(wsarg)

    def _expand_divmod_nodes(self, kernel, matcher):
        """Expand FloorDiv/Mod patterns on single-node trees into sub-nodes.

        When a single tree node y0 appears in body expressions as both
        (y0 // D) and (y0 % D), split it into two sub-nodes:
          inner (divisor=1, length=D)
          outer (divisor=D, length=numel/D)
        and replace the div/mod in the body text with the new variables.
        """
        from torch._inductor.utils import DeferredLineBase

        def _line_text(line):
            if isinstance(line, str):
                return line
            if isinstance(line, DeferredLineBase):
                return line.line
            return ""

        for tree in kernel.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            free_nodes = [
                n for n in tree.nodes.values()
                if n.name not in tree.tree_node_mapping
            ]
            if len(free_nodes) < 1:
                continue

            # For pointwise kernels, body is empty at this stage.
            # Load/store code is in kernel.loads, kernel.compute, kernel.stores, kernel.suffix.
            all_lines = list(kernel.body._lines)
            for buf in (kernel.indexing_code, kernel.loads, kernel.compute, kernel.stores, kernel.suffix):
                if hasattr(buf, '_lines'):
                    all_lines.extend(buf._lines)
            body_text = "\n".join(_line_text(line) for line in all_lines)

            # Find a free node appearing as both FloorDiv(node, D) and
            # ModularIndexing(node, 1, D) — a merged axis re-split into a (D, length/D)
            # sub-grid (div/mod scatter load). Don't hand-write the version-dependent div/
            # mod spelling; RENDER each candidate via the texpr printer + substring-match.
            # Divisors come structurally from the length's factors (handles dynamic s17*s20).
            sizevars = V.graph.sizevars
            from torch.utils._sympy.functions import FloorDiv as SympyFloorDiv

            def _candidate_divisors(length):
                cands = []
                if isinstance(length, (int, sympy.Integer)):
                    L = int(length)
                    if L > 2:
                        # Keep ascending order for the first-match search below.
                        cands.extend(map(sympy.Integer, sympy.divisors(L)[1:-1]))
                else:
                    # Symbolic: each proper sub-product of the Mul factors.
                    factors = list(sympy.Mul.make_args(length))
                    if len(factors) >= 2:
                        cands.extend(factors)
                return cands

            node = node_name = divisor_sym = None
            div_token = mod_token = mod_token2 = None
            outer_length = None
            for candidate in free_nodes:
                sym = sympy.Symbol(candidate.name)
                found = False
                for D in _candidate_divisors(candidate.length):
                    ol = SympyFloorDiv(candidate.length, D)
                    if not sizevars.statically_known_equals(D * ol, candidate.length):
                        continue
                    # Render the exact tokens the body would contain via the
                    # same printer (rename_indexing maps size symbols -> ks args).
                    dtok = texpr(kernel.rename_indexing(SympyFloorDiv(sym, D)))
                    mtok = texpr(kernel.rename_indexing(ModularIndexing(sym, sympy.Integer(1), D)))
                    if dtok in body_text and mtok in body_text:
                        node, node_name, divisor_sym = candidate, candidate.name, D
                        div_token, mod_token = dtok, mtok
                        mod_token2 = f"({mtok})"
                        outer_length = ol
                        found = True
                        break
                if found:
                    break
            if node is None:
                continue

            # Create two new sub-nodes relative to the original node's divisor
            # inner: same base divisor as node, length = divisor_sym
            # outer: divisor = node.divisor * divisor_sym, length = node.length / divisor_sym
            inner_entry = tree.lookup(node.divisor, divisor_sym)
            outer_entry = tree.lookup(node.divisor * divisor_sym, outer_length)

            if inner_entry.name == node_name or outer_entry.name == node_name:
                continue

            inner_name = inner_entry.name
            outer_name = outer_entry.name

            # Map original node
            node_expr = sympy.Symbol(inner_name) + divisor_sym * sympy.Symbol(outer_name)
            tree.tree_node_mapping[node_name] = node_expr
            pattern = f"{node_name} = {node_name}index"
            matcher[pattern] = f"{node_name} = {node_expr}"

            # Text replacement in all code buffers. `div_token` is the exact
            # floor-div substring matched above (either `(node // D)` or
            # `div_floor_integer(node,  D)`), so both forms are rewritten to the
            # new outer sub-node name.

            def _replace_in_buffer(buf):
                new_lines = []
                for line in buf._lines:
                    text = _line_text(line)
                    if not text:
                        new_lines.append(line)
                        continue
                    new_text = text.replace(div_token, outer_name)
                    new_text = new_text.replace(mod_token2, inner_name)
                    new_text = new_text.replace(mod_token, inner_name)
                    if new_text != text:
                        if isinstance(line, DeferredLineBase):
                            new_lines.append(line._new_line(new_text))
                        else:
                            new_lines.append(new_text)
                    else:
                        new_lines.append(line)
                buf._lines = new_lines

            _replace_in_buffer(kernel.body)
            for buf in (kernel.indexing_code, kernel.loads, kernel.compute, kernel.stores, kernel.suffix):
                if hasattr(buf, '_lines'):
                    _replace_in_buffer(buf)

            # Mark tree as expanded so _collapse_rowmajor_xtrees skips it
            tree._divmod_expanded = True

    def _collapse_rowmajor_xtrees(self, kernel, matcher):
        from torch._inductor.utils import DeferredLineBase

        def _line_text(line):
            if isinstance(line, str):
                return line
            if isinstance(line, DeferredLineBase):
                return line.line
            return ""

        for tree in kernel.range_trees:
            if tree.is_reduction or tree.is_loop:
                continue
            if getattr(tree, '_divmod_expanded', False):
                continue
            free_nodes = [
                n for n in tree.nodes.values()
                if n.name not in tree.tree_node_mapping
            ]
            if len(free_nodes) < 2:
                continue

            # Don't collapse if load addresses have a stride gap between x-nodes.
            # E.g. x0 + 768*r + 98304*x1: collapsing x0,x1 into x3 would require
            # mod/div to recover x0,x1 from x3 in the address computation.
            if kernel.inside_reduction:
                all_lines = list(kernel.body._lines)
                for buf in (kernel.indexing_code, kernel.loads, kernel.compute, kernel.stores):
                    if hasattr(buf, '_lines'):
                        all_lines.extend(buf._lines)
                body_text = "\n".join(_line_text(line) for line in all_lines)
                # Check if any reduction variable appears between x-node references
                # in a load/store address (indicates stride gap)
                has_stride_gap = False
                for n in free_nodes:
                    # If a node's stride in the address != product of inner lengths,
                    # there's a gap (reduction dim interleaved)
                    coeff_pattern = f"*{n.name}"
                    if coeff_pattern in body_text:
                        has_stride_gap = True
                        break
                if has_stride_gap:
                    continue

            # Path A: all lengths static — original collapse logic
            if all(
                isinstance(n.divisor, (int, sympy.Integer))
                and isinstance(n.length, (int, sympy.Integer))
                for n in free_nodes
            ):
                free_nodes.sort(key=lambda n: int(n.divisor))
                ok = int(free_nodes[0].divisor) == 1
                if ok:
                    expected = 1
                    for n in free_nodes:
                        if int(n.divisor) != expected:
                            ok = False
                            break
                        expected *= int(n.length)
                    if ok and not V.graph.sizevars.statically_known_equals(
                        sympy.Integer(expected), tree.numel
                    ):
                        ok = False
                if not ok:
                    continue
                flat_entry = tree.lookup(sympy.Integer(1), tree.numel)
                if flat_entry.name in {n.name for n in free_nodes}:
                    continue
                if flat_entry.name in tree.tree_node_mapping:
                    continue
                flat_sym = flat_entry.symbol()
                for n in free_nodes:
                    d = int(n.divisor)
                    L = int(n.length)
                    if d == 1 and L == int(tree.numel):
                        text = str(flat_sym)
                    elif d == 1:
                        text = f"({flat_sym} % {L})"
                    elif d * L == int(tree.numel):
                        text = f"({flat_sym} // {d})"
                    else:
                        text = f"(({flat_sym} // {d}) % {L})"
                    tree.tree_node_mapping[n.name] = _FlatMapExpr(
                        text, [flat_sym]
                    )
                    pattern = f"{n.name} = {n.name}index"
                    matcher[pattern] = f"{n.name} = {text}"
                continue

            # Path B: a flat node already exists among free_nodes (divisor=1,
            # length=numel) and the remaining nodes form a row-major
            # decomposition with static divisors. This handles the common
            # BERT pattern where a pos-embedding broadcast creates x0(N) +
            # x1(B) alongside the flat x3(B*N), all with dynamic B.
            if not all(isinstance(n.divisor, (int, sympy.Integer)) for n in free_nodes):
                continue
            # Find the existing flat node: divisor=1, length=tree.numel
            flat_node = None
            for n in free_nodes:
                if int(n.divisor) == 1 and V.graph.sizevars.statically_known_equals(
                    n.length, tree.numel
                ):
                    flat_node = n
                    break
            if flat_node is None:
                continue
            others = [n for n in free_nodes if n is not flat_node]
            if len(others) < 1:
                continue
            # Verify others form a contiguous row-major chain:
            # sorted by divisor, divisor[0]=1, divisor[i+1]=divisor[i]*length[i]
            others.sort(key=lambda n: int(n.divisor))
            if int(others[0].divisor) != 1:
                continue
            chain_ok = True
            expected_div = 1
            for n in others:
                if int(n.divisor) != expected_div:
                    chain_ok = False
                    break
                if isinstance(n.length, (int, sympy.Integer)):
                    expected_div *= int(n.length)
                else:
                    # Dynamic length: can't verify next divisor statically,
                    # but if this is the last node in the chain it's fine
                    expected_div = None
                    break
            if not chain_ok:
                continue
            # Verify product of others' lengths equals tree.numel
            if expected_div is not None:
                if not V.graph.sizevars.statically_known_equals(
                    sympy.Integer(expected_div), tree.numel
                ):
                    continue
            else:
                # Last node has dynamic length: verify symbolically
                product = sympy.Integer(1)
                for n in others:
                    product = product * n.length
                if not V.graph.sizevars.statically_known_equals(product, tree.numel):
                    continue
            # Map others to expressions of flat_node.
            # The outermost node (last in chain, highest divisor) doesn't need
            # a modulo — flat_sym // d is already < L since flat_sym < numel
            # = d * L. This avoids referencing a dynamic numel arg that won't
            # be emitted (mapped nodes don't get numel args).
            flat_sym = flat_node.symbol()
            for idx, n in enumerate(others):
                d = int(n.divisor)
                is_outermost = (idx == len(others) - 1)
                if isinstance(n.length, (int, sympy.Integer)):
                    L = int(n.length)
                    if d == 1:
                        text = f"({flat_sym} % {L})"
                    elif is_outermost:
                        text = f"({flat_sym} // {d})"
                    else:
                        text = f"(({flat_sym} // {d}) % {L})"
                else:
                    # Dynamic length on outermost: just floor-div, no mod needed
                    if is_outermost:
                        text = str(flat_sym) if d == 1 else f"({flat_sym} // {d})"
                    else:
                        L_str = f"{n.name}numel"
                        text = f"({flat_sym} % {L_str})" if d == 1 else f"(({flat_sym} // {d}) % {L_str})"
                tree.tree_node_mapping[n.name] = _FlatMapExpr(
                    text, [flat_sym]
                )
                pattern = f"{n.name} = {n.name}index"
                matcher[pattern] = f"{n.name} = {text}"

    @staticmethod
    def _rewrite_flat_r_loop_inplace(kernel, r_info):
        """Rewrite flat reduction loops already in kernel.body into nested loops.

        When a fused kernel has multiple reduction passes (e.g. mean then
        variance), the first pass is flushed into kernel.body before
        linearize_info is set. This method rewrites those flat loops in-place.
        """
        tree = r_info['tree']
        inner_node = r_info['inner_node']
        inner_len = r_info['inner_len']
        outer_nodes = r_info['outer_nodes']
        prefix = tree.prefix
        inner_name = inner_node.name

        def _len_str(length, node):
            if isinstance(length, (int, sympy.Integer)):
                return str(int(length))
            return f"{node.name}numel"

        # Check if any flat r-loop exists in body
        has_flat_loop = any(
            isinstance(line, str) and _is_flat_rloop_header(line.strip(), prefix)
            and f"{prefix}numel" in line
            for line in kernel.body._lines
        )
        if not has_flat_loop:
            return

        # Check if nested loops already exist
        has_outer_loop = any(
            isinstance(line, str) and any(
                f"for {onode.name} in range(" in line for onode in outer_nodes
            )
            for line in kernel.body._lines
        )
        if has_outer_loop:
            return

        inner_len_str = _len_str(inner_len, inner_node)
        extra_indent = "    " * len(outer_nodes)
        reduction_passes = tuple(kernel._reduction_loop_passes_for_prefix(prefix))
        reduction_pass = None
        pass_index = 0
        generated_indices = (inner_name,) + tuple(
            node.name for node in outer_nodes
        )

        new_lines = []
        inside_r_loop = False
        loop_indent = ""
        for line in kernel.body._lines:
            if not isinstance(line, str):
                if inside_r_loop:
                    # The online-softmax flush pair renders POST-LOOP: the
                    # consuming pass runs in its own loop and needs the FINAL
                    # accumulator state. Sweeping these deferred lines into the
                    # nested tile loops leaves them defined inside one loop and
                    # consumed in another -- bisheng rejects the cross-scope use
                    # (the #5146 CI red, NameError tmp6). Emit them unswept at
                    # their own prefix and close the r-loop; a following pass's
                    # flat header re-opens its own scope with fresh metadata.
                    if (
                        isinstance(line, _NPUDeferredLine)
                        and getattr(line, "_is_post_loop_flush", False)
                    ):
                        inside_r_loop = False
                        new_lines.append(line)
                        continue
                    if (
                        isinstance(line, ReductionIndexAssignmentLine)
                        and line.index_name in superseded_reduction_index_names(
                            reduction_pass, generated_indices
                        )
                    ):
                        continue
                    from torch._inductor.codegen.common import DeferredLineBase
                    if isinstance(line, DeferredLineBase):
                        new_lines.append(line.with_prefix(extra_indent))
                    else:
                        new_lines.append(line)
                else:
                    new_lines.append(line)
                continue
            stripped = line.strip()
            indent = line[:len(line) - len(line.lstrip())] if stripped else ""

            if not inside_r_loop and _is_flat_rloop_header(stripped, prefix):
                try:
                    reduction_pass = reduction_passes[pass_index]
                    pass_index += 1
                except IndexError as exc:
                    raise RuntimeError(
                        f"missing reduction-pass metadata for {prefix}"
                    ) from exc
                loop_indent = indent
                cur_indent = indent
                for onode in outer_nodes:
                    olen_str = _len_str(onode.length, onode)
                    new_lines.append(f"{cur_indent}for {onode.name} in range({olen_str}):")
                    cur_indent += "    "
                new_lines.append(f"{cur_indent}for {prefix}offset in range(0, {inner_len_str}, {prefix.upper()}BLOCK):")
                inside_r_loop = True
                continue

            if inside_r_loop:
                # Detect end of loop body: indent level back to or less than loop_indent
                if stripped and not indent.startswith(loop_indent + "    "):
                    inside_r_loop = False
                    new_lines.append(line)
                    continue
                if stripped.startswith(f"{prefix}index = "):
                    new_lines.append(f"{extra_indent}{line}")
                    new_lines.append(
                        f"{indent}{extra_indent}{inner_name} = {prefix}index"
                    )
                    new_lines.extend(
                        render_reduction_index_aliases(
                            reduction_pass,
                            kernel.index_to_str,
                            indent + extra_indent,
                        )
                    )
                    continue
                if f"{prefix}mask = {prefix}index < " in stripped:
                    new_lines.append(f"{indent}{extra_indent}{prefix}mask = {prefix}index < {inner_len_str}")
                    continue
                new_lines.append(f"{extra_indent}{line}")
                continue

            new_lines.append(line)

        kernel.body._lines = new_lines
        if pass_index != len(reduction_passes):
            raise RuntimeError(
                f"reduction-pass metadata for {prefix} has no emitted loop: "
                f"{[p.scope_id for p in reduction_passes[pass_index:]]}"
            )

    @staticmethod
    def _npu_order_trees_by_stride(kernel):
        """Return range_trees ordered by innermost memory stride descending.

        Outer slot (slot 0) → tree with the largest innermost memory stride.
        Inner slot (last) → tree with the smallest (typically stride-1).

        Default upstream walks range_trees in declaration order (X first,
        R last), which always puts R innermost — correct for last-axis
        reductions (rindex stride 1) but wrong for leading-axis reductions
        like sum(dim=0) on [s0, s1, s2], where rindex stride = s1*s2 ≫ xindex
        stride 1. Innermost-R there forces every R step to a stride-(s1*s2)
        DMA and kills MTE coalescing.

        Stride source: the actual loads/stores in the schedule. For each
        scheduler node we ask `kernel.get_strides_of_load(dep.index)` which
        returns {xindex_sym: stride, rindex_sym: stride}; we take the min
        over all deps per tree (most-contiguous stride wins). Falls back
        to declaration order on any introspection failure or when no deps
        expose every tree.
        """
        trees = list(kernel.range_trees)
        if len(trees) <= 1:
            return trees
        try:
            from torch._inductor.dependencies import MemoryDep

            # Two-pass aggregation. joint_max[tree] — max stride over deps where BOTH a
            #   pointwise and reduction var appear (only these disclose pw-vs-red layout);
            #   max not min so the heaviest tensor wins. fallback_min[tree] — min stride
            #   over all deps, used only when no joint dep yields strides (still must
            #   return something in declaration order).
            joint_max: Dict[int, int] = {}
            fallback_min: Dict[int, int] = {}
            sched_nodes = []
            features = getattr(kernel, "features", None)
            if features is not None and hasattr(features, "scheduler_nodes"):
                sched_nodes = list(features.scheduler_nodes())
            for node in sched_nodes:
                rw = getattr(node, "read_writes", None)
                if rw is None:
                    continue
                # Split point: number of pointwise iter vars. _sizes is
                # (pointwise_dims, reduction_dims). var_names follow the
                # same order: pointwise vars first, then reduction vars.
                sizes = getattr(node, "_sizes", None)
                if sizes is None or len(sizes) < 2:
                    continue
                pw_count = len(sizes[0])
                deps = list(rw.reads) + list(rw.writes)
                for dep in deps:
                    if not isinstance(dep, MemoryDep):
                        continue
                    if len(dep.var_names) < pw_count:
                        continue
                    try:
                        strides = V.graph.sizevars.stride_hints(dep.index, dep.var_names)
                    except Exception:
                        continue
                    # Per-tree stride: min of |stride| over the vars whose
                    # corresponding dim length > 1 (broadcast dims have
                    # stride 0 and would otherwise dominate the min).
                    pw_strides = []
                    red_strides = []
                    for idx, (s, sz) in enumerate(zip(strides, dep.size)):
                        try:
                            sz_val = int(sz) if isinstance(sz, (int, sympy.Integer)) else int(V.graph.sizevars.optimization_hint(sz))  # noqa: B950
                            s_val = int(s) if isinstance(s, (int, sympy.Integer)) else int(V.graph.sizevars.optimization_hint(s))
                        except Exception:
                            continue
                        if sz_val <= 1 or s_val <= 0:
                            continue
                        if idx < pw_count:
                            pw_strides.append(s_val)
                        else:
                            red_strides.append(s_val)
                    is_joint = bool(pw_strides) and bool(red_strides)
                    for tree in trees:
                        relevant = red_strides if tree.is_reduction else pw_strides
                        if not relevant:
                            continue
                        cand = min(relevant)
                        # Joint-dep aggregate: max across deps (heaviest
                        # tensor's layout wins, broadcasts can't override).
                        if is_joint:
                            prev = joint_max.get(id(tree))
                            if prev is None or cand > prev:
                                joint_max[id(tree)] = cand
                        # Fallback min: classic safety net when no joint
                        # dep is available.
                        prev_fb = fallback_min.get(id(tree))
                        if prev_fb is None or cand < prev_fb:
                            fallback_min[id(tree)] = cand
            # Prefer joint-dep verdict when it covers all trees.
            if all(id(t) in joint_max for t in trees):
                tree_stride = joint_max
            elif all(id(t) in fallback_min for t in trees):
                tree_stride = fallback_min
            else:
                return trees
            result = sorted(
                trees,
                key=lambda t: tree_stride.get(id(t), 0),
                reverse=True,
            )
            return result
        except Exception:
            return trees

    def _npu_repermute_tensor_dims(self, kernel, kernel_features):
        """Pre-body hook: permute tree.tensor_dim by memory stride order.

        Must run BEFORE codegen_node_schedule_with_kernel: body codegen
        stringifies dense_size_str() at emit time (via tl.full([..]),
        tl.broadcast_to(.., [..]), tl.sum(_tmp, dim)), so any change after
        that leaves stale shapes in body and produces wrong results. The
        complementary post-body re-anchor of var_tensor_dims happens in
        _apply_linearize, which now iterates trees by tensor_dim ascending.
        """
        if kernel is None:
            return
        if not getattr(kernel, "inside_reduction", False):
            return
        ordered = self._npu_order_trees_by_stride(kernel)
        if [id(t) for t in ordered] == [id(t) for t in kernel.range_trees]:
            return
        slot = 0
        for tree in ordered:
            if tree.tensor_dim is None:
                continue
            tree.tensor_dim = slot
            slot += 1
        # Mark kernel permuted so _apply_linearize iterates trees by tensor_dim ascending,
        # not declaration order. Un-permuted kernels (pointwise) have upstream tensor_dim
        # unaligned with declaration order (X.tensor_dim=0 < Y.tensor_dim=1 though
        # range_trees is [Y, X]); sorting there would flip the slot layout and break the
        # contiguous-axis-innermost invariant the divisor sort sets up.
        kernel._npu_tile_permuted = True

    def _fold_redundant_range_tree_decomposition(
        self, kernel, tree, tree_expr, tree_node_mapping, matcher
    ):
        """Collapse redundant divisor-chain decompositions onto the basis.

        See the call site (NPU_FOLD_DUAL_DECOMP) for the data-layout rationale.
        A redundant chain can cover the full tree or a span between two basis
        boundaries. Map its nodes to the basis coordinates so they stop being
        independent tile axes. For a complete secondary chain, also rewrite its
        flat address reconstruction to the basis form to keep accesses contiguous.
        """
        sizevars = V.graph.sizevars
        free_nodes = [n for n in tree.nodes.values()
                      if n.name not in tree_node_mapping]
        todo, seen = [str(v) for v in tree_expr[0]], set()
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                expr = tree_node_mapping.get(name)
                if expr is not None:
                    todo.extend(str(s) for s in expr.free_symbols)
        basis_names = seen.difference(tree_node_mapping)
        basis_chain = [n for n in free_nodes if n.name in basis_names]
        other_chain = [n for n in free_nodes if n.name not in basis_names]

        def _complete_chain(nodes):
            """Return divisor-sorted nodes iff they form a contiguous chain
            covering [0, numel): divisor[0]==1, divisor[i+1]==divisor[i]*len[i],
            product==numel. Else None."""
            if not nodes:
                return None
            ns = sorted(nodes, key=lambda n: sizevars.optimization_hint(n.divisor))
            if not (isinstance(ns[0].divisor, (int, sympy.Integer))
                    and int(ns[0].divisor) == 1):
                return None
            expected = sympy.Integer(1)
            for o in ns:
                if not sizevars.statically_known_equals(o.divisor, expected):
                    return None
                expected = o.divisor * o.length
            if not sizevars.statically_known_equals(expected, tree.numel):
                return None
            return ns

        basis_sorted = _complete_chain(basis_chain)
        if not basis_sorted or not other_chain:
            return

        def _statically_equal(lhs, rhs):
            return sizevars.statically_known_equals(lhs, rhs)

        # A second view need not decompose the entire iteration space.  BigBird,
        # for example, shares the outer [48, 16] axes with the basis and only
        # represents the inner 4096 elements differently: one view has x0=4096,
        # the other has x3=64, x5=64.  Treat an alternate chain as redundant when
        # it starts and ends on boundaries of the complete basis chain.  This is
        # an exact range-tree relation, not a generated-source pattern match.
        basis_boundaries = [node.divisor for node in basis_sorted]
        basis_boundaries.append(
            basis_sorted[-1].divisor * basis_sorted[-1].length
        )

        redundant_names = set()

        def _find_basis_boundary(expr):
            return next(
                (
                    boundary
                    for boundary in basis_boundaries
                    if _statically_equal(expr, boundary)
                ),
                None,
            )

        # Find contiguous paths through the non-basis nodes.  A path whose two
        # endpoints are basis boundaries is an alternate decomposition of that
        # exact basis span.  Search all paths because two fused views can leave
        # more than one independent alternate span in the same range tree.
        def _collect_redundant_span_nodes(start, current, path):
            for node in other_chain:
                if node.name in path or not _statically_equal(
                    node.divisor, current
                ):
                    continue
                next_path = path + (node.name,)
                end = node.divisor * node.length
                boundary = _find_basis_boundary(end)
                if boundary is not None and not _statically_equal(boundary, start):
                    redundant_names.update(next_path)
                else:
                    _collect_redundant_span_nodes(start, end, next_path)

        for boundary in basis_boundaries[:-1]:
            _collect_redundant_span_nodes(boundary, boundary, ())

        if not redundant_names:
            return

        other_sorted = sorted(
            (node for node in other_chain if node.name in redundant_names),
            key=lambda node: sizevars.optimization_hint(node.divisor),
        )

        def _chain_flat(nodes):
            terms = []
            for n in nodes:
                sym = sympy.Symbol(n.name)
                if isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1:
                    terms.append(sym)
                else:
                    terms.append(sym * n.divisor)
            return sum(terms[1:], terms[0])

        flat_expr = _chain_flat(basis_sorted)
        recon_expr = _chain_flat(other_sorted)
        flat_text = texpr(flat_expr)
        recon_text = texpr(recon_expr)

        # Map each secondary node to div/mod of the basis flat index.
        for o in other_sorted:
            span_start = o.divisor
            span_end = o.divisor * o.length
            segment = []
            cursor = span_start
            for basis_node in basis_sorted:
                basis_start = basis_node.divisor
                basis_end = basis_node.divisor * basis_node.length
                if _statically_equal(
                    basis_start, cursor
                ) and not _statically_equal(cursor, span_end):
                    segment.append(basis_node)
                    cursor = basis_end
            if segment and _statically_equal(cursor, span_end):
                # The alternate coordinate is exactly a contiguous group of
                # basis digits.  Render the local mixed-radix expression (for
                # BigBird: x0 = x3 + 64*x5) and avoid a full-index div/mod.
                node_expr = sympy.Integer(0)
                for basis_node in segment:
                    relative_divisor = sizevars.simplify(
                        basis_node.divisor / span_start
                    )
                    node_expr += sympy.Symbol(basis_node.name) * relative_divisor
                node_expr = sizevars.simplify(node_expr)
            elif _statically_equal(span_end, tree.numel):
                node_expr = (
                    flat_expr
                    if _statically_equal(o.divisor, sympy.Integer(1))
                    else FloorDiv(flat_expr, o.divisor)
                )
            else:
                node_expr = ModularIndexing(flat_expr, o.divisor, o.length)
            tree_node_mapping[o.name] = node_expr
            matcher[f"{o.name} = {o.name}index"] = f"{o.name} = {node_expr}"

        # Address-text fix for the original full dual-decomposition case: rewrite
        # the secondary chain's complete flat reconstruction back to the basis
        # text so the access stays contiguous.  A partial alternate span (such as
        # x0 = x3 + 64*x5) is already emitted as a direct structured alias and has
        # no complete secondary address expression to replace.
        full_other = _complete_chain(other_sorted)
        if full_other and recon_text != flat_text:
            addr_subs = getattr(
                kernel,
                "_npu_redundant_range_tree_address_substitutions",
                None,
            )
            if addr_subs is None:
                addr_subs = {}
                kernel._npu_redundant_range_tree_address_substitutions = addr_subs
            addr_subs[recon_text] = flat_text


    @staticmethod
    def _divisor_chain_ok(others_sorted, sizevars):
        """Verify others_sorted is a contiguous divisor chain (each divisor ==
        product of previous lengths). Returns (ok, expected_div) or (False, None)."""
        expected_div = sympy.Integer(1)
        for o in others_sorted:
            if not sizevars.statically_known_equals(o.divisor, expected_div):
                if sizevars.optimization_hint(o.divisor) != sizevars.optimization_hint(expected_div):
                    return False, None
            expected_div = o.divisor * o.length
        return True, expected_div

    @staticmethod
    def _flat_node_expr(others_sorted):
        """Flat index = sum(node_i * divisor_i) over the chain (divisor==1 -> bare symbol)."""
        terms = []
        for o in others_sorted:
            sym = sympy.Symbol(o.name)
            if isinstance(o.divisor, (int, sympy.Integer)) and int(o.divisor) == 1:
                terms.append(sym)
            else:
                terms.append(sym * o.divisor)
        return sum(terms[1:], terms[0]) if terms else sympy.Integer(0)

    @staticmethod
    def _fold_reduction_view_decompositions(
        kernel, tree, tree_node_mapping, matcher
    ):
        if not ncfg.fold_flat_rnode:
            return False

        sizevars = V.graph.sizevars
        free_nodes = [
            n for n in tree.nodes.values()
            if n.name not in tree_node_mapping
        ]
        if len(free_nodes) < 2:
            return False

        def _statically_equal(lhs, rhs):
            if sizevars.statically_known_equals(lhs, rhs):
                return True
            try:
                return sizevars.optimization_hint(lhs) == sizevars.optimization_hint(rhs)
            except Exception:
                return False

        def _divisor_hint(node):
            try:
                return int(sizevars.optimization_hint(node.divisor))
            except Exception:
                return 1 << 60

        chains = []

        def _walk(chain, expected):
            for node in free_nodes:
                if node in chain or not _statically_equal(node.divisor, expected):
                    continue
                next_expected = node.divisor * node.length
                next_chain = chain + [node]
                if _statically_equal(next_expected, tree.numel):
                    chains.append(next_chain)
                    continue
                _walk(next_chain, next_expected)

        _walk([], sympy.Integer(1))
        if len(chains) < 2:
            return False

        def _chain_key(chain):
            first_hint = _divisor_hint(chain[0])
            length_hints = tuple(
                int(sizevars.optimization_hint(node.length))
                for node in chain
            )
            return (len(chain), -first_hint, tuple(-x for x in length_hints))

        basis = max(chains, key=_chain_key)
        basis_names = {node.name for node in basis}
        covered_names = set()
        for chain in chains:
            covered_names.update(node.name for node in chain)
        if covered_names != {node.name for node in free_nodes}:
            return False

        flat_expr = NPUTritonScheduling._flat_node_expr(basis)
        mapped = []
        for node in free_nodes:
            if node.name in basis_names:
                continue
            divisor = node.divisor
            if _statically_equal(divisor * node.length, tree.numel):
                node_expr = (
                    flat_expr
                    if _statically_equal(divisor, sympy.Integer(1))
                    else FloorDiv(flat_expr, divisor)
                )
            else:
                node_expr = ModularIndexing(flat_expr, divisor, node.length)
            tree_node_mapping[node.name] = node_expr
            matcher[f"{node.name} = {node.name}index"] = (
                f"{node.name} = {node_expr}"
            )
            mapped.append(node.name)

        if not mapped:
            return False

        aliases = getattr(tree, "_npu_reduction_index_alias_exprs", None)
        if aliases is None:
            aliases = {}
            tree._npu_reduction_index_alias_exprs = aliases
        for name in mapped:
            aliases[name] = tree_node_mapping[name]
        return True

    def _apply_linearize(self, kernel, node_schedule):
        """
        Post-process a kernel for linearize mode:
        - Build tree_node_mapping for multi-dimensional iteration
        - Remap tensor dims to per-node dims
        - Replace codegen_range_tree with NPU version
        - Replace tl.program_id(0) with group-based dispatch
        """
        if kernel is None:
            return

        # Issue #5017: linearize may already have run from the benchmarking
        # entry in codegen_node_schedule_with_kernel; re-running would rebuild
        # the matcher and splice the body a second time.
        if getattr(kernel, "_linearize_applied", False):
            return

        def indexer(index_var, var_range):
            strides = [sympy.Integer(1)]
            for dim in reversed(var_range[1:]):
                strides.append(strides[-1] * dim)
            strides = list(reversed(strides))
            if not (len(index_var) == len(strides) == len(var_range)):
                raise RuntimeError('Not len(index) == len(strides) == len(var_range)!')
            result = sympy.Integer(0)
            for idx, stride, sz in zip(index_var, strides, var_range):
                if sz != 1:
                    result = result + idx * stride
            return result

        matcher = {}

        kernel.index_vars_per_node = [
            [
                [item for item in sublist if not str(item).startswith('r')]
                for sublist in nested_list
            ]
            for nested_list in kernel.index_vars_per_node
        ]
        kernel.var_ranges_per_node = [
            [
                [item2 for item1, item2 in zip(sublist1, sublist2) if not str(item1).startswith('r')]
                for sublist1, sublist2 in zip(nested_list1, nested_list2)
            ]
            for nested_list1, nested_list2 in zip(kernel.index_vars_per_node, kernel.var_ranges_per_node)
        ]

        for i, tree in enumerate(kernel.range_trees):
            tree_expr = None
            # Preserve mappings already inserted by NPUTritonKernel.prepare_indexing
            # (e.g. fused-axis splits) — they were registered while load/store
            # codegen ran and must not be wiped by the rebuild below.
            tree_node_mapping = dict(getattr(tree, 'tree_node_mapping', {}) or {})
            max_rank = 0

            for id, (var_ranges, index_vars) in enumerate(
                sorted(
                    zip(kernel.var_ranges_per_node, kernel.index_vars_per_node),
                    key=lambda pair: len(pair[0][i]) if i < len(pair[0]) else 0,
                    reverse=True,
                )
            ):
                if i >= len(var_ranges) or i >= len(index_vars):
                    continue
                var_range = var_ranges[i]
                index_var = index_vars[i]
                assert len(var_range) == len(index_var)
                if len(var_range) == 0:
                    continue
                if id == 0:
                    tree_expr = (index_var, var_range)
                    max_rank = len(var_range)
                    continue
                elif len(var_range) < max_rank:
                    start = 0
                    for index_i, size_i in zip(index_var, var_range):
                        length = sympy.Integer(1)
                        name = str(index_i)
                        # Only range-tree entries are legal mapping targets.
                        # A fused/permuted schedule may expose a composite index
                        # here (for example ``x3 + 64*y0`` spanning two trees).
                        # Recording that expression as a mapping key later makes
                        # the header emit it as an assignment LHS.  It is not an
                        # alias and cannot be folded within this tree.
                        if name not in tree.nodes:
                            continue
                        for ind in range(start, len(tree_expr[0])):
                            length *= tree_expr[1][ind]
                            if V.graph.sizevars.statically_known_equals(length, size_i):
                                if start == ind:
                                    start = ind + 1
                                    length = sympy.Integer(1)
                                    break
                                node_expr = indexer(tree_expr[0][start:ind + 1], tree_expr[1][start:ind + 1])
                                tree_node_mapping[name] = node_expr
                                pattern = f"{name} = {name}index"
                                replacement = f"{name} = {node_expr}"
                                matcher[pattern] = replacement
                                length = sympy.Integer(1)
                                start = ind + 1
                                break
                elif (
                    len(var_range) == max_rank
                    and ncfg.fold_transposed_xnode
                ):
                    # Transposed dual-view: same rank as basis tree_expr but axes are a
                    # pure PERMUTATION (same lengths reordered) — stores [50,4] vs [4,50]
                    # over 200 tasks. Unfolded, x0,x1 and x3,x4 are 4 independent x-axes →
                    # Cartesian grid (40000 vs 200, 200x). Map each axis onto the basis
                    # axis of SAME length; skip if any length is duplicated (ambiguous).
                    sv = V.graph.sizevars
                    basis_vars, basis_ranges = tree_expr
                    # Lengths must be a permutation of the basis lengths.
                    used = [False] * len(basis_ranges)
                    pairing = {}  # this-node index_var -> basis index_var
                    pairing_syms = {}  # same pairing, keyed by sympy symbol
                    ok = len(var_range) == len(basis_ranges)
                    for index_i, size_i in zip(index_var, var_range):
                        match_j = None
                        ambiguous = False
                        for j, bsz in enumerate(basis_ranges):
                            if used[j]:
                                continue
                            if sv.optimization_hint(bsz) == sv.optimization_hint(size_i) and sv.statically_known_equals(bsz, size_i):  # noqa: B950
                                if match_j is not None:
                                    ambiguous = True
                                    break
                                match_j = j
                        if match_j is None or ambiguous:
                            ok = False
                            break
                        used[match_j] = True
                        pairing[str(index_i)] = basis_vars[match_j]
                        pairing_syms[index_i] = basis_vars[match_j]
                    if ok and str(index_var) != str(basis_vars):
                        # Equal lengths do NOT make the pairing an alias: it preserves
                        # each axis' EXTENT, not the flat index of the iteration point.
                        # Two views of one tree can hold equal-length axes at DIFFERENT
                        # divisors — gradient backward over dim=(0,-1) on (3,3,3) carries
                        # x0=xindex%3 / x1=xindex//3 alongside x2=xindex%9 / x3=xindex//9,
                        # lengths 3 and 9 either way. Aliasing x3->x0 and x2->x1 there
                        # re-points that view's loads and the shared accumulating store at
                        # a different element (the two per-dim contributions collapse onto
                        # the diagonal: real wrong values, not precision). So take the
                        # cheap alias only when the substitution provably leaves the flat
                        # index unchanged; a non-identity second view is folded EXACTLY,
                        # as div/mod of the basis flat index, by the dual-decomposition
                        # pass (_fold_redundant_range_tree_decomposition) below, which
                        # keeps the single flat tile space this branch exists to protect.
                        folded_flat = sympy_subs(
                            indexer(list(index_var), list(var_range)), pairing_syms
                        )
                        basis_flat = indexer(list(basis_vars), list(basis_ranges))
                        if sympy.expand(folded_flat - basis_flat) == 0:
                            for name, basis_sym in pairing.items():
                                tree_node_mapping[name] = basis_sym
                                matcher[f"{name} = {name}index"] = f"{name} = {basis_sym}"

            # Second pass: detect flattened auxiliary nodes.
            # Pattern: one node has divisor=1 and length==tree.numel (the flat
            # view of the entire iteration space). The other nodes decompose
            # that space with a divisor chain. Map the flat node to:
            #   flat = sum(node_i * divisor_i) for each decomposed node_i.
            if tree_expr is not None and not tree.is_reduction:
                free_nodes = [n for n in tree.nodes.values()
                              if n.name not in tree_node_mapping]
                if len(free_nodes) > 2:
                    sizevars = V.graph.sizevars
                    numel_hint = sizevars.optimization_hint(tree.numel)
                    flat_node = None
                    for n in free_nodes:
                        if isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1:
                            if sizevars.optimization_hint(n.length) == numel_hint:
                                if sizevars.statically_known_equals(n.length, tree.numel):
                                    flat_node = n
                                    break
                    if flat_node is None:
                        for n in free_nodes:
                            if isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1:
                                if sizevars.optimization_hint(n.length) == numel_hint:
                                    flat_node = n
                                    break
                    if flat_node is not None:
                        others = [n for n in free_nodes if n is not flat_node]
                        others_sorted = sorted(others, key=lambda n: sizevars.optimization_hint(n.divisor))
                        if isinstance(others_sorted[0].divisor, (int, sympy.Integer)) and int(others_sorted[0].divisor) == 1:
                            chain_ok, _ = self._divisor_chain_ok(others_sorted, sizevars)
                            if chain_ok:
                                node_expr = self._flat_node_expr(others_sorted)
                                tree_node_mapping[flat_node.name] = node_expr
                                pattern = f"{flat_node.name} = {flat_node.name}index"
                                replacement = f"{flat_node.name} = {node_expr}"
                                matcher[pattern] = replacement

            # Third pass: dual full-decomposition fold (fold_dual_decomp). A permute
            # makes one flat space carry TWO complete divisor-chains (load decomp A,
            # store decomp B) so x0..x3 become independent grid axes (Cartesian blowup,
            # wrong). Fold: keep A as tiled axes, express every B node as div/mod of A's
            # flat index (algebraically ==flat) so the store stays a contiguous burst.
            if (
                tree_expr is not None
                and not tree.is_reduction
                and ncfg.fold_dual_decomp
            ):
                self._fold_redundant_range_tree_decomposition(
                    kernel, tree, tree_expr, tree_node_mapping, matcher,
                )

            if tree.is_reduction and ncfg.fold_flat_rnode:
                self._fold_reduction_view_decompositions(
                    kernel, tree, tree_node_mapping, matcher,
                )

            # Reduction-tree variant of the flat-node fold. Two reductions share the flat
            # space but index differently — 2D sub-axes (r0_1,r0_2) vs a flat node (r0_3,
            # length==numel); leaving r0_3 makes codegen emit `for r0_3: for r0_2`, re-run
            # the inner reduction numel× (slow AND wrong). Map it onto the sub-axis decomp
            # to exclude from outer_nodes. Gated separately; x-axis stays byte-identical.
            if (
                tree.is_reduction
                and ncfg.fold_flat_rnode
            ):
                free_nodes = [n for n in tree.nodes.values()
                              if n.name not in tree_node_mapping]
                if len(free_nodes) >= 2:
                    sizevars = V.graph.sizevars
                    numel_hint = sizevars.optimization_hint(tree.numel)
                    flat_node = None
                    for n in free_nodes:
                        if (isinstance(n.divisor, (int, sympy.Integer)) and int(n.divisor) == 1
                                and sizevars.optimization_hint(n.length) == numel_hint
                                and sizevars.statically_known_equals(n.length, tree.numel)):
                            flat_node = n
                            break
                    # Only fold when there is at least one *other* node that
                    # decomposes the same space (otherwise the flat node IS the
                    # sole reduction axis and must stay).
                    others = [n for n in free_nodes if n is not flat_node]
                    if flat_node is not None and others:
                        others_sorted = sorted(others, key=lambda n: sizevars.optimization_hint(n.divisor))
                        if isinstance(others_sorted[0].divisor, (int, sympy.Integer)) and int(others_sorted[0].divisor) == 1:
                            chain_ok, expected_div = self._divisor_chain_ok(others_sorted, sizevars)
                            # The decomposition must cover the whole flat space.
                            if chain_ok and not sizevars.statically_known_equals(expected_div, tree.numel):
                                chain_ok = False
                            if chain_ok:
                                node_expr = self._flat_node_expr(others_sorted)
                                tree_node_mapping[flat_node.name] = node_expr
                                # Preserve the reconstructed flat node in the
                                # range-tree IR.  The pass plan suppresses the
                                # original range-tree assignment structurally.
                                aliases = getattr(
                                    tree, "_npu_reduction_index_alias_exprs", None
                                )
                                if aliases is None:
                                    aliases = {}
                                    tree._npu_reduction_index_alias_exprs = aliases
                                aliases[flat_node.name] = node_expr

            tree.tree_node_mapping = tree_node_mapping

        # Expand FloorDiv/Mod patterns on single-node trees into sub-nodes.
        if ncfg.expand_divmod:
            with V.set_kernel_handler(kernel):
                self._expand_divmod_nodes(kernel, matcher)

        # Collapse contiguous row-major x-tree nodes into one flat node. Free nodes in a
        # contiguous row-major layout (product==numel) are really a 1D iteration; keeping
        # them 3D makes the autotuner pick lane-wasting XBLOCK splits. Fold to one flat F
        # (old nodes = xi=(F//d)%L) so a 1D tile spans xnumel evenly. Skip pointwise: the
        # collapse adds modular address arithmetic, slower than the natural multi-dim.
        if ncfg.collapse_xtree and kernel.inside_reduction:
            with V.set_kernel_handler(kernel):
                self._collapse_rowmajor_xtrees(kernel, matcher)

        # Bind reduction index aliases after all range-tree folds are complete.
        # Existing passes were recorded when disable_reduction() flushed them;
        # a final pending pass inherits the plan when codegen_body() records it.
        # Scope validation uses surviving tree nodes and symbolic size arguments,
        # never generated Triton source.
        for tree in kernel.range_trees:
            expressions = getattr(
                tree, "_npu_reduction_index_alias_exprs", {}
            ) or {}
            if not expressions:
                continue
            mapping = getattr(tree, "tree_node_mapping", {}) or {}
            defined = {
                node.name
                for node in tree.nodes.values()
                if node.name not in mapping
            }
            for expr in expressions.values():
                defined.update(
                    symbol
                    for symbol in expr.free_symbols
                    if symbol_is_type(
                        symbol,
                        (SymT.SIZE, SymT.PRECOMPUTED_SIZE, SymT.UNBACKED_INT),
                    )
                )
            kernel._bind_reduction_index_alias_plan(tree, defined)

        # R-tree real-block promotion (rtree_real_block): per tree, decide if free sub-nodes
        # each become a REAL tile dim (real_block_rN) vs nested scalar loops → multi-dim
        # accumulator, reshape-collapsed before one tl.sum. Decided HERE (after folds) so
        # Sites A/B/C/E/F read the marker. Default OFF (byte-identical); can't default ON:
        # miscomputes clip_qkv_bias_grad_sum (wrong).
        kernel._npu_rtree_real_block = ncfg.rtree_real_block
        # tree.prefix -> ordered free-node names (divisor DESCENDING: stride-large
        # outer slot first, contiguous stride-1 node innermost). Empty/absent =>
        # not promoted, legacy nested-loop path.
        kernel._npu_rtree_promoted = {}
        # Parallel maps: prefix -> bool (True = dynamic tile-loop form, False =
        # static fully-resident arange), node.name -> int constexpr tile width.
        # Empty/absent => not promoted (static-resident is the False default when
        # a prefix IS in _npu_rtree_promoted). Both are .get()-guarded everywhere
        # downstream so the gate-OFF / non-promoted path is byte-identical.
        kernel._npu_rtree_dynamic = {}
        kernel._npu_rtree_tile = {}
        # node.name -> bool. True = symbolic length → runtime tile-loop + {nm}numel arg;
        # False = static, fully-resident arange (no loop/arg). Per-NODE, so a dynamic
        # tree can hold static nodes (ViT: r0_1=197 seq + r0_2=N batch) that must NOT be
        # looped. Only populated for promoted trees; .get()-guarded below.
        kernel._npu_rtree_node_dynamic = {}
        _flat_persistent_candidate = (
            NPUTritonKernel._npu_flat_persistent_layout(kernel) is not None
        )
        if (
            kernel._npu_rtree_real_block
            and kernel.inside_reduction
            and not _flat_persistent_candidate
        ):
            # A multi-pass fusion (disable_reduction splits the online softmax
            # into a max pass and an exp/sum pass) emits its post-pass reduce
            # flush at the flat-loop body level; the promoted rewrite nests
            # the flush inside the tile loop and triton-ascend's bisheng
            # rejects the resulting cross-scope variable use (NameError, the
            # CI red on triton-ascend 3.2.2 and 3.6 alike). The promotion
            # only pays off on single-pass kernels, so fall back to the
            # upstream flat emission when more than one pass was recorded.
            _npass = len(kernel._reduction_loop_passes_for_prefix(
                kernel.range_trees[-1].prefix
            )) if kernel.range_trees else 0
            # The recorded-pass count under-counts at this decision point for
            # kernels whose multi-pass emissions share one codegen_body flush
            # (welford/mean-var backward: several flat loops, one recording),
            # so also count the flat r-loop headers actually present in the
            # body -- the rewrite would have to consume one metadata per
            # header, and a mismatch means the promoted form cannot be
            # produced correctly for this kernel.
            _nheaders = sum(
                1
                for _ln in kernel.body._lines
                if isinstance(_ln, str)
                and _is_flat_rloop_header(_ln.strip(), kernel.range_trees[-1].prefix)
            ) if kernel.range_trees else 0
            if _npass > 1 or _nheaders > 1:
                kernel._npu_rtree_real_block = False
        if (
            kernel._npu_rtree_real_block
            and kernel.inside_reduction
            and not _flat_persistent_candidate
        ):
            sv = V.graph.sizevars

            def _rdiv_key(n):
                if isinstance(n.divisor, (int, sympy.Integer)):
                    return int(n.divisor)
                return int(sv.optimization_hint(n.divisor))

            R_TILE_CAP = ncfg.rtree_real_block_cap
            # Kept-axis (x-tree) numel hint — the upper bound on the resident
            # block width that multiplies the reduction tile for the Triton 1M
            # tensor-numel cap. Shared by static + dynamic branches.
            x_numel = 1
            for xt in kernel.range_trees:
                if xt.is_reduction or xt.tensor_dim is None:
                    continue
                try:
                    x_numel *= int(sv.optimization_hint(xt.numel))
                except Exception:
                    x_numel = 1 << 60
                    break
            for tree in kernel.range_trees:
                if not tree.is_reduction or tree.tensor_dim is None:
                    continue
                mapping = getattr(tree, "tree_node_mapping", {}) or {}
                free_r = [n for n in tree.nodes.values()
                          if n.name not in mapping]
                if len(free_r) < 2:
                    continue
                # Promotion removes the flat r0_index scaffold.  It is only valid
                # when every mapped reduction node has a structured reconstruction
                # expression over surviving range-tree nodes.
                aliases = getattr(tree, "_npu_reduction_index_alias_exprs", {}) or {}
                if mapping and not all(nm in aliases for nm in mapping):
                    continue
                free_sorted = sorted(free_r, key=_rdiv_key, reverse=True)
                is_dynamic = any(
                    not isinstance(n.length, (int, sympy.Integer))
                    for n in free_r
                )
                # Dual-decomp guard: only promote a CLEAN single decomposition where
                # free r-nodes are independent axes whose ∏length == flat numel. Two
                # fused reductions viewing the SAME space through DIFFERENT decomps
                # (dcgan bwd: r0_1=H*W,r0_2=N vs r0_3=H,r0_4=W,r0_2=N) overshoot numel;
                # promoting sums subset-loads N_other× (wrong). Leave to legacy folds.
                try:
                    _len_prod = 1
                    for n in free_r:
                        _len_prod *= int(sv.optimization_hint(n.length))
                    _numel_hint = int(sv.optimization_hint(tree.numel))
                except Exception:
                    continue
                if _len_prod != _numel_hint:
                    continue
                if not is_dynamic:
                    if (
                        ncfg.rtree_real_block_autotune
                        and tree.prefix == "r0_"
                    ):
                        inner_first = sorted(free_r, key=_rdiv_key)
                        tiles = {}
                        inner_prod = 1
                        for n in inner_first:
                            length = int(n.length)
                            tile = min(
                                length,
                                max(1, R_TILE_CAP // inner_prod),
                            )
                            tiles[n.name] = tile
                            inner_prod *= tile
                        if x_numel * inner_prod <= 1_048_576:
                            kernel._npu_rtree_promoted[tree.prefix] = [
                                n.name for n in free_sorted
                            ]
                            kernel._npu_rtree_dynamic[tree.prefix] = True
                            for n in free_r:
                                kernel._npu_rtree_tile[n.name] = tiles[n.name]
                                kernel._npu_rtree_node_dynamic[n.name] = True
                            continue
                    # Static: fully-resident arange tile (no loop). Requires the
                    # whole reduction product to fit one tile (<= R_TILE_CAP) and
                    # the kept-axis*reduction tensor numel under the Triton cap.
                    lengths = [int(n.length) for n in free_r]
                    r_product = 1
                    for L in lengths:
                        r_product *= L
                    if r_product <= R_TILE_CAP and x_numel * r_product <= 1_000_000:
                        kernel._npu_rtree_promoted[tree.prefix] = [
                            n.name for n in free_sorted
                        ]
                        kernel._npu_rtree_dynamic[tree.prefix] = False
                        for n in free_r:
                            kernel._npu_rtree_tile[n.name] = int(n.length)
                            kernel._npu_rtree_node_dynamic[n.name] = False
                        continue
                    # Over-cap static: can't be fully resident. Tile like the dynamic
                    # path — inner nodes resident up to R_TILE_CAP, outer node(s) get a
                    # real-block tile-LOOP with literal bounds (r0_2=77 @64 → 2 iters).
                    # Static lengths keep bounds/masks literal, no {nm}numel arg.
                    inner_first = sorted(free_r, key=_rdiv_key)  # ascending div
                    tiles = {}
                    node_looped = {}
                    inner_prod = 1
                    for n in inner_first:
                        L = int(n.length)
                        if inner_prod * L <= R_TILE_CAP:
                            # Fully resident: whole node fits the remaining budget.
                            tiles[n.name] = L
                            node_looped[n.name] = False
                            inner_prod *= L
                        else:
                            # Tile this node: as many lanes as the budget allows
                            # (>=1), the loop covers the rest of its length.
                            tile = max(1, R_TILE_CAP // inner_prod)
                            tile = min(tile, L)
                            tiles[n.name] = tile
                            node_looped[n.name] = True
                            inner_prod *= tile
                    tile_product = 1
                    for t in tiles.values():
                        tile_product *= t
                    if x_numel * tile_product > 1_048_576:
                        continue
                    # Require at least one resident node (else it degrades to a
                    # pure scalar loop with no vectorised inner tile).
                    if all(node_looped.values()):
                        continue
                    kernel._npu_rtree_promoted[tree.prefix] = [
                        n.name for n in free_sorted
                    ]
                    kernel._npu_rtree_dynamic[tree.prefix] = True
                    for n in free_r:
                        kernel._npu_rtree_tile[n.name] = tiles[n.name]
                        kernel._npu_rtree_node_dynamic[n.name] = node_looped[n.name]
                    continue
                # Dynamic: symbolic length(s). Constexpr tile per node + a runtime
                # accumulation loop (mirrors the x-tree dynamic path); the loop covers
                # any runtime size so only per-tile numel is bounded. Greedy alloc in
                # divisor-ASCENDING order (innermost first), tile clamped to length hint.
                try:
                    length_hints = {
                        n.name: int(sv.optimization_hint(n.length))
                        for n in free_r
                    }
                except Exception:
                    continue
                if any(h <= 0 for h in length_hints.values()):
                    continue
                # Per-node static/dynamic split: static-length nodes are fully resident
                # (no loop, no {nm}numel arg), only symbolic nodes get sub-tile+loop, so
                # a dynamic tree can hold static nodes (ViT r0_1=197 seq + r0_2=N dyn).
                node_is_dyn = {
                    n.name: not isinstance(n.length, (int, sympy.Integer))
                    for n in free_r
                }
                # Resident (static) nodes consume their full length up front; the
                # dynamic budget is what remains under R_TILE_CAP after them.
                static_prod = 1
                for n in free_r:
                    if not node_is_dyn[n.name]:
                        static_prod *= length_hints[n.name]
                if static_prod <= 0 or static_prod > R_TILE_CAP:
                    continue
                inner_first = sorted(free_r, key=_rdiv_key)  # ascending divisor
                tiles = {}
                inner_prod = static_prod
                ok = True
                for n in inner_first:
                    lh = length_hints[n.name]
                    if not node_is_dyn[n.name]:
                        # Fully resident: tile == full static length.
                        tiles[n.name] = lh
                        continue
                    tile = min(lh, max(1, R_TILE_CAP // inner_prod))
                    if tile <= 0:
                        ok = False
                        break
                    tiles[n.name] = tile
                    inner_prod *= tile
                if not ok:
                    continue
                tile_product = 1
                for t in tiles.values():
                    tile_product *= t
                if x_numel * tile_product > 1_048_576:
                    continue
                kernel._npu_rtree_promoted[tree.prefix] = [
                    n.name for n in free_sorted
                ]
                kernel._npu_rtree_dynamic[tree.prefix] = True
                for n in free_r:
                    kernel._npu_rtree_tile[n.name] = tiles[n.name]
                    kernel._npu_rtree_node_dynamic[n.name] = node_is_dyn[n.name]

        # Enforce the promoted-rtree + rsplit invariant uniformly for INNER and
        # OUTER reductions: if a reduction tree is both promoted and rsplit, it
        # MUST have a dynamic looped sub-axis to slice. If none qualifies (e.g.
        # static fully-resident promoted r-tree), drop promotion for that tree
        # so it cleanly takes the flat rsplit path.
        #
        # Only the two prefix-keyed dicts are popped. _npu_rtree_tile and
        # _npu_rtree_node_dynamic keep their entries -- they are keyed by node
        # name, not prefix -- and that is safe because every consumer gates on
        # promoted first: _npu_apply_promoted_rtree_lines does
        # `ordered = kernel._npu_rtree_promoted.get(tree.prefix); if not ordered:
        # continue` before touching tiles, and codegen_body's flat path checks
        # _npu_rtree_promoted before choosing the promoted branch. The one
        # reader that looks at node_dynamic without gating
        # (_npu_rsplit_pick_split_axis) runs above, before this pop.
        # Leftover entries are therefore dead data, not stale state.
        if getattr(kernel, "npu_rsplit_partial", False):
            rprefix = next(
                (t.prefix for t in kernel.range_trees if t.is_reduction), None
            )
            if rprefix is not None and kernel._npu_rtree_promoted.get(rprefix):
                pick = _npu_rsplit_pick_split_axis(kernel, require_dynamic=True)
                if pick is not None:
                    kernel.npu_rsplit_axis = pick[0]
                else:
                    kernel._npu_rtree_promoted.pop(rprefix, None)
                    kernel._npu_rtree_dynamic.pop(rprefix, None)
                    kernel.npu_rsplit_axis = None

        # Compute old_dense_size BEFORE tensor_dim mutation (matches codegen_body output).
        orig_ndim = sum(int(tree.tensor_dim is not None) for tree in kernel.range_trees)
        original_dims = {tree.prefix: tree.tensor_dim for tree in kernel.range_trees}
        old_sizes = ["1"] * orig_ndim
        for tree in kernel.range_trees:
            if tree.tensor_dim is None:
                continue
            if not tree.is_reduction or kernel.inside_reduction:
                old_sizes[tree.tensor_dim] = f"{tree.prefix.upper()}BLOCK"
        old_dense_size = f"[{', '.join(old_sizes)}]"
        old_reduction_dim = orig_ndim - 1 if not kernel.no_x_dim else 1
        old_slice = "[" + ", ".join([":"] * (orig_ndim - 1) + ["None"]) + "]"

        # Cross-tree slot order. Deviate from declaration order only when the hook
        # permuted the trees (_npu_tile_permuted). Upstream's tensor_dim doesn't match
        # range_trees order (built Y-before-X, but X.tensor_dim=0/Y=1), so for un-permuted
        # kernels keep the declaration-order walk — sorting by tensor_dim would flip Y/X
        # slots and break MTE coalescing.
        slot_order = sorted(
            kernel.range_trees,
            key=lambda t: t.tensor_dim if t.tensor_dim is not None else len(kernel.range_trees),
        ) if getattr(kernel, "_npu_tile_permuted", False) else list(kernel.range_trees)

        r_tensor_dim = 0
        for tree in slot_order:
            tree.var_tensor_dims = dict()
            if not tree.is_reduction and not kernel.no_x_dim:
                # Slot assignment: smallest divisor (stride-1 axis) takes the innermost
                # slot so tl.arange[...,:] sits on the contiguous axis (single aligned
                # MTE burst per row). Insertion order is unreliable (fx may insert axes
                # stride-permuted), so sort free nodes by divisor descending: largest ->
                # slot 0 (outermost), smallest -> last slot (innermost).
                free_nodes = [
                    node for node in tree.nodes.values()
                    if node.name not in tree.tree_node_mapping
                ]

                def _divisor_sort_key(n):
                    if isinstance(n.divisor, (int, sympy.Integer)):
                        return int(n.divisor)
                    return int(V.graph.sizevars.optimization_hint(n.divisor))

                free_nodes.sort(key=_divisor_sort_key, reverse=True)
                # Scalar odometer axes (tile-1 strided, behind a contiguous burst) hold
                # no register tensor-dim slot; recorded on the tree so header codegen
                # emits them as offset-only scalars and ndim excludes them.
                _scalar_odo = _npu_scalar_odometer_axis_names(kernel, tree)
                tree._npu_scalar_odometer = _scalar_odo
                _tiled_nodes = [n for n in free_nodes if n.name not in _scalar_odo]
                if _tiled_nodes and tree.tensor_dim is not None:
                    # Anchor the X-tree primary slot at its first TILED sub-node
                    # so dense_size_str() emits XBLOCK at the correct slot
                    # when tree iteration order has been re-shuffled.
                    tree.tensor_dim = r_tensor_dim
                for node in free_nodes:
                    if node.name in _scalar_odo:
                        continue  # scalar odometer axis: no register slot
                    tree.var_tensor_dims[node.name] = r_tensor_dim
                    r_tensor_dim += 1
            elif (
                tree.is_reduction
                and tree.tensor_dim is not None
                and tree.prefix in getattr(kernel, "_npu_rtree_promoted", {})
            ):
                # Promoted reduction tree: each free sub-node becomes its own real tile
                # dim (like the X-tree), not a single R0_BLOCK + nested scalar loops.
                # Slot order = cached divisor-descending (stride-1 node innermost) so the
                # inner tl.arange lands on the stride-1 axis; tensor_dim anchors the first
                # r-slot so r_tree_slot discovery finds the reduction start.
                ordered_names = kernel._npu_rtree_promoted[tree.prefix]
                tree.tensor_dim = r_tensor_dim
                for nm in ordered_names:
                    tree.var_tensor_dims[nm] = r_tensor_dim
                    r_tensor_dim += 1
            elif tree.tensor_dim is not None:
                tree.tensor_dim = r_tensor_dim
                # Bump for EVERY reduction tree so multi-reduction-dim kernels
                # (e.g. triton.tile_reductions=True var_mean over >=2 dims) get
                # DISTINCT r-slots (r0_->N, r1_->N+1, ...). The data side already
                # lays these out as 3D [x, R0_BLOCK, R1_BLOCK]; the index bases
                # (sizes[tensor_dim]=":") and dense_size_str() key off tensor_dim,
                # so without distinct slots r0_/r1_ collide at one slot and the
                # load/broadcast shapes mismatch (Cannot broadcast ... [2,2,1],
                # [2,1,2]). For single-reduction kernels this is a no-op (the only
                # r-tree's tensor_dim is unchanged), keeping them byte-identical;
                # the permuted case already bumped, also unchanged.
                r_tensor_dim += 1

        kernel._linearize_applied = True

        lines = []
        for i, line in enumerate(kernel.body._lines):
            if line not in matcher:
                lines.append(line)
        kernel.body._lines = lines

        # Reset body and regenerate the NPU range tree header, preserving ALL existing
        # body lines (post-matcher): first-pass reduction loops and post_loop_combine
        # results flushed into body by disable_reduction(). Saving only tl.full lines
        # discarded those, causing NameError for reduction results in the second pass.
        saved_body_lines = list(kernel.body._lines)
        kernel.body = IndentedBuffer()
        # The body object was replaced: re-apply the writeline interception so
        # post-rebuild emissions keep the born-deferred treatment (the fresh
        # buffer's own writeline is the pre-patch original). The registry is
        # disarmed by then, so re-injected plain lines pass through and
        # already-deferred objects render at output time as before.
        kernel.body.writeline = _NPUEmissionProxy(
            kernel.body, kernel, orig_write=kernel.body.writeline
        ).writeline
        # Call codegen_range_tree (uses NPU-overridden iteration_ranges_get_pid
        # to emit linearize-mode pid: (group_base + i) instead of tl.program_id(0))
        kernel.codegen_range_tree()
        # Re-inject saved body lines after the header, filtering out stale r-tree base
        # arange lines (rbase/r0_base) emitted by the first pass with the old 2D shape
        # [None, :]; the correct shape is re-emitted by the call above.
        reduction_base_names = [f"{prefix}base" for prefix in kernel.get_reduction_prefixes()]
        stale_rbase_prefixes = tuple(
            f"{tree.prefix}base = tl.arange"
            for tree in kernel.range_trees
            if tree.is_reduction
        )
        stale_rbase_prefixes += tuple(
            f"rbase = {tree.prefix}base"
            for tree in kernel.range_trees
            if tree.is_reduction
        )
        stale_rbase_prefixes += tuple(
            f"{base_name} = tl.arange"
            for base_name in reduction_base_names
        )
        stale_rbase_prefixes += tuple(
            f"rbase = {base_name}"
            for base_name in reduction_base_names
        )
        # Persistent reductions emit r0_index/r0_offset/r0_mask/roffset/rindex
        # during __init__ with the pre-linearize 2D shape [None, :]; filter those
        # stale lines so the authoritative post-linearize header above is not
        # overwritten inside ``for i in range(group_size):``.
        for tree in kernel.range_trees:
            if tree.is_reduction and not tree.is_loop:
                p = tree.prefix
                stale_rbase_prefixes += (
                    f"{p}index = ",
                    f"{p}offset = ",
                    f"{p}mask = ",
                )
        if any(t.is_reduction and not t.is_loop for t in kernel.range_trees):
            stale_rbase_prefixes += ("roffset = ", "rindex = ")
        # Lines emitted by the first codegen_range_tree() pass (pre-linearize
        # tree layout) were recorded at emission time. The call above re-emits
        # the header for the linearized layout, so exactly those recorded lines
        # are stale. Match by exact text with a per-line count (not a prefix
        # scan), so an identical assignment emitted later by a reduction pass is
        # kept once the recorded occurrence has been consumed.
        stale_first_pass_ranges: dict[str, int] = {}
        for recorded in getattr(kernel, "_npu_first_pass_range_lines", ()):
            stale_first_pass_ranges[recorded] = (
                stale_first_pass_ranges.get(recorded, 0) + 1
            )
        for line in saved_body_lines:
            stripped = line.strip() if isinstance(line, str) else ""
            if stale_rbase_prefixes and isinstance(line, str) and stripped.startswith(stale_rbase_prefixes):
                continue
            if (
                isinstance(line, str)
                and stale_first_pass_ranges.get(line, 0) > 0
            ):
                stale_first_pass_ranges[line] -= 1
                continue
            kernel.body.writeline(line)

        # Detect r-tree split info for codegen_body override.
        # Store on kernel so codegen_body() can generate nested loops.
        if kernel.inside_reduction:
            for tree in kernel.range_trees:
                if not tree.is_reduction or not tree.is_loop:
                    continue
                # Promoted r-trees use the real-block multi-tile path (per-node
                # slots already assigned above; header + sum-collapse handle the
                # rest). They have NO inner/outer split and NO nested loops, so
                # skip building _r_linearize_info entirely — codegen_body falls
                # through to the standard path for them.
                if tree.prefix in getattr(kernel, "_npu_rtree_promoted", {}):
                    continue
                if getattr(kernel, "npu_rsplit_partial", False):
                    continue
                all_nodes = list(tree.nodes.values())
                if len(all_nodes) < 2:
                    continue
                r_tree_node_mapping = getattr(tree, 'tree_node_mapping', {})
                free_nodes = [n for n in all_nodes if n.name not in r_tree_node_mapping]
                if len(free_nodes) < 2:
                    continue

                # Sort by divisor: smallest divisor = innermost (vectorized) node.
                # For dynamic divisors, use size_hint to determine ordering.
                def _divisor_sort_key(n):
                    if isinstance(n.divisor, (int, sympy.Integer)):
                        return int(n.divisor)
                    return int(V.graph.sizevars.optimization_hint(n.divisor))
                free_nodes_sorted = sorted(free_nodes, key=_divisor_sort_key)
                inner_node = free_nodes_sorted[0]
                outer_nodes = free_nodes_sorted[1:]


                # Dual-view sub-axis partition: an outer node whose flat span
                # (divisor*length) fits within the inner node's span re-decomposes the
                # SAME flat block; emitting it as a for loop double-counts the reduction
                # and collides int32 loop var vs int64 tensor decomp. Keep only genuine
                # outer axes (span > inner block) via optimization_hint containment.
                if outer_nodes and ncfg.fold_dualview_rnode:
                    sv = V.graph.sizevars
                    inner_span = int(sv.optimization_hint(inner_node.length))
                    outer_nodes = [
                        o for o in outer_nodes
                        if int(sv.optimization_hint(o.divisor))
                        * int(sv.optimization_hint(o.length)) > inner_span
                    ]

                # Dual-view collapse: when inner_node.length == tree.numel, outer
                # nodes are alternative decomp views of the same flat axis, not
                # independent sub-axes. Wrapping them in for loops re-runs the inner
                # loop ∏outer.length times (quadratic blowup). Drop the outer loops;
                # the per-element decomp lines in indexing_code stay valid as tensors.
                if outer_nodes:
                    try:
                        inner_eq_tree = V.graph.sizevars.statically_known_equals(
                            inner_node.length, tree.numel
                        )
                    except Exception:
                        inner_eq_tree = bool(inner_node.length == tree.numel)
                    if inner_eq_tree:
                        outer_nodes = []


                # Small outer-node collapse: flatten small outer nodes into the inner
                # vectorized loop (reduction as one flat [N×H×W] axis), avoiding nested
                # scalar loops. Heuristic: ∏outer_lengths ≤ 256 OR all lengths ≤ 8.
                # Gate flatten_small_outer_rnodes (default OFF — superseded by rtree
                # real-block promotion; kept as opt-in legacy).
                if outer_nodes and ncfg.flatten_small_outer_rnodes:
                    sv = V.graph.sizevars
                    outer_lengths = []
                    all_small = True
                    outer_product = 1
                    for onode in outer_nodes:
                        try:
                            olen = int(sv.optimization_hint(onode.length))
                            outer_lengths.append(olen)
                            outer_product *= olen
                            if olen > 8:
                                all_small = False
                        except Exception:
                            # If length is symbolic, conservatively keep the loop
                            all_small = False
                            outer_lengths.append("?")
                            outer_product = 999999  # large sentinel

                    # Flatten if: all dims ≤ 8 OR product ≤ 256
                    should_flatten = all_small or outer_product <= 256


                    if should_flatten:
                        # Flatten: treat the entire tree.numel as the inner loop
                        outer_nodes = []
                        # Update inner_len to cover the full reduction space
                        inner_len = tree.numel
                    else:
                        # Keep the nested loops
                        inner_len = inner_node.length
                else:
                    # No outer nodes or gate disabled
                    inner_len = inner_node.length
                kernel._r_linearize_info = {
                    'tree': tree,
                    'inner_node': inner_node,
                    'inner_len': inner_len,
                    'outer_nodes': outer_nodes,
                }
                kernel.linearize_info = kernel._r_linearize_info

                # Immediately rewrite any flat r-loop already flushed into
                # kernel.body (e.g. the first reduction pass in a fused
                # mean+variance kernel). codegen_body's in-place rewrite only
                # triggers when buffers are empty, but at codegen_kernel time
                # the second pass's buffers are still populated.
                self._rewrite_flat_r_loop_inplace(kernel, kernel._r_linearize_info)

        normalize_single_dim_reduction = False
        if kernel.inside_reduction and kernel.range_trees[-1].is_loop:
            new_code = IndentedBuffer()
            new_code.writeline(f"rbase = {kernel.iteration_ranges_ranges_code(kernel.range_trees[-1])}")
            new_code.splice(kernel.body)
            kernel.body._lines = new_code._lines

            reduction_prefixes = kernel.get_reduction_prefixes()
            normalized_rbase = kernel.iteration_ranges_ranges_code(kernel.range_trees[-1])
            normalize_single_dim_reduction = (
                len(reduction_prefixes) == 1 and "[None" not in normalized_rbase
            )
            if normalize_single_dim_reduction:
                prefix = reduction_prefixes[0]
                base_name = f"{prefix}base"
                filtered_lines = []
                inserted_base = False
                for line in kernel.body._lines:
                    if not isinstance(line, str):
                        filtered_lines.append(line)
                        continue
                    stripped = line.strip()
                    indent = line[:len(line) - len(line.lstrip())] if stripped else ""
                    if stripped == f"rbase = {normalized_rbase}":
                        filtered_lines.append(line)
                        if not inserted_base:
                            filtered_lines.append(f"{indent}{base_name} = {normalized_rbase}")
                            inserted_base = True
                        continue
                    if stripped.startswith(f"{base_name} = tl.arange"):
                        continue
                    filtered_lines.append(line)
                kernel.body._lines = filtered_lines

        # Compute the real linearized dense_size and reduction_dim.
        real_ndim = kernel.triton_tensor_ndim()

        # Two real_sizes strategies: permuted kernels (hook moved tensor_dim cross-
        # tree, e.g. R→0) index by tree.tensor_dim so slots match old_sizes; un-permuted
        # keep the sequential dim_idx walk (tensor_dim-indexing there mis-slots tl.full/
        # tl.broadcast_to shapes), so we deviate only when the hook moved a tree.
        real_sizes = ["1"] * real_ndim
        pointwise_slots = {}
        # Slots are assigned from zero; bounds checks reject invalid metadata.
        reduction_slots = {}
        final_slots = {}
        permuted = getattr(kernel, "_npu_tile_permuted", False)

        # Free x-sub-node slot order MUST match var_tensor_dims (divisor-descending);
        # the legacy reversed-insertion fill only coincides when insertion == divisor
        # order, else dense_size mis-slots real_block_xN and every XBLOCK>1 fails to
        # compile. _ordered_free_nodes pairs each node with its authoritative slot,
        # falling back to the legacy slot only when var_tensor_dims is unavailable.
        def _ordered_free_nodes(tree, base_slot):
            # Scalar odometer axes carry no register tile dim (real_block==1, no vtd
            # slot); drop them from the slot fill, else the all(...in vtd) check fails
            # (mis-slotting tiled axes) or a bogus slot is injected for a size-1 axis.
            _scalar_odo = getattr(tree, "_npu_scalar_odometer", None) or set()
            free = [
                n for n in tree.nodes.values()
                if n.name not in getattr(tree, 'tree_node_mapping', {})
                and n.name not in _scalar_odo
            ]
            vtd = getattr(tree, "var_tensor_dims", None) or {}
            if vtd and all(n.name in vtd for n in free):
                return [(vtd[n.name], n) for n in free]
            # Legacy fallback: reversed insertion order with incrementing slot.
            return [(base_slot + i, n) for i, n in enumerate(reversed(free))]

        if permuted:
            for tree in kernel.range_trees:
                if tree.tensor_dim is None:
                    continue
                final_slots[tree.prefix] = []
                slot = tree.tensor_dim
                if not tree.is_reduction:
                    node_block_constexpr = getattr(tree, "node_block_constexpr", {}) or {}
                    for node_slot, node in _ordered_free_nodes(tree, slot):
                        final_slots[tree.prefix].append(node_slot)
                        if 0 <= node_slot < real_ndim:
                            pointwise_slots[node.name] = node_slot
                            real_sizes[node_slot] = node_block_constexpr.get(
                                node.name, f"real_block_{node.name}"
                            )
                elif kernel.inside_reduction:
                    if tree.prefix in getattr(kernel, "_npu_rtree_promoted", {}):
                        # Promoted r-tree: each free r-node fills its own slot with
                        # its per-node block token (not a single R0_BLOCK). Static
                        # nodes use real_block_{node}; symbolic use the constexpr tile
                        # {node}_blk. Classified per-node so a dynamic tree can hold
                        # static nodes (ViT mixed seq+batch).
                        _ndyn = getattr(kernel, "_npu_rtree_node_dynamic", {})
                        for node_slot, node in _ordered_free_nodes(tree, slot):
                            final_slots[tree.prefix].append(node_slot)
                            if 0 <= node_slot < real_ndim:
                                reduction_slots[node.name] = node_slot
                                real_sizes[node_slot] = (
                                    f"{node.name}_blk" if _ndyn.get(node.name)
                                    else f"real_block_{node.name}"
                                )
                    else:
                        real_sizes[slot] = f"{tree.prefix.upper()}BLOCK"
                        final_slots[tree.prefix].append(slot)
                        for _, node in _ordered_free_nodes(tree, slot):
                            reduction_slots[node.name] = slot
        else:
            dim_idx = 0
            for tree in kernel.range_trees:
                if tree.tensor_dim is None:
                    continue
                final_slots[tree.prefix] = []
                if not tree.is_reduction:
                    node_block_constexpr = getattr(tree, "node_block_constexpr", {}) or {}
                    for node_slot, node in _ordered_free_nodes(tree, dim_idx):
                        final_slots[tree.prefix].append(node_slot)
                        if 0 <= node_slot < real_ndim:
                            pointwise_slots[node.name] = node_slot
                            real_sizes[node_slot] = node_block_constexpr.get(
                                node.name, f"real_block_{node.name}"
                            )
                        dim_idx = max(dim_idx, node_slot + 1)
                elif kernel.inside_reduction:
                    if tree.prefix in getattr(kernel, "_npu_rtree_promoted", {}):
                        _ndyn = getattr(kernel, "_npu_rtree_node_dynamic", {})
                        for node_slot, node in _ordered_free_nodes(tree, dim_idx):
                            final_slots[tree.prefix].append(node_slot)
                            if 0 <= node_slot < real_ndim:
                                reduction_slots[node.name] = node_slot
                                real_sizes[node_slot] = (
                                    f"{node.name}_blk" if _ndyn.get(node.name)
                                    else f"real_block_{node.name}"
                                )
                            dim_idx = max(dim_idx, node_slot + 1)
                    else:
                        real_sizes[dim_idx] = f"{tree.prefix.upper()}BLOCK"
                        final_slots[tree.prefix].append(dim_idx)
                        for _, node in _ordered_free_nodes(tree, dim_idx):
                            reduction_slots[node.name] = dim_idx
                        dim_idx += 1
        real_dense_size = f"[{', '.join(real_sizes)}]"
        # Assertions are emitted before register axes are split. Reconstruct
        # their expected shapes separately; never mutate live CSE metadata.
        # Promoted r-trees also need reconstruction: each free node occupies a
        # register slot, unlike the pre-linearization [1, R0_BLOCK] assertions.
        if (
            config.test_configs.runtime_triton_shape_assert
            and sum(t.is_reduction and t.tensor_dim is not None for t in kernel.range_trees) <= 1
            and all(
                not t.is_loop
                or t.prefix in getattr(kernel, "_npu_rtree_promoted", {})
                or len(_ordered_free_nodes(t, 0)) <= 1
                for t in kernel.range_trees if t.is_reduction
            )
        ):
            from types import SimpleNamespace
            from torch._inductor.shape_propagation import (
                ShapePropagationOpsHandler, get_broadcasted_shape,
            )

            shape_handler = ShapePropagationOpsHandler()
            promoted_rtree = bool(getattr(kernel, "_npu_rtree_promoted", {}))
            shapes = {}
            aliases = {}
            range_names = {v.name for v in kernel.range_tree_nodes}
            scalar_names = set()
            index_slots = {**pointwise_slots, **reduction_slots}
            for tree in kernel.range_trees:
                aliases.update(tree.tree_node_mapping)
                scalar_names.update(getattr(tree, "_npu_scalar_odometer", ()) or ())
                if tree.tensor_dim is None:
                    scalar_names.update(n.name for n in tree.nodes.values())

            def reduction_shape(shape):
                if shape == ():
                    return ()
                if shape is None or len(shape) != orig_ndim:
                    return None
                result = [1] * real_ndim
                for tree in kernel.range_trees:
                    dim = original_dims[tree.prefix]
                    if dim is None or shape[dim] == 1 or str(shape[dim]) == "1":
                        continue
                    if str(shape[dim]) != f"{tree.prefix.upper()}BLOCK":
                        return None
                    slots = final_slots.get(tree.prefix)
                    if not slots:
                        # A scalar output tree has no register axis after linearization.
                        if not tree.is_reduction and _npu_numel_is_one(tree.numel):
                            continue
                        return None
                    for slot in slots:
                        if slot < 0 or slot >= real_ndim:
                            return None
                        result[slot] = real_sizes[slot]
                return tuple(result)

            def index_shape(index):
                names = {v.name for v in index.free_symbols}
                for _ in range(len(aliases)):
                    expanded = set()
                    for name in names:
                        if name in aliases:
                            expanded.update(v.name for v in aliases[name].free_symbols)
                        else:
                            expanded.add(name)
                    if expanded == names:
                        break
                    names = expanded
                if (names & range_names) - index_slots.keys() - scalar_names:
                    return None
                shape = [1] * real_ndim
                for name in names & index_slots.keys():
                    shape[index_slots[name]] = real_sizes[index_slots[name]]
                result = tuple(shape) if names & index_slots.keys() else ()
                for name in names & kernel.cse.varname_map.keys():
                    if shapes.get(name) is None:
                        return None
                    result = get_broadcasted_shape(result, shapes[name])
                return result

            def shape_arg(arg):
                if isinstance(arg, CSEVariable):
                    return SimpleNamespace(shape=shapes.get(arg.name))
                return arg

            for name, var in kernel.cse.varname_map.items():
                shape = () if var.shape == () else None
                if isinstance(var, NPUTritonCSEVariable):
                    index, op = var._npu_load_index, var._npu_shape_op
                    if index is not None:
                        shape = index_shape(index)
                        if (
                            shape == ()
                            and (
                                not _npu_kernel_is_degenerate(kernel)
                                or getattr(var, "_npu_masked_scalar_load", False)
                            )
                            and (var.shape is None or tuple(var.shape) != ())
                        ):
                            # codegen_kernel strips scalar broadcasts only for
                            # degenerate kernels. Use the same predicate here so
                            # assertions match the emitted value, including casts.
                            # NOTE: a None out of this helper is fail-open
                            # (assertion dropped), unlike the promoted_rtree
                            # branch below; see _npu_masked_scalar_load_shape.
                            shape = (
                                None
                                if var.shape is None
                                else _npu_masked_scalar_load_shape(
                                    var.shape, reduction_shape
                                )
                            )
                        elif promoted_rtree and shape is not None:
                            # Partial indices understate the broadcast load's
                            # rank. Fill only its singleton axes from the recorded
                            # full-block shape in the linearized layout.
                            recorded = (
                                reduction_shape(tuple(var.shape))
                                if var.shape is not None else None
                            )
                            if recorded:
                                if len(shape) == len(recorded):
                                    shape = tuple(
                                        slot if str(own) == "1" else own
                                        for own, slot in zip(shape, recorded)
                                    )
                    elif op is not None:
                        opname, args, kwargs = op
                        if opname in ("index_expr", "value_expr"):
                            if is_sympy_integer_like(args[0]) and var.shape is not None:
                                shape = _npu_constant_index_assert_shape(
                                    var.shape, orig_ndim, real_ndim
                                )
                            elif getattr(var, "_npu_dense_broadcast_shape", None) is not None:
                                shape = reduction_shape(var._npu_dense_broadcast_shape)
                            else:
                                shape = index_shape(args[0])
                        elif opname == "constant":
                            shape = () if var.shape == () else (1,) * real_ndim
                        else:
                            shape = getattr(shape_handler, opname)(
                                *(shape_arg(a) for a in args),
                                **{key: shape_arg(value) for key, value in kwargs.items()},
                            )
                    elif var._npu_reduction_shape is not None:
                        shape = reduction_shape(var._npu_reduction_shape)
                # Unknown sources stay unknown throughout their consumer chain.
                # Keep their original expected shapes instead of guessing.
                shapes[name] = tuple(shape) if shape is not None else None

            kernel._npu_assert_shapes = shapes
        # R-tree's actual slot. If the hook pushed it to an outer slot, upstream's
        # tl.sum(_, ndim-nreduce) still assumes last-dim; rewrite the dim arg to match.
        # real_reduction_dim = where R lives; old_reduction_dim = what upstream emitted.
        r_tree_slot = None
        if kernel.inside_reduction:
            for t in kernel.range_trees:
                if t.is_reduction and t.tensor_dim is not None:
                    r_tree_slot = t.tensor_dim
                    break
        real_reduction_dim = 1 if kernel.no_x_dim else (r_tree_slot if r_tree_slot is not None else real_ndim - 1)

        # real_ndim can be 0 for a fully-collapsed scalar kernel (no_x_dim with
        # its single reduction reduced away — e.g. speech_transformer's
        # ``.sum()``-to-scalar inference kernels). There is no dense_size slot or
        # reduction slice to rewrite in that case, so build an empty slice and
        # let the fixup below no-op (old_dense_size won't appear as ``[]``).
        new_slice_sizes = [":"] * real_ndim
        if real_ndim == 0:
            new_slice = "[]"
        else:
            if r_tree_slot is not None and 0 <= r_tree_slot < real_ndim:
                new_slice_sizes[r_tree_slot] = "None"
            else:
                new_slice_sizes[-1] = "None"
            new_slice = "[" + ", ".join(new_slice_sizes) + "]"
        # Fire fixup whenever linearized dense_size differs, not only on ndim change:
        # even at matching ndim the slot tokens differ ([XBLOCK,R0_BLOCK] ->
        # [real_block_x0,R0_BLOCK]), and a raw XBLOCK left in tl.full/tl.broadcast_to
        # lets autotune pick an XBLOCK far larger than real_block_x0 and overrun UB.
        needs_fixup = (real_ndim != orig_ndim) or (old_dense_size != real_dense_size)

        # When any reduction tree is promoted to real-block multi-tile, the sum
        # lines are rewritten by _rewrite_promoted_rtree_body below (reshape-
        # collapse + all-r-slot resize). Suppress the generic single-slot sum
        # rewrites here so the two passes don't fight. tl.full / tl.broadcast_to
        # dense_size replacement still runs (shared with the x-path).
        _promoted_any = bool(getattr(kernel, "_npu_rtree_promoted", {}))
        r_slots = {
            t.tensor_dim
            for t in kernel.range_trees
            if t.is_reduction and t.tensor_dim is not None
        }
        row_state_sizes = [
            real_sizes[i]
            for i in range(real_ndim)
            if i not in r_slots
        ]
        row_state_size_str = f"[{', '.join(row_state_sizes)}]"
        old_scalar_size_str = f"[{', '.join(old_sizes[:old_reduction_dim])}]"
        # Bind the deferred online-softmax lines to the final layout: their
        # dim and resize text is rendered from this state at output time.
        state = getattr(kernel, "_npu_lin_layout_state", None)
        if state is not None and not _promoted_any:
            state.finalize(real_sizes, r_slots, real_reduction_dim)
        for buf in [kernel.loads, kernel.body, kernel.compute, kernel.stores,
                    kernel.post_loop_combine, kernel.post_loop_store]:
            for i, candidate in enumerate(buf._lines):
                if isinstance(candidate, _NPUDeferredLine):
                    # The deferred lines render from the finalized layout
                    # state; the string fixups below must not touch them.
                    # On the rtree-promotion path there is no finalize, so
                    # materialize the pre-linearize render and let the
                    # generic fixups treat it like any upstream line.
                    if not _promoted_any:
                        continue
                    candidate = candidate()
                    buf._lines[i] = candidate
                if isinstance(candidate, str):
                    def _get():
                        return buf._lines[i]

                    def _set(new, _i=i):
                        buf._lines[_i] = new
                elif hasattr(candidate, "line") and isinstance(candidate.line, str):
                    def _get(_c=candidate):
                        return _c.line

                    def _set(new, _c=candidate):
                        _c.line = new
                else:
                    continue
                if needs_fixup:
                    if old_dense_size in _get():
                        _set(_get().replace(old_dense_size, real_dense_size))
                    # block-pointer loads are emitted before linearize re-anchors
                    # the r-tree: their [None, :] slicing mismatches the
                    # re-anchored [R0, 1], so re-slice to [:, None].
                    if (
                        not _promoted_any
                        and orig_ndim == 2
                        and r_tree_slot == 0
                        and "tl.load(" in _get()
                        and _get().rstrip().endswith("[None, :]")
                    ):
                        _set(_get().replace("[None, :]", "[:, None]"))
                    # Constants are emitted while the kernel still has one slot
                    # per range tree.  Splitting a tree into several register
                    # axes changes the final rank without changing a constant's
                    # singleton extent.  Preserve shaped-constant semantics, but
                    # extend its singleton shape to the final rank so consumers
                    # and stores can broadcast it against the linearized tile.
                    rewritten = _npu_rewrite_singleton_full(_get(), orig_ndim, real_ndim)
                    if rewritten != _get():
                        _set(rewritten)
                    if (not _promoted_any) and old_slice in _get() and f", {old_reduction_dim})" in _get():
                        _set(_get().replace(
                            f", {old_reduction_dim})", f", {real_reduction_dim})"
                        ).replace(old_slice, new_slice))
                # Independent dim fixup: upstream tl.sum(_, ndim-nreduce) hardcodes the
                # last slot. After the hook permutes R off it, the resize slice is right
                # but the dim arg inside tl.sum/max/min/triton_helpers still points at X.
                # Rewrite to R's slot, restricted to reduction-call lines so unrelated
                # ", 1)" (tl.full([1],...), tuples) aren't mangled.
                if (kernel.inside_reduction and (not _promoted_any)
                        and old_reduction_dim != real_reduction_dim):
                    line = _get()
                    if (
                        f", {old_reduction_dim})" in line
                        and "npu_triton_helpers." not in line
                        and any(tok in line for tok in (
                            "tl.sum(", "tl.max(", "tl.min(", "tl.prod(",
                            "tl.argmax(", "tl.argmin(", "tl.reduce(",
                            "tl.xor_sum(", "triton_helpers.",
                        ))
                    ):
                        _set(line.replace(
                            f", {old_reduction_dim})",
                            f", {real_reduction_dim})",
                        ))
                if normalize_single_dim_reduction and "tl.full([XBLOCK, 1], 0, tl.int32)" in _get():
                    _set(_get().replace(
                        "tl.full([XBLOCK, 1], 0, tl.int32)",
                        "tl.full([1], 0, tl.int32)",
                    ))
                if 'tl.program_id(0)' in _get():
                    _set(_get().replace('tl.program_id(0)', '(group_base + i)'))
        if getattr(kernel, "_npu_rtree_promoted", {}):
            # The flat ``for r0_offset`` loop does NOT exist in kernel.body yet
            # — it is generated later by codegen_body() from the pending
            # buffers. Stash the slot metadata so codegen_body can run the
            # real-block rewrite AFTER it materializes the loop.
            kernel._npu_rtree_rewrite_info = {
                "real_sizes": list(real_sizes),
                "real_ndim": real_ndim,
            }

    def codegen_node_schedule_with_kernel(self, node_schedule, kernel):
        """
        Override to track index_vars and var_ranges per node (needed for linearize mode).

        The linearize preamble is emitted here rather than in codegen_node_schedule
        so that every entry point gets it: upstream's
        generate_kernel_code_from_nodes (benchmark codegen) and process_kernel
        (combo sub-kernels) call this method directly. Without the pre-body
        re-permute + post-body linearize those paths emit a body that reads
        x0/x0mask/x0_blocks without ever defining them, so the kernel fails to
        compile.
        """
        # Wide constants already keep the kernel's i64 pointers at emission.
        # Make the same decision before emitting values, reduction identities and checks.
        if any(
            _npu_body_has_wide_int64_constant(body)
            for node in node_schedule
            if (body := getattr(node, "_body", None)) is not None
        ):
            kernel._npu_int64_exempt = True

        # Kernel-level int64 exemption: kernels containing
        # inductor_randint need true i64 semantics end to end. The
        # randint64 lowering evaluates low/high through ops.value_expr(int64)
        # and emits the seed as a plain buffer load (no ops.load_seed), so the
        # op is only identifiable at scheduling time, before any int64
        # demotion point fires; demoting bounds/values to i32 wraps them
        # silently past 2**31.
        # Resolved at scheduling time, not module import: the op registers
        # with torch._inductor, which is not guaranteed to be loaded when
        # this module imports. Identity match is stable under alias/rename.
        rng_i64_exempt_ops = (torch.ops.prims.inductor_randint.default,)
        # int64 bitwise/shift ops (issue #6295): see _I64_BITWISE_PACKETS at
        # module scope (built once, not per kernel).
        i64_bitwise_packets = _I64_BITWISE_PACKETS
        for node in node_schedule:
            if node is DisableReduction or node is EnableReduction:
                continue
            # randint64 sampling is exact on every span for both SoC
            # routes (the vendor signed-i64 helper is bitwise-equal to the
            # upstream u64 implementation), so no span that eager accepts
            # needs to be diverted away from triton codegen.
            if any(
                fx_node.target in rng_i64_exempt_ops
                or (
                    fx_node.target in (
                        torch.ops.aten.div.Tensor_mode,
                        torch.ops.aten.div.Scalar_mode,
                    )
                    and fx_node.meta["val"].dtype == torch.int64
                )
                or (
                    isinstance(fx_node.target, torch._ops.OpOverload)
                    and fx_node.target.overloadpacket in i64_bitwise_packets
                    and getattr(fx_node.meta.get("val"), "dtype", None) == torch.int64
                )
                for fx_node in node.node.get_origins()
            ):
                kernel._npu_int64_exempt = True
                break
        # Honor native-i64 admission before emitting values and dtype checks,
        # through the same helper the signature emission uses.
        if _npu_native_i64_admitted(kernel):
            kernel._npu_int64_exempt = True

        if kernel._npu_linearize:
            kernel.var_ranges_per_node = []
            kernel.index_vars_per_node = []
            # Pre-permute tensor_dim per range_tree from the actual memory strides
            # of node_schedule reads/writes. Must run BEFORE the body codegen:
            # that pass emits body lines (tl.full, tl.broadcast_to, tl.sum) by
            # stringifying dense_size_str() at emit time, so a later tensor_dim
            # change leaves stale shapes. See _npu_repermute_tensor_dims.
            self._npu_repermute_tensor_dims(kernel, kernel.features)

        with kernel:
            stack = contextlib.ExitStack()
            all_indexing = {}

            # First pass: collect indexing and decide inplace updates
            for node in node_schedule:
                if node is DisableReduction:
                    stack.enter_context(kernel.disable_reduction())
                elif node is EnableReduction:
                    stack.close()
                else:
                    # FusedMixOrderReductions keeps two reduction orders (inner
                    # and outer sub-node) in one kernel, so a buffer can be read
                    # through one index map and written through the other.
                    # SchedulerNode.decide_inplace_update only checks for a
                    # single index map in the fused node and would let the
                    # epilogue bind its output in place over an input; the
                    # RSPLIT chunk that stores first then overwrites data the
                    # remaining chunks still load (test_max_reads_limits_fusion
                    # gradients inflated ~4x). Skip donation for mix-order
                    # kernels only. This is scoped to the NPU scheduling pass,
                    # not a global monkeypatch on SchedulerNode.
                    if not getattr(kernel, "mix_order_reduction", False):
                        node.decide_inplace_update()
                    index_vars = kernel.split_and_set_ranges(node.get_ranges())
                    all_indexing.update(
                        dict.fromkeys(
                            node._body.indexing_from_args(index_vars).values()
                        )
                    )

            kernel.finalize_indexing(all_indexing.keys())

            # Decide cross-core rsplit BEFORE Pass 2 codegen so loads, masks,
            # reduction guards, loop bounds, and workspace stores are emitted
            # natively without post-hoc source rewriting.
            if (
                getattr(kernel, "_npu_allow_rsplit", False)
                and not getattr(kernel, "npu_rsplit_partial", False)
                and _npu_rsplit_outer_applicable(kernel, require_output_binding=False)
            ):
                target_out = _npu_rsplit_live_output_name(kernel, node_schedule)
                if target_out is not None and not _npu_rsplit_dtype_blocked(
                    target_out
                ):
                    kernel._npu_rsplit_target_out = target_out
                    if kernel._npu_ensure_rsplit_workspace() is not None:
                        kernel.npu_rsplit_partial = True
                    else:
                        kernel._npu_rsplit_target_out = None

            # Second pass: actual codegen
            for node in node_schedule:
                if node is DisableReduction:
                    stack.enter_context(kernel.disable_reduction())
                elif node is EnableReduction:
                    stack.close()
                else:
                    from torch._inductor.optimize_indexing import (
                        indexing_dtype_strength_reduction,
                    )
                    indexing_dtype_strength_reduction(node._body)
                    index_vars = kernel.split_and_set_ranges(node.get_ranges())

                    if kernel._npu_linearize:
                        kernel.var_ranges_per_node.append(node.get_ranges())
                        kernel.index_vars_per_node.append(index_vars)

                    node.codegen(index_vars)

        # Issue #5017: every entry point that reached the body above --
        # including upstream's benchmark codegen and combo sub-kernels -- needs
        # the post-body re-anchor of var_tensor_dims, group-based dispatch and
        # the NPU range-tree header. Must run exactly once (it rewrites
        # kernel.body and sets _linearize_applied).
        if (
            kernel._npu_linearize
            and not getattr(kernel, "_linearize_applied", False)
        ):
            self._apply_linearize(kernel, node_schedule)


# =============================================================================
# Codegen / scheduler monkeypatches installed by overrides.apply_npu_overrides.
#
# These sit here (rather than in overrides.py) because they patch the Triton
# codegen / scheduler layer and share this module's imports (IterationRangesRoot,
# V, sympy and the live NPU config). overrides.apply_npu_overrides() calls
# apply_npu_codegen_patches() at backend activation.
# =============================================================================
def _npu_get_block_hint(tree: IterationRangesRoot):
    """Per-node block hints for an IterationRangesRoot: static lengths as ints, -1
    for dynamic, plus a tagged divisor payload so NPU autotune can synthesize
    high-stride-aligned XBLOCK candidates. E.g. [4, -1, -1, {"divisors": [1,4,16000]}]."""
    x = tree.prefix
    if x == 'r':
        raise AssertionError("Can not get_block_hint for rnumel!")
    block_hint = []
    divisor_hints = []
    for node in tree.nodes.values():
        if node.name in tree.tree_node_mapping:
            continue
        if isinstance(node.length, (int, sympy.Integer)):
            block_hint.append(int(node.length))
        else:
            block_hint.append(-1)

        if isinstance(node.divisor, (int, sympy.Integer)):
            divisor_val = int(node.divisor)
            divisor_hints.append(divisor_val)
        else:
            divisor_hint = -1
            try:
                divisor_hint = V.graph.sizevars.optimization_hint(node.divisor)
            except Exception:
                pass
            divisor_val = int(divisor_hint) if isinstance(divisor_hint, int) and divisor_hint > 0 else -1
            divisor_hints.append(divisor_val)

    block_hint.append({"divisors": divisor_hints})
    return block_hint


def _patch_zero_dim_cpu_tensor_for_npu():
    """Make NPU kernels unwrap 0-dim CPU tensor inputs to scalars.

    A 0-dim CPU scalar convert'd to f32 lowers to a host cpp kernel producing a
    0-dim CPU buffer; fed to an NPU triton kernel as a raw pointer it crashes
    ("Pointer argument cannot be accessed from Triton"). Inductor's remedy,
    Scheduler.update_zero_dim_cpu_tensor, gates on node.is_gpu() and GPU_TYPES
    excludes "npu", so it never fires. Rather than torch_npu's broad
    GPU_TYPES.append("npu"), narrowly re-implement it to also register 0-dim CPU
    buffers read by NPU nodes, leaving every other is_gpu path untouched.
    """
    from torch._inductor.ir import MultiOutputLayout, NoneLayout, get_device_type
    from torch._inductor.scheduler import Scheduler

    def _npu_update_zero_dim_cpu_tensor(self) -> None:
        for node in self.nodes:
            # Original gate is node.is_gpu(); also accept NPU nodes.
            dev = node.get_device()
            is_device_kernel = node.is_gpu() or (
                dev is not None and dev.type == "npu"
            )
            if not is_device_kernel:
                continue
            for read in node.read_writes.reads:
                buffer = V.graph.name_to_buffer.get(read.name)
                if (
                    buffer
                    and get_device_type(buffer) == "cpu"
                    and not isinstance(buffer.layout, (NoneLayout, MultiOutputLayout))
                    and buffer.get_size() == []
                ):
                    V.graph.zero_dim_cpu_tensor_list.add(read.name)

    Scheduler.update_zero_dim_cpu_tensor = _npu_update_zero_dim_cpu_tensor


def _npu_check_config(
    cfg, *, xnumel=None, ynumel=None, znumel=None, z0_numel=None, size_hints=None, **_kwargs
):
    # Older Ascend callers use znumel/ZBLOCK; newer upstream callers use
    # z0_numel/Z0_BLOCK or size_hints={prefix: hint}. The z prefix is
    # spelled "z0_"/"z0"/"z"; accept all spellings (and extra kwargs).
    if z0_numel is not None:
        znumel = z0_numel
    z_prefixed = z0_numel is not None  # z axis uses Z0_BLOCK naming
    if size_hints:
        xnumel = size_hints.get("x", xnumel)
        ynumel = size_hints.get("y", ynumel)
        for cand in ("z0_", "z0", "z"):
            if cand in size_hints:
                znumel = size_hints[cand]
                z_prefixed = cand.startswith("z0")
                break
    for numel, label in zip((xnumel, ynumel, znumel), "XYZ"):
        if numel is None:
            continue
        block_name = f"{label}BLOCK"
        if label == "Z" and z_prefixed and "Z0_BLOCK" in cfg:
            block_name = "Z0_BLOCK"
        block = cfg[block_name]
        if numel == 1 and block != 1:
            raise AssertionError(
                "[triton_experimental] TritonKernel.indexing assumes numel == 1 => BLOCK == 1"
                f" but {label.lower()}numel=={numel} and {block_name}={block} (cfg={cfg})."
            )
        # Do not restore upstream's max_block % block check: NPU allows
        # non-power-of-2 YBLOCK (e.g. 48) and XBLOCK > 4096 (e.g. 8192/16384/960).


def _npu_nested_reduction_hint(node):
    """Recover the ``INNER`` hint that torch_npu's ``num_splits`` drops.

    torch_npu replaces ``Reduction.num_splits`` (torch_npu/_inductor/ir.py) and
    returns ``ReductionHint.DEFAULT`` for every reduction with more than one
    output element.  ``NestedReduction._max_min_block_group_size`` only raises
    the block-local group cap when every parent reduction looks like an inner
    reduction, so on NPU a wide group (for example 512) is rejected even when
    the reduction walks the innermost axis contiguously.  Re-derive the hint
    from the reads' strides, which is the decision upstream ``num_splits``
    would have made.

    Only reads are inspected: a reduction's write runs over the output axes, so
    its contiguity says nothing about the reduction axis.  Every read must be
    provable; an opaque dependency (``StarDep``/``WeakDep``/an indirect read)
    or a node with no read at all keeps the conservative upstream hint instead
    of guessing ``INNER``.
    """
    from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
    from torch._inductor.dependencies import MemoryDep

    hint = SIMDKernelFeatures.reduction_hint(node)
    if hint is not ReductionHint.DEFAULT:
        return hint
    reads = list(node.read_writes.reads)
    if not reads:
        return hint
    for dep in reads:
        if not isinstance(dep, MemoryDep) or dep.is_indirect():
            return hint
        if dep.is_contiguous() or isinstance(dep.index, (sympy.Integer, int)):
            continue
        # ``result_for_complex_expression=False``: only a literal unit stride
        # on the innermost loop variable proves an inner reduction.  The
        # default ``True`` would accept a dynamic/complex index such as
        # ``c0 + s0 * c1`` (and a broadcast read with no last-axis term).
        if dep.stride1_for_last_dim(result_for_complex_expression=False):
            continue
        return hint
    return ReductionHint.INNER


def _patch_npu_nested_reduction_min_block_group():
    """Let the staged-reduction planner use its full block-local group size."""
    from torch._inductor.ir import ComputedBuffer
    from torch._inductor.scheduler import NestedReduction, SchedulerNode

    # Cross-version defence: the planner hook may not exist in an older tree.
    orig = getattr(NestedReduction, "_max_min_block_group_size", None)
    if orig is None:
        return
    orig_func = getattr(orig, "__func__", orig)
    # Idempotent: ``apply_npu_codegen_patches`` may be re-entered (backend
    # switch); wrapping again would nest the wrappers.
    if getattr(orig_func, "_npu_nested_group_patch", False):
        return

    def _npu_backend_is_triton():
        try:
            from torch_npu._inductor import _get_backend

            return _get_backend() in ("default", "triton_experimental")
        except Exception:
            return False

    def _npu_max_min_block_group_size(cls, node_schedule, grouped_axis):
        if grouped_axis is not cls.GroupedAxis.R:
            return orig_func(cls, node_schedule, grouped_axis)
        # ``restore_inductor_baseline`` cannot undo a module-global patch, so
        # gate on the live backend and the nodes' devices: a later mlir/dvm
        # switch or a non-NPU node in the same process must see the stock cap.
        if not _npu_backend_is_triton():
            return orig_func(cls, node_schedule, grouped_axis)
        nodes = [
            node
            for node in node_schedule
            if isinstance(node, SchedulerNode)
            and node.is_reduction()
            and isinstance(node.node, ComputedBuffer)
        ]
        if not nodes:
            return orig_func(cls, node_schedule, grouped_axis)
        for node in nodes:
            device = node.get_device()
            if device is None or device.type != "npu":
                return orig_func(cls, node_schedule, grouped_axis)
        hints = [_npu_nested_reduction_hint(node) for node in nodes]
        if all(hint is ReductionHint.INNER for hint in hints):
            return cls.MAX_INNER_R_GROUP_SIZE
        return orig_func(cls, node_schedule, grouped_axis)

    _npu_max_min_block_group_size._npu_nested_group_patch = True
    NestedReduction._max_min_block_group_size = classmethod(
        _npu_max_min_block_group_size
    )


def apply_npu_codegen_patches():
    """Install the NPU codegen/scheduler monkeypatches (called from overrides.py)."""
    _patch_npu_shape_assert()
    _patch_npu_dtype_assert()
    # codegen_range_tree / iteration_ranges_* are real methods on
    # NPUTritonKernel. The helper is only called when the current kernel's live
    # codegen_linearize setting enabled linearization.
    IterationRangesRoot.get_block_hint = _npu_get_block_hint

    _patch_zero_dim_cpu_tensor_for_npu()

    # The nested-reduction planner re-derives the INNER hint itself, see
    # _npu_nested_reduction_hint.
    _patch_npu_nested_reduction_min_block_group()

    # NPU AI Vector Core does not natively support int64 arithmetic — demote to int32.
    # Mapping ownership (R7 audit): this entry is process-global and shared
    # with the default backend in mixed processes. Within triton_experimental
    # it is now VESTIGIAL for int64 — dtype_to_str is overridden, and the
    # store/value routes are patched (see npu_triton_store_type /
    # _npu_value_expr); it survives only so the default backend's own
    # consumers keep their behaviour. New direct triton_type(torch.int64)
    # call sites surface through the callsite pin in
    # test_triton_experimental_int32_overflow.
    import torch._inductor.utils as _inductor_utils
    _inductor_utils._triton_type_mapping["tl.int64"] = "tl.int32"
    # Also patch triton_compute_type which torch_npu overrides with its own
    # npu_triton_compute_type that bypasses _triton_type_mapping.
    import torch._inductor.codegen.triton as _triton_codegen
    _orig_compute_type = _triton_codegen.triton_compute_type

    def _npu_triton_compute_type(dtype):
        result = _orig_compute_type(dtype)
        if result == "tl.int64":
            try:
                exempt = bool(getattr(V.kernel, "_npu_int64_exempt", False))
            except Exception:
                exempt = False
            if not exempt:
                return "tl.int32"
        return result

    _triton_codegen.triton_compute_type = _npu_triton_compute_type

    import torch._inductor.runtime.triton_heuristics as _triton_heuristics

    _triton_heuristics.check_config = _npu_check_config

    # Nested reduction enablement: upstream gates the FusedNestedReductions
    # fusion on _is_gpu_triton_backend, whose device allowlist is hardcoded to
    # ("cuda", "xpu"), so NPU graphs never reach the nested-reduction codegen
    # and metrics.codegen_nested_reduction stays 0. The staged path
    # (FusedStagedReduction) has no device allowlist and already reaches NPU
    # (handled by NPUTritonScheduling.codegen_staged_reduction). Let npu
    # through the same gate while the triton_experimental backend is active
    # (these patches only install under it). Callers resolve this helper from
    # the scheduler module globals at call time, so patching the module
    # attribute is sufficient.
    import torch._inductor.scheduler as _scheduler_mod
    _orig_is_gpu_triton_backend = getattr(
        _scheduler_mod, "_is_gpu_triton_backend", None
    )
    if (
        _orig_is_gpu_triton_backend is not None
        and not getattr(_scheduler_mod, "_npu_is_gpu_triton_backend_installed", False)
    ):
        def _npu_is_gpu_triton_backend(node1, node2):
            dev1 = node1.get_device()
            dev2 = node2.get_device()
            # Both sides must live on the same device: a npu/cpu pair used to
            # fall through as True when only node1 was inspected.
            if dev1 is None or dev2 is None or dev1.type != dev2.type:
                return False
            if dev1.type == "npu":
                # restore_inductor_baseline() does not undo this patch, so the
                # decision must also depend on the backend currently selected
                # for npu (mlir/dvm/ascendc must not take this path).
                #
                # It must not stop at "triton" either: the default Triton
                # backend reports the same name but carries none of the
                # triton_experimental nested/staged/mix-order support, so
                # admitting it here would route its graphs into codegen that
                # cannot build them. Require the experimental backend by name.
                if _npu_inductor_backend() != "triton_experimental":
                    return False
                get_backend = getattr(_scheduler_mod, "get_current_backend", None)
                if get_backend is not None:
                    return get_backend("npu") == "triton"
                return True
            return _orig_is_gpu_triton_backend(node1, node2)

        _scheduler_mod._is_gpu_triton_backend = _npu_is_gpu_triton_backend
        _scheduler_mod._npu_is_gpu_triton_backend_installed = True

    # --- fusion-evaluation benchmarking: make the default GPU device npu ---
    # Scheduler.speedup_by_fusion benchmarks the candidate fused kernel via
    # Benchmarker.benchmark(..., device=npu). The inferred npu device takes the
    # "else -> benchmark_gpu" branch, which drops the device_type; it is then
    # re-normalized via _get_default_gpu_device_type(), whose stock pool
    # (cuda/xpu/mtia) falls back to "cuda" on NPU-only builds and dies with
    # "Torch not compiled with CUDA enabled". Prefer npu when it is available.
    import torch._inductor.runtime.benchmarking as _benchmod

    _orig_default_gpu_device_type = getattr(
        _benchmod, "_get_default_gpu_device_type", None
    )
    if (
        _orig_default_gpu_device_type is not None
        and not getattr(
            _benchmod, "_npu_default_gpu_device_type_installed", False
        )
    ):
        def _npu_default_gpu_device_type() -> str:
            # Same backend gate as the nested-fusion allowlist: these patches
            # survive a backend switch, so the default Triton backend has to
            # keep upstream's device-type pool.
            if _npu_inductor_backend() != "triton_experimental":
                return _orig_default_gpu_device_type()
            npu = getattr(torch, "npu", None)
            if npu is not None and npu.is_available():
                return "npu"
            return _orig_default_gpu_device_type()

        _benchmod._get_default_gpu_device_type = _npu_default_gpu_device_type
        _benchmod._npu_default_gpu_device_type_installed = True
