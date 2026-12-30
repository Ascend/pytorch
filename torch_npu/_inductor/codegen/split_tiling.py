from __future__ import annotations

import dataclasses
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import sympy as sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.utils import sympy_subs
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity

from .triton_utils import get_aligned_numel, get_axis_dtype, get_byte_per_numel
from .. import config as npu_config
from ..runtime.symbolic_grouping import GroupFeatureSpec, GroupedKernelMeta
from .access_facts import (
    AxisStride,
    analyze_access_strides,
    bind_indirect_axes,
    has_segmented_reduction_input,
)
from .axis_analysis import NPUAxisAnalyzer
from .codegen_contracts import (
    AnalysisDiagnostic,
    ExecutionPlan,
    RootPlan,
)

if TYPE_CHECKING:
    from torch._inductor.codegen.triton import TritonKernel
    from torch._inductor.loop_body import MemoryEntry
    from torch._inductor.scheduler import SchedulerNode


_ELEMENTWISE_UNSUPPORTED_OPS = ("masked", "scan", "sort", "rand", "randn", "load_seed")
_NEUTRAL_CONSTANT_OPS = frozenset(("constant", "store", "output"))
_LARGE_GROUP_SYMBOLIC_AXIS = 128


class CannotPlanRoots(ValueError):
    def __init__(self, diagnostic):
        super().__init__(diagnostic.reason)
        self.diagnostic = diagnostic


class _PolicyAxis(NamedTuple):
    axis_id: str
    role: str
    extent: sympy.Expr


@dataclasses.dataclass(frozen=True)
class _AxisSelection:
    axis_order: tuple[str, ...]
    split_axes: tuple[str, ...]
    vector_axes: tuple[str, ...]
    whole_axes: tuple[str, ...]
    grouped_secondary_roots: tuple[str, ...] = ()


@dataclasses.dataclass
class _BoundAccesses:
    """Keep the owner of each bound address for indirect and fused accesses."""

    roots: tuple[RootPlan, ...]
    nodes: list[SchedulerNode]
    loads: list[tuple[SchedulerNode, sympy.Expr]] = dataclasses.field(default_factory=list)
    stores: list[tuple[SchedulerNode, MemoryEntry, sympy.Expr]] = dataclasses.field(default_factory=list)


def _logical_axes(plan):
    return tuple(
        _PolicyAxis(f"{role[0]}:{i}", role, sympy.sympify(extent))
        for role, ranges in zip(("spatial", "reduction"), plan.kernel_ranges)
        for i, extent in enumerate(ranges)
    )


# 1. Assign each address term to the first logical axis it references.
# 2. Mark the axis low only for a bare symbol with coefficient 1, high otherwise.
# 3. Use low axes with no high marks. If none remain, use all low axes.
# Multi-R layouts use this set to choose spatial axes when R strides are separated.
def _low_axis_ids(indexing, axis_symbols):
    """Apply low-minus-high, matching multi-symbol terms in axis order."""
    low, high = set(), set()
    for index in indexing:
        address = sympy.sympify(index)
        if address.has(Identity):
            address = address.replace(Identity, lambda value: value)
        for term, coefficient in sympy.expand_mul(address).as_coefficients_dict().items():
            symbols = term.free_symbols
            axis = next(
                (axis for axis, symbol in axis_symbols if symbol in symbols), None
            )
            if axis is None:
                continue
            if coefficient == 1 and term.is_Symbol:
                low.add(axis)
            else:
                high.add(axis)
    selected = low - high or low
    return tuple(axis for axis, _ in axis_symbols if axis in selected)


def _materialized_stores(accesses):
    scheduler = getattr(V.graph, "scheduler", None)
    fused_names = OrderedSet(node.get_name() for node in accesses.nodes)
    for node, entry, index in accesses.stores:
        if scheduler is not None and scheduler.can_buffer_be_removed_through_fusion(
            entry.buffer_name, fused_names
        ):
            continue
        yield node, entry, index


# 1. Bind each indirect to its producer's dependencies. Classify every
#    external load site before aggregating, even for identical addresses.
# 2. Exclude a store only when fusion proves the buffer can be removed.
#    Unknown materialization status keeps the store as a constraint.
def _collect_access_strides(accesses, mappings, analyzer):
    variables = tuple(root.index for root in accesses.roots)
    indirect = {}
    by_name = {mapping.node_name: mapping for mapping in mappings}
    for node in accesses.nodes:
        if node._body.indirect_vars:
            indirect[node.get_name()] = bind_indirect_axes(
                by_name[node.get_name()], variables, node._body.indirect_vars,
            )

    reads = [
        analyze_access_strides(index, variables, indirect.get(node.get_name(), {}), analyzer)
        for node, index in accesses.loads
    ]
    stores = [
        analyze_access_strides(index, variables, indirect.get(node.get_name(), {}), analyzer)
        for node, _, index in _materialized_stores(accesses)
    ]
    return reads, stores


# 1. Rank the participating axes of a direct affine address by decreasing
#    stride. Reject ties and nonpositive strides.
# 2. Use hints to rank symbolic strides only after the caller has checked
#    which axes are contiguous.
def _affine_stride_order(access, sizevars):
    if not access.affine:
        return None
    strides = {
        var: sizevars.optimization_hint(stride, fallback=0)
        for var, stride in access.strides.items()
    }
    if any(s <= 0 for s in strides.values()) or len(set(strides.values())) != len(strides):
        return None
    return tuple(sorted(strides, key=strides.__getitem__, reverse=True))


# 1. Every external load belongs to the same reduction. Its masked inputs
#    partition [0, R) into at least two disjoint, nonempty intervals.
#    With X innermost, each row uses a single input for its fixed R.
# 2. All loads are direct and affine. Both strides are proven greater than
#    one by the caller, and their relative order must agree across inputs.
# 3. Materialized outputs are spatial and unit-stride in X.
def _segmented_reads_allow_swap(accesses, reads, stores, analyzer):
    if len(reads) < 2 or not stores or any(not read.affine for read in reads):
        return False
    x, r = (root.index for root in accesses.roots[-2:])
    if any(
        store.kinds[r] != AxisStride.BROADCAST or store.kinds[x] != AxisStride.CONTIGUOUS
        for store in stores
    ):
        return False
    reductions = [node for node in accesses.nodes if node.is_reduction()]
    if len(reductions) != 1:
        return False
    (owner,) = reductions
    body = owner._body
    if (
        any(node is not owner for node, _ in accesses.loads)
        or len(reads) != len(body.memory_usage[MemoryUsageType.LOAD])
        or not has_segmented_reduction_input(body, analyzer)
    ):
        return False

    first = reads[0].strides
    larger, smaller = (r, x) if analyzer._known(first[r] > first[x]) else (x, r)
    return all(analyzer._known(read.strides[larger] > read.strides[smaller]) for read in reads)


# Choose R's position from a full read order or a local X/R pair.
# 1. Full X-contiguous reads must preserve the spatial order. Move R
#    across the spatial suffix they all put after R in descending stride
#    order. For example, RYX and YRX agree on crossing X only, giving YRX.
# 2. With only local evidence, insert R immediately before X. This includes
#    indirect tables whose base depends only on the fixed outer prefix,
#    e.g. 544*idx[z] + 32*r + x gives [Z, R, X].
# 3. Respect the axes used by each partial read and materialized store.
#    A single-axis read has no stride pair to rank and needs no hint.
#    A mixed strided input must agree on X innermost. R must stay inside
#    every indirect base axis.
def _x_contiguous_reduction_axes(roots, reads, stores, analyzer):
    *outer, x, r = (root.index for root in roots)
    spatial = (*outer, x)
    full_reads = []
    r_positions = set()
    direct_orders = []
    fixed = set()
    for read in reads:
        if read.kinds[x] == read.kinds[r] == AxisStride.STRIDED:
            if not analyzer._known(read.strides[r] > read.strides[x]):
                return None
        if read.indirect_axes is not None:
            fixed.update(read.indirect_axes)
            continue
        if read.kinds[r] == read.kinds[x] == AxisStride.BROADCAST:
            continue
        if read.affine and len(read.strides) == 1:
            continue
        order = _affine_stride_order(read, analyzer.sizevars)
        if read.kinds[x] == AxisStride.CONTIGUOUS and len(read.strides) == len(roots):
            if not order or order[-1] != x or tuple(v for v in order if v != r) != spatial:
                return None
            full_reads.append(read)
            r_positions.add(order.index(r))
        else:
            direct_orders.append((read, order))

    position = max(r_positions, default=len(outer))
    if len(r_positions) > 1:
        # Hints can rank a full order. When merging different orders, keep
        # R inside every axis it cannot provably cross on all full reads.
        for i, axis in enumerate(spatial[position:], start=position):
            if not all(analyzer._known(read.strides[r] > read.strides[axis]) for read in full_reads):
                position = i + 1
        if position == len(spatial):
            return None

    candidate = (*spatial[:position], r, *spatial[position:])
    if not fixed.issubset(spatial[:position]):
        return None
    for read, order in direct_orders:
        if not full_reads and read.kinds[x] == AxisStride.BROADCAST:
            continue
        if order != tuple(var for var in candidate if var in read.strides):
            return None
    for store in stores:
        order = _affine_stride_order(store, analyzer.sizevars)
        if order != tuple(var for var in candidate if var in store.strides):
            return None
    ids = {root.index: root.axis_id for root in roots}
    return tuple(ids[var] for var in candidate)


# Single R, with X the last spatial Root. A joint read uses both X and R.
# 1. Require direct affine stores, contiguous along X wherever they use X.
#    A read using just X must be contiguous in X. A read using just R
#    accepts any proven positive integer R stride, including a symbolic
#    pitch that could be one or larger. Neither establishes an X/R order.
# 2. With no joint read, a materialized store contiguous along X and
#    strided along R can propose placing R immediately before X.
#    Otherwise, keep R innermost if any joint read is contiguous along R.
#    Reject special or unknown joint reads except for a full direct read
#    with unit X and a positive symbolic row pitch.
# 3. A joint read contiguous along X proposes X innermost. Every additional
#    double-strided read must have a larger R stride than X stride.
# 4. If every read is strided along both axes, move R just before X only
#    when the masked loads prove a complete partition along R.
def _single_reduction_axes(accesses, reads, stores, analyzer):
    roots = accesses.roots
    x, r = (root.index for root in roots[-2:])
    if any(
        not store.affine or store.kinds[x] not in (AxisStride.BROADCAST, AxisStride.CONTIGUOUS)
        for store in stores
    ):
        return None

    joint = []
    for read in reads:
        x_kind, r_kind = read.kinds[x], read.kinds[r]
        if r_kind == AxisStride.BROADCAST:
            if x_kind not in (AxisStride.BROADCAST, AxisStride.CONTIGUOUS):
                return None
            continue
        positive_symbolic_pitch = (
            r_kind == AxisStride.UNKNOWN
            and read.affine
            and analyzer._known(read.strides.get(r, 0) > 0)
        )
        if x_kind == AxisStride.BROADCAST:
            if not positive_symbolic_pitch and r_kind not in (
                AxisStride.CONTIGUOUS, AxisStride.STRIDED,
            ):
                return None
            continue
        # Only a full direct read with unit X can rank a symbolic R pitch
        # using its hint. A local swap needs a proven non-unit R stride.
        if r_kind != AxisStride.STRIDED and not (
            positive_symbolic_pitch
            and x_kind == AxisStride.CONTIGUOUS
            and len(read.strides) == len(roots)
        ):
            return None
        if x_kind not in (AxisStride.CONTIGUOUS, AxisStride.STRIDED):
            return None
        joint.append(read)

    if joint:
        prefer_x = any(read.kinds[x] == AxisStride.CONTIGUOUS for read in joint)
    else:
        prefer_x = any(
            store.kinds[x] == AxisStride.CONTIGUOUS and store.kinds[r] == AxisStride.STRIDED
            for store in stores
        )
    if prefer_x:
        return _x_contiguous_reduction_axes(roots, reads, stores, analyzer)
    if len(joint) != len(reads) or not _segmented_reads_allow_swap(accesses, reads, stores, analyzer):
        return None
    *outer, x_root, r_root = roots
    return tuple(root.axis_id for root in (*outer, r_root, x_root))


def _indirect_axis_positions(mapping):
    """Locate index producers, enclosing predicates and bounds in the rewritten body."""
    if not mapping.indirect_bindings:
        return set()
    # Recapturing a LoopBody can rename the original index keys. Use the
    # coordinate map, including R bound as iter vars in a fused producer.
    sources = mapping.indirect_source_index_names
    dependencies = set()
    for name, rewrite in mapping.indexing:
        if name in sources:
            dependencies.update(rewrite.rewritten.free_symbols)
    for binding in mapping.indirect_bindings:
        dependencies.update(binding.size.rewritten.free_symbols)
    variables = mapping.new_iter_vars + mapping.new_reduce_vars
    return {i for i, var in enumerate(variables) if var in dependencies}


# A single access establishes multi-R adjacency when all conditions hold.
# 1. There are at least two R axes, each with a fixed, nonzero stride.
# 2. A store also covers every non-singleton spatial axis. All required store
#    strides must resolve to nonzero integers after substituting known hints.
# 3. All R axes are adjacent when sorting by increasing absolute stride.
#    Unknown read strides sort last and ties follow logical axis order.
# A match lets _multi_reduction_axes include all spatial axes in the vector layout.
def _has_contiguous_reduction(indices, roots, sizevars, *, from_store=False):
    """Check stride adjacency for multiple R axes. Outputs must also cover the rows."""
    reduction_count = sum(root.role == "reduction" for root in roots)
    if reduction_count <= 1:
        return False
    variables = tuple(root.index for root in roots)
    required = {
        i for i, root in enumerate(roots)
        if root.role == "reduction" or (from_store and root.extent != 1)
    }
    for index in indices:
        strides = sizevars.stride_vars(index, variables)
        ordered = []
        for position, (root, stride) in enumerate(zip(roots, strides)):
            # A projected coordinate has no constant axis stride.
            if stride == 0 or sizevars.simplify(index - root.index * stride).has(root.index):
                continue
            if from_store:
                # An unknown stride could put a spatial axis between the R axes.
                hint = sizevars.replace_backed_symbols_with_hints(stride)
                if not isinstance(hint, (int, sympy.Integer)) or hint == 0:
                    continue
            else:
                hint = sizevars.optimization_hint(stride, fallback=0)
            ordered.append((hint, position, root.role))
        if not required.issubset(position for _, position, _ in ordered):
            continue
        # Match the legacy stride preference, including stable ties and unknowns.
        ordered.sort(key=lambda item: (item[0] == 0, abs(item[0]), item[1]))
        reduction_positions = [
            position for position, (_, _, role) in enumerate(ordered)
            if role == "reduction"
        ]
        if reduction_positions[-1] - reduction_positions[0] + 1 == reduction_count:
            return True
    return False


# A store can establish the multi-R layout only when all conditions hold.
# 1. The reduction or a fused consumer writes an address using every R axis.
# 2. The address is direct and the store has no special mode.
# 3. The scheduler confirms that the buffer survives fusion.
# Pass only these addresses to the store-side stride check.
def _materialized_reduction_outputs(accesses):
    """Only stores on the reduction's dependency chain describe its output layout."""
    scheduler = V.graph.scheduler
    if scheduler is None:
        return
    reduction_symbols = {root.index for root in accesses.roots if root.role == "reduction"}
    reduction_names = {node.get_name() for node in accesses.nodes if node.is_reduction()}
    fused_names = OrderedSet(node.get_name() for node in accesses.nodes)
    for node, access, index in accesses.stores:
        if not reduction_symbols.issubset(index.free_symbols):
            continue
        if node.get_name() not in reduction_names and node.ancestors.isdisjoint(reduction_names):
            continue
        if access.mode is not None or not index.free_symbols.isdisjoint(node._body.indirect_vars):
            continue
        if not scheduler.can_buffer_be_removed_through_fusion(access.buffer_name, fused_names):
            yield index


def _select_split_ids(
    axes,
    low,
    extent_values,
    size_hint,
    vector_core,
    grouped,
):
    """Shared select_split_axis policy; hints affect preference, not domains."""
    selected = []
    by_id = {axis.axis_id: axis for axis in axes}
    spatial = [axis.axis_id for axis in axes if axis.role == "spatial"]

    def stop():
        if (
            grouped
            and selected
            and any(a.role == "reduction" for a in axes)
            and any(not isinstance(by_id[a].extent, sympy.Integer) for a in selected)
            and all(a in low for a in spatial if a not in selected)
        ):
            return True
        try:
            count = size_hint(sympy.prod(extent_values[a] for a in selected))
        except TypeError:
            return len(selected) >= (1 if len(axes) <= 2 else 2)
        return (
            count >= vector_core
            and count // ((count + vector_core - 1) // vector_core) > vector_core * 0.8
        ) or len(selected) == 3

    # Each pass selects a remaining spatial axis; no arbitrary retry budget.
    while not stop():
        remaining = [a for a in spatial if a not in selected]
        preferred = [a for a in remaining if a not in low]
        if not remaining:
            break
        selected.append((preferred or remaining)[0])
    if not selected and axes and axes[0].role == "spatial":
        selected.append(axes[0].axis_id)
    return tuple(a.axis_id for a in axes if a.axis_id in selected)


def _grouped_split_ids(axes, split, extents, size_hint, vector_core):
    by_id = {axis.axis_id: axis for axis in axes}
    dynamic = tuple(axis for axis in split if not by_id[axis].extent.is_Integer)
    if not dynamic:
        return split, ()
    primary, *secondary = dynamic
    if secondary:
        return tuple(axis for axis in split if axis not in secondary), tuple(secondary)
    if any(axis.role == "reduction" for axis in axes):
        return split, ()

    through_primary = split[:split.index(primary) + 1]
    try:
        enough_programs = size_hint(sympy.prod(extents[axis] for axis in through_primary)) >= vector_core
    except TypeError:
        enough_programs = False
    return (through_primary if enough_programs else split), ()


def _shared_combo_split(split, axes, symbols, accesses, low, axis_bytes, max_programs):
    """The shared-block tile search distributes at most one spatial Root."""
    extents = {axis.axis_id: axis.extent for axis in axes}
    if len(split) < 2 or any(not extents[axis].is_Integer for axis in split):
        return split[:1]
    candidates = [
        axis for axis in split if axis not in low
        or (extents[axis] + max_programs - 1) // max_programs >= 32 // axis_bytes[axis]
    ] or split[:1]
    longest = max(candidates, key=extents.__getitem__)
    symbol = symbols[longest]
    uses = [index for index in accesses if index.has(symbol)]
    if uses and all(not sympy.expand(index - symbol).has(symbol) for index in uses):
        return (longest,)
    return (candidates[0],)


# Multi-R layouts preserve the logical order of the selected axes.
# 1. If any external read of a reduction node has adjacent R strides, use all axes.
# 2. Otherwise, use all axes if a materialized output has adjacent R strides.
# 3. If neither matches, select only low spatial axes and all R axes.
# With no bound accesses, contiguous_reduction supplies the adjacency result.
# Persistent Welford can add a looped row after select_axes assigns whole axes.
def _multi_reduction_axes(axes, low, sizevars, accesses, contiguous_reduction):
    """Vectorize low spatial axes and all R, promoting all rows for adjacent R."""
    if accesses is not None:
        reads = (index for node, index in accesses.loads if node.is_reduction())
        contiguous_reduction = _has_contiguous_reduction(reads, axes, sizevars)
        if not contiguous_reduction:
            contiguous_reduction = _has_contiguous_reduction(
                _materialized_reduction_outputs(accesses), axes, sizevars, from_store=True,
            )
    return tuple(
        axis.axis_id for axis in axes
        if contiguous_reduction or axis.role == "reduction" or axis.axis_id in low
    )


_LONG_REDUCTION_NUMEL = 2048
_MAX_LONG_REDUCTION_ASPECT = 32


def _has_contiguous_reduction_lane(loads, indices, lane, reduction_symbols):
    """Require a full source, allowing partial broadcasts that still stream along X."""
    full_read = False
    for _, index in loads:
        symbols = index.free_symbols
        if symbols.isdisjoint(reduction_symbols):
            continue
        if lane not in symbols:
            return False
        full_read |= reduction_symbols <= symbols
    return full_read and all(
        not index.has(lane) or not sympy.expand_mul(index - lane).has(lane)
        for index in indices
    )


# For eligible multi-axis persistent reductions on Ascend 950, place the one
# low spatial vector axis after the reduction axes. This favors contiguous
# loads while retaining a low-axis spatial lane for vectorization. Apply the
# reorder only when all of these conditions hold:
# 1. Access facts are available, persistent reduction is enabled, and the
#   schedule is not a shared-combo kernel.
# 2. Every root has a static integer extent, and exactly one spatial root is in
#   the vector axes; that root must also be classified as low.
# 3. The reduction is not both larger than 2048 elements and more than 32 times
#   the spatial lane extent; this avoids especially long, narrow reductions.
# 4. Stores have no special mode, and bodies use neither indirect variables nor
#   subblocks; supported reductions are sum, min, and max.
# 5. A full load covers all reduction axes and the spatial lane, every
#   reduction-dependent load also uses that lane, and lane indexing is
#   unit-stride (index = lane + an expression independent of lane).
# Otherwise preserve the vector order selected by the general layout logic.

def _multi_reduction_lane_axes(accesses, vector, low, indices, *, persistent_reduction, shared_combo):
    """Keep one contiguous spatial lane last on short, persistent Ascend 950 tiles."""
    if accesses is None or not npu_config.is_ascend950 or not persistent_reduction or shared_combo:
        return vector
    roots = accesses.roots
    spatial = [root for root in roots if root.role == "spatial" and root.axis_id in vector]
    if len(spatial) != 1 or not all(root.extent.is_Integer for root in roots):
        return vector
    reductions = [root for root in roots if root.role == "reduction"]
    lane = spatial[0]
    if lane.axis_id not in low:
        return vector
    reduction_numel = sympy.prod(root.extent for root in reductions)
    if reduction_numel > _LONG_REDUCTION_NUMEL and reduction_numel > _MAX_LONG_REDUCTION_ASPECT * lane.extent:
        return vector
    if any(store.mode is not None for _, store, _ in accesses.stores):
        return vector
    for node in accesses.nodes:
        if node._body.indirect_vars or node._body.subblocks:
            return vector
        if node.is_reduction():
            data = getattr(node.node, "data", None)
            if getattr(data, "reduction_type", None) not in ("sum", "min", "max"):
                return vector

    reduction_symbols = {root.index for root in reductions}
    if not _has_contiguous_reduction_lane(accesses.loads, indices, lane.index, reduction_symbols):
        return vector
    return tuple(root.axis_id for root in reductions) + (lane.axis_id,)


# Multi-R selects vector membership before considering a unit-stride lane.
# Single-R keeps all axes and tries the indirect or direct stride rule.


def _select_reduction_layout(
    plan, axes, low, indices, sizevars, *, reduction_accesses, contiguous_reduction,
    prefer_contiguous_rows, persistent_reduction=False, shared_combo=False,
):
    """Select vector membership and physical order for a reduction schedule."""
    if len(plan.kernel_ranges[1]) > 1:
        base_vector = _multi_reduction_axes(
            axes, low, sizevars, reduction_accesses, contiguous_reduction
        )
        return _multi_reduction_lane_axes(
            reduction_accesses, base_vector, low, indices,
            persistent_reduction=persistent_reduction,
            shared_combo=shared_combo,
        )

    order = tuple(axis.axis_id for axis in axes)
    if (
        not prefer_contiguous_rows
        or reduction_accesses is None
        or not plan.kernel_ranges[0]
        or any(
            store.mode is not None or not index.free_symbols.isdisjoint(node._body.indirect_vars)
            for node, store, index in reduction_accesses.stores
        )
    ):
        return order
    analyzer = NPUAxisAnalyzer(sizevars)
    reads, stores = _collect_access_strides(reduction_accesses, plan.node_maps, analyzer)
    preferred = _single_reduction_axes(reduction_accesses, reads, stores, analyzer)
    return preferred or order


def _pointwise_contiguous_size(axes, strides, analyzer):
    """Contiguous suffix in elements, measured before choosing BLOCK_SUB."""
    size = sympy.S.One
    for axis in reversed(axes):
        stride = strides[axis.index]
        if stride == 0:
            continue
        if stride.is_zero is None and not analyzer._known(sympy.Ne(stride, 0)):
            return None
        if analyzer._known(sympy.Eq(stride, size)):
            size *= axis.extent
        elif analyzer._known(sympy.Ne(stride, size)):
            break
        else:
            # An unknown break could underestimate the original layout.
            return None
    return size


def _pointwise_reads_improve(reads, original, preferred, analyzer):
    improved = False
    for strides, full in reads:
        before = _pointwise_contiguous_size(original, strides, analyzer)
        after = _pointwise_contiguous_size(preferred, strides, analyzer)
        if before is None or after is None or not analyzer._known(after >= before):
            return False
        if full and analyzer._known(after >= 2 * before):
            improved = True
    return improved


def _preserve_pointwise_store_order(accesses, original, preferred, analyzer):
    """Prefer a transposed load when reordering would break up a store row."""
    # At the first difference from the inside, the incoming axis separates
    # rows in the original layout. For TZYX -> TYZX, hold Z fixed and measure
    # YX, even when the entire output is contiguous.
    incoming = next(
        new for old, new in zip(reversed(original), reversed(preferred)) if old != new
    )
    row = original[original.index(incoming) + 1:]
    scheduler = V.graph.scheduler
    fused_names = OrderedSet(node.get_name() for node in accesses.nodes)
    variables = tuple(axis.index for axis in original)
    for _, store, index in accesses.stores:
        if scheduler is not None and scheduler.can_buffer_be_removed_through_fusion(
            store.buffer_name, fused_names
        ):
            continue
        strides = sympy.expand_mul(index).as_coefficients_dict(*variables)
        if any(term != 1 and term not in variables for term in strides):
            continue

        before = _pointwise_contiguous_size(row, strides, analyzer)
        after = _pointwise_contiguous_size(preferred, strides, analyzer)
        if before is None or after is None:
            continue
        aligned = get_aligned_numel(V.graph.get_dtype(store.buffer_name))
        if not analyzer._known(before >= aligned) or not analyzer._known(after < aligned):
            continue
        # Protect an aligned row, or a short segment whose padding would
        # take at least as much UB space as the payload.
        if analyzer._divisible(before, aligned) or analyzer._known(aligned - after >= after):
            return True
    return False


# 1. Vectorize every spatial Root. Keep singleton slots and the outer prefix
#    used by indirect index producers, predicates and bounds in place.
# 2. Full external reads must agree on a descending stride order with unit
#    stride X innermost. Indirection may only shift the base of the local axes.
# 3. At least one full read must double its contiguous suffix. Every other
#    external read, including broadcasts, must retain or increase its suffix.
# 4. Check logical store rows of outputs that survive fusion.
# Use that order for tensor dimensions only, e.g. TZYX -> TYZX for
# 27840*t + 480*y + 15*z + x. Otherwise keep logical order.
def _select_pointwise_layout(axes, accesses, mappings, sizevars):
    order = tuple(axis.axis_id for axis in axes)
    if accesses is None or len(axes) < 3:
        return order
    if any(
        store.mode is not None or not index.free_symbols.isdisjoint(node._body.indirect_vars)
        for node, store, index in accesses.stores
    ):
        return order

    indirect_axes = {
        mapping.node_name: _indirect_axis_positions(mapping)
        for mapping in mappings if mapping.indirect_bindings
    }
    outer_rank = 1 + max((i for positions in indirect_axes.values() for i in positions), default=-1)
    prefix = tuple(axis for axis in axes[:outer_rank] if axis.extent != 1)
    local = tuple(axis for axis in axes[outer_rank:] if axis.extent != 1)
    if len(local) < 3:
        return order

    analyzer = NPUAxisAnalyzer(sizevars)
    variables = tuple(axis.index for axis in axes)
    local_vars = {axis.index for axis in local}
    preferred = None
    reads = []
    for node, index in accesses.loads:
        indirect = node._body.indirect_vars
        coeffs = sympy.expand_mul(index).as_coefficients_dict(*variables, *indirect)
        if any(term not in local_vars and term.has(*local_vars) for term in coeffs):
            return order
        strides = {var: coeffs.get(var, sympy.S.Zero) for var in local_vars}
        if any(stride.is_integer is not True for stride in strides.values()):
            return order
        # A table may cover an outer Root through its index producer alone.
        outer = () if index.free_symbols.isdisjoint(indirect) else indirect_axes.get(node.get_name(), ())
        full = all(
            axis.extent == 1 or i in outer or axis.index in coeffs
            for i, axis in enumerate(axes)
        )
        reads.append((strides, full))
        if not full:
            continue
        if strides[local[-1].index] != 1:
            return order
        # Hints propose an order. Prove it without specializing symbolic sizes.
        if preferred is None:
            preferred = tuple(sorted(
                local, key=lambda axis: sizevars.optimization_hint(strides[axis.index]), reverse=True,
            ))
            if preferred == local or preferred[-1] != local[-1]:
                return order
        # A direct read also has to agree with the frozen indirect prefix.
        physical = preferred if outer else prefix + preferred
        if any(not analyzer._known(coeffs[a.index] > coeffs[b.index]) for a, b in pairwise(physical)):
            return order

    if preferred is None or not _pointwise_reads_improve(reads, local, preferred, analyzer):
        return order
    if _preserve_pointwise_store_order(accesses, local, preferred, analyzer):
        return order
    positions = dict(zip(local, preferred))
    return tuple(positions.get(axis, axis).axis_id for axis in axes)


def _select_whole_ids(
    axes,
    low,
    split,
    vector,
    dtype_bytes,
    persistent,
    extent_values,
):
    """Existing no-loop preference and 4 KiB threshold, with explicit inputs."""
    total = (
        sympy.prod(extent_values[a.axis_id] for a in axes if a.role == "reduction")
        if persistent
        else 1
    )
    selected = set()
    low_axes = sorted(
        (a for a in axes if a.axis_id in low),
        key=lambda a: (
            (0, extent_values[a.axis_id])
            if isinstance(extent_values[a.axis_id], (int, sympy.Integer))
            else (1, sympy.default_sort_key(extent_values[a.axis_id]))
        ),
    )
    for axis in (*low_axes, *reversed(axes)):
        if (
            axis.role == "reduction"
            or axis.axis_id in split
            or axis.axis_id not in vector
            or axis.axis_id in selected
        ):
            continue
        if not isinstance(axis.extent, sympy.Integer):
            break
        total *= axis.extent
        if total * dtype_bytes > 4 * 1024:
            break
        selected.add(axis.axis_id)
    return tuple(a.axis_id for a in axes if a.axis_id in selected)


def _num_vector_core() -> int:
    """Resolve device core count only when code generation needs it."""
    return int(npu_config.num_vector_core)


def _add_wide_group_midpoints(boundaries):
    boundaries = sorted({int(boundary) for boundary in boundaries})
    expanded = []
    for index, boundary in enumerate(boundaries):
        if index and boundary // boundaries[index - 1] >= 4:
            lower = boundaries[index - 1]
            upper_midpoint = next_power_of_2((boundary + 1) // 2)
            lower_limit = next_power_of_2(lower * 8)
            expanded.append(min(lower_limit, upper_midpoint))
        expanded.append(boundary)
    return tuple(expanded)


# split and tiling axis selector
class SplitTiling:
    spatial_prefixes = ("w", "v", "t", "z", "y", "x")
    reduction_prefixes = ("r0_", "r1_")
    root_limits = (len(spatial_prefixes), len(reduction_prefixes))

    @staticmethod
    def select_axes(
        plan,
        accesses,
        axis_symbols,
        sizevars,
        *,
        vector_core_count,
        contiguous_reduction=False,
        bound_accesses=None,
        prefer_contiguous_rows=False,
        vectorize_welford_rows=False,
        grouped=False,
        persistent_reduction=False,
        element_bytes=4,
        axis_element_bytes=None,
        enable_no_loop=True,
        shared_combo=False,
    ):
        """Select execution axes before constructing the kernel's range trees.

        Access expressions use the logical Root coordinates. Bound schedules
        supply bound_accesses. Callers with only expressions can supply
        the precomputed multi-R adjacency via contiguous_reduction.
        Hints rank split and layout choices without changing axis extents.
        Per-axis element widths use the first selected split axis for the whole
        budget, with element_bytes as the default when no split axis exists.
        """
        axes = bound_accesses.roots if bound_accesses is not None else _logical_axes(plan)
        order = tuple(a.axis_id for a in axes)
        low = _low_axis_ids(accesses, tuple(zip(order, axis_symbols)))
        extents = {a.axis_id: a.extent.subs(sizevars.backed_var_to_val) for a in axes}
        split = _select_split_ids(
            axes,
            low,
            extents,
            sizevars.optimization_hint,
            vector_core_count,
            grouped,
        )
        if shared_combo:
            split = _shared_combo_split(
                split, axes, dict(zip(order, axis_symbols)), accesses, low,
                axis_element_bytes or dict.fromkeys(order, element_bytes),
                vector_core_count * npu_config.combo_kernel_max_waves,
            )
        secondary = ()
        if grouped:
            split, secondary = _grouped_split_ids(
                axes, split, extents, sizevars.optimization_hint, vector_core_count
            )
        if plan.kernel_ranges[1]:
            vector = _select_reduction_layout(
                plan, axes, low, accesses, sizevars,
                reduction_accesses=bound_accesses,
                contiguous_reduction=contiguous_reduction,
                prefer_contiguous_rows=prefer_contiguous_rows,
                persistent_reduction=persistent_reduction,
                shared_combo=shared_combo,
            )
        else:
            vector = _select_pointwise_layout(axes, bound_accesses, plan.node_maps, sizevars)
        if split and axis_element_bytes is not None:
            element_bytes = axis_element_bytes[split[0]]
        whole = (
            _select_whole_ids(
                axes,
                low,
                split,
                vector,
                element_bytes,
                persistent_reduction,
                extents,
            )
            if enable_no_loop
            else ()
        )
        if persistent_reduction:
            whole = tuple(
                a.axis_id for a in axes if a.axis_id in whole or a.role == "reduction"
            )
        if vectorize_welford_rows and len(vector) < len(order):
            # Promote the innermost non-whole row after the whole-axis budget
            # has been spent so that a newly vectorized row keeps its loop.
            row = next(
                axis.axis_id for axis in reversed(axes)
                if axis.role == "spatial" and axis.axis_id not in whole
            )
            vector = tuple(axis for axis in order if axis == row or axis in vector)
        return _AxisSelection(order, split, vector, whole, secondary)

    @staticmethod
    def collect_bound_accesses(coordinate, roots, features):
        """Bind external loads and all stores of scheduled nodes to logical Root coordinates."""
        nodes = list(features.scheduler_nodes())
        produced = {
            node.node.name if node.node is not None else node.get_name()
            for node in nodes
        }
        variables = tuple(root.index for root in roots)
        node_maps = {mapping.node_name: mapping for mapping in coordinate.node_maps}
        bound_accesses = _BoundAccesses(roots, nodes)
        indices = []
        for node in nodes:
            body = node._body
            mapping = node_maps[node.get_name()]
            num_iters = len(mapping.new_iter_vars)
            num_reductions = len(mapping.new_reduce_vars)
            # The installed body has the plan's proven positional iter/reduce groups.
            arguments = (
                variables[:num_iters],
                variables[num_iters:num_iters + num_reductions],
            )
            indexing = body.indexing_from_args(
                arguments, allow_same_symbol_in_index=True,
            )
            for access in body.memory_usage[MemoryUsageType.LOAD]:
                if not access.buffer_name.startswith("arg") and access.buffer_name in produced:
                    continue
                index = indexing[access.index_name]
                indices.append(index)
                bound_accesses.loads.append((node, index))
            for kind in (MemoryUsageType.STORE, MemoryUsageType.STORE_REDUCTION):
                for access in body.memory_usage[kind]:
                    index = indexing[access.index_name]
                    indices.append(index)
                    bound_accesses.stores.append((node, access, index))
        return bound_accesses, tuple(dict.fromkeys(indices))

    @classmethod
    def has_indirect_outer_reduction_accesses(cls, coordinate, roots, features, sizevars):
        """Check accesses after the caller has identified the spatial X and sole R roots.

        1. Every materialized store is direct and contiguous or broadcast in X,
           with at least one X-contiguous output.
        2. At least one indirect read is X-contiguous, with an index independent
           of X and a strided or indirect access along R.

        Other reads may be R-contiguous. _single_reduction_axes handles the
        resulting layout conflict when choosing the physical axis order.
        """
        accesses, _ = cls.collect_bound_accesses(coordinate, roots, features)
        materialized = list(_materialized_stores(accesses))
        if not materialized or any(
            entry.mode is not None or not index.free_symbols.isdisjoint(node._body.indirect_vars)
            for node, entry, index in materialized
        ):
            return False

        analyzer = NPUAxisAnalyzer(sizevars)
        reads, stores = _collect_access_strides(accesses, coordinate.node_maps, analyzer)
        x, r = (root.index for root in roots[-2:])
        if (
            not stores
            or any(
                store.kinds[x] not in (AxisStride.CONTIGUOUS, AxisStride.BROADCAST)
                for store in stores
            )
            or not any(store.kinds[x] == AxisStride.CONTIGUOUS for store in stores)
        ):
            return False

        return any(
            read.kinds[x] == AxisStride.CONTIGUOUS
            and read.indirect_axes
            and x not in read.indirect_axes
            and (r in read.indirect_axes or read.kinds[r] == AxisStride.STRIDED)
            for read in reads
        )

    @classmethod
    def execution_for_schedule(
        cls, coordinate, roots, features, persistent, *,
        vectorize_welford_rows=False, allow_grouped_autotune=True, shared_combo=False,
        prefer_contiguous_rows=False,
    ):
        """Select execution axes from installed bodies in logical Root coordinates."""
        bound_accesses, indices = cls.collect_bound_accesses(coordinate, roots, features)
        nodes = bound_accesses.nodes
        variables = tuple(root.index for root in roots)
        sizevars = V.graph.sizevars
        template = (
            "persistent_reduction" if persistent
            else "reduction" if features.is_reduction()
            else "pointwise"
        )
        selection = cls.select_axes(
            coordinate,
            indices,
            variables,
            sizevars,
            vector_core_count=_num_vector_core(),
            bound_accesses=bound_accesses,
            prefer_contiguous_rows=prefer_contiguous_rows,
            vectorize_welford_rows=vectorize_welford_rows,
            persistent_reduction=persistent,
            grouped=(
                allow_grouped_autotune and npu_config.enable_symbolic_shape_group_autotune
                and template in npu_config.symbolic_group_allow_templates
            ),
            shared_combo=shared_combo,
            axis_element_bytes={
                root.axis_id: get_byte_per_numel(get_axis_dtype(nodes, position))
                for position, root in enumerate(roots)
            },
        )
        execution = cls.build_execution(roots, selection)
        return execution, indices

    @staticmethod
    def build_roots(plan, sizevars):
        """Bind exactly one Root per rewritten axis with supported prefixes."""
        spatial, reduction = plan.kernel_ranges
        spatial_prefixes = SplitTiling.spatial_prefixes[
            len(SplitTiling.spatial_prefixes) - len(spatial) :
        ]
        prefixes = spatial_prefixes + SplitTiling.reduction_prefixes[: len(reduction)]
        roots = tuple(
            RootPlan(
                axis.axis_id,
                axis.role,
                axis.extent,
                prefix,
                sympy.Symbol(
                    "_root_" + axis.axis_id.replace(":", ""),
                    integer=True,
                    nonnegative=True,
                ),
            )
            for axis, prefix in zip(_logical_axes(plan), prefixes)
        )
        reduction_roots = tuple(root for root in roots if root.role == "reduction")
        if reduction_roots:
            analyzer = NPUAxisAnalyzer(sizevars)
            for root in reduction_roots:
                extent = root.extent
                if analyzer._positive_integer(extent):
                    continue
                status = (
                    "DISPROVEN"
                    if extent.is_integer is False or analyzer._known(extent <= 0)
                    else "UNKNOWN"
                )
                raise CannotPlanRoots(
                    AnalysisDiagnostic(
                        status,
                        "root_domain",
                        f"unsupported or unproved extent for {root.axis_id}",
                    )
                )
        return roots

    @staticmethod
    def build_execution(
        roots,
        selection,
        *,
        region_id=0,
        vector_blocks=(),
        program_blocks=(),
    ):
        """Materialize one selection, allocating parameters or fixed whole blocks.

        Per-axis overrides are positive integers or positive integer symbols.
        Selection is temporary policy output, not a second execution record.
        """
        vector_blocks = {a: sympy.sympify(b) for a, b in vector_blocks}
        program_blocks = {a: sympy.sympify(b) for a, b in program_blocks}
        vector_axes = selection.vector_axes
        planned = []
        for root in roots:
            axis = root.axis_id
            program = vector = pid = grid_dim = tensor_dim = None
            traversal = "scalar"
            if axis in selection.split_axes:
                grid_dim = selection.split_axes.index(axis)
                program = program_blocks.get(axis)
                if program is None:
                    program = sympy.Symbol(
                        f"{root.prefix.upper()}PROGRAM",
                        integer=True,
                        positive=True,
                    )
                pid = sympy.Symbol(
                    f"_program_id_{grid_dim}",
                    integer=True,
                    nonnegative=True,
                )
            if axis in vector_axes:
                tensor_dim = vector_axes.index(axis)
                whole = axis in selection.whole_axes
                traversal = "whole" if whole else "loop"
                vector = vector_blocks.get(axis)
                if vector is None:
                    if whole:
                        vector = root.extent
                    else:
                        vector = sympy.Symbol(
                            f"{root.prefix.upper()}BLOCK",
                            integer=True,
                            positive=True,
                        )
            planned.append(
                dataclasses.replace(
                    root,
                    tensor_dim=tensor_dim,
                    traversal=traversal,
                    vector_block=vector,
                    grid_dim=grid_dim,
                    program_block=program,
                    program_id=pid,
                )
            )
        return ExecutionPlan(
            tuple(planned),
            tuple(a for a in selection.axis_order if a not in selection.whole_axes),
            region_id,
            selection.grouped_secondary_roots,
        )

    def __init__(self, kernel: TritonKernel):
        self.kernel = kernel
        self.indexing = kernel.load_store_indexing

    @property
    def axis_entries(self):
        return self.kernel.ordered_entries()

    @staticmethod
    def get_length_val(x):
        length_expr = x.length
        if not isinstance(length_expr, sympy.Integer):
            return length_expr.subs(V.graph.sizevars.backed_var_to_val)
        else:
            return length_expr

    def prepare_grouped_meta(self):
        if not npu_config.enable_symbolic_shape_group_autotune:
            self.kernel.grouped_autotune_meta = None
            return
        if not self._is_grouped_template_enabled():
            self.kernel.grouped_autotune_meta = None
            return
        self.kernel.grouped_autotune_meta = self._build_grouped_meta()

    def _grouped_template_name(self):
        if self.kernel.persistent_reduction:
            return "persistent_reduction"
        if self.kernel.inside_reduction:
            return "reduction"
        return "pointwise"

    def _is_grouped_template_enabled(self):
        template = self._grouped_template_name()
        return template in npu_config.symbolic_group_allow_templates

    def _classify_split_axes(self):
        dynamic_split_axes = []
        static_split_axes = []
        for axis in self.kernel.split_axis:
            if isinstance(axis.length, sympy.Integer):
                static_split_axes.append(axis)
            else:
                dynamic_split_axes.append(axis)
        return dynamic_split_axes, static_split_axes

    def _select_primary_group_axis(self, dynamic_split_axes):
        if not dynamic_split_axes:
            return None
        for axis in self.axis_entries:
            if axis in dynamic_split_axes:
                return axis
        return dynamic_split_axes[0]


    def _dynamic_reduction_tiling_axis(self):
        """Sole dynamic reduction axis to bucket by runtime size while it stays a
        tiling axis (grid==1 over it). The reduction axis must NOT itself be a grid
        split axis (A5 has no cross-core combine -> grid>1 would overwrite the
        output); static non-reduction split axes are fine and drive the grid."""
        reduction_dynamic = [
            axis
            for axis in self.axis_entries
            if axis.is_reduction and not isinstance(axis.length, sympy.Integer)
        ]
        if len(reduction_dynamic) != 1:
            return None
        axis = reduction_dynamic[0]
        if axis in self.kernel.split_axis:
            return None
        return axis

    def _dynamic_pointwise_tiling_axis(self):
        """Return the sole dynamic pointwise axis when it is tiled, not split.

        Transpose and broadcast kernels commonly keep the dynamic inner axis in
        the tiling space while a static outer axis drives the grid.  That axis can
        still select grouped compile variants even though it has no grid block.
        """
        if self.kernel.persistent_reduction or self.kernel.inside_reduction:
            return None
        dynamic_axes = [
            axis
            for axis in self.axis_entries
            if not isinstance(axis.length, sympy.Integer)
        ]
        if len(dynamic_axes) != 1:
            return None
        axis = dynamic_axes[0]
        if axis in self.kernel.split_axis or axis not in self.kernel.tiling_axis:
            return None
        if self._pointwise_layout_kind() is None:
            return None
        return axis

    def _pointwise_layout_kind(self):
        """Classify transpose/broadcast from the kernel's memory indexings."""
        axis_symbols = tuple(axis.symbol() for axis in self.axis_entries)
        if not axis_symbols or not self.indexing:
            return None

        stride_orders = set()
        has_broadcast = False
        for index in self.indexing:
            axis_strides = []
            unsupported_index = False
            for axis in axis_symbols:
                stride = sympy.expand(index).coeff(axis)
                if stride == 0 and axis in index.free_symbols:
                    unsupported_index = True
                    break
                if stride != 0:
                    axis_strides.append((axis, stride))
            if unsupported_index:
                continue

            present = [axis for axis, _ in axis_strides]
            if len(present) < len(axis_symbols):
                has_broadcast = True
                continue

            strides = []
            for axis, stride in axis_strides:
                try:
                    stride = int(stride)
                except (TypeError, ValueError):
                    try:
                        stride = int(V.graph.sizevars.optimization_hint(stride))
                    except (AttributeError, KeyError, TypeError, ValueError):
                        strides = []
                        break
                strides.append((stride, axis))
            if strides:
                stride_orders.add(
                    tuple(axis for _, axis in sorted(strides, key=lambda x: x[0]))
                )

        has_transpose = len(stride_orders) > 1
        if has_transpose and has_broadcast:
            return "transpose_broadcast"
        if has_transpose:
            return "transpose"
        if has_broadcast:
            return "broadcast"
        return None

    def non_reduction_axis_names(self):
        return tuple(axis.name for axis in self.axis_entries if not axis.is_reduction)

    def all_axis_names(self):
        return tuple(axis.name for axis in self.axis_entries)

    def reduction_axis_names(self):
        return tuple(axis.name for axis in self.axis_entries if axis.is_reduction)


    def _has_dynamic_axis(self, axis_names):
        names = set(axis_names)
        for axis in self.axis_entries:
            if axis.name in names and not isinstance(axis.length, sympy.Integer):
                return True
        return False

    # Bucket boundaries on the group PRODUCT (reduction_product / outer_product).
    # A closed bucket tunes at its upper bound and the open tail at (max boundary *
    # 2). Kept to a single coarse boundary each. Adding closed buckets to the OUTER
    # (grid) axis backfires: the outer axis bakes XBLOCK from the representative, so
    # a mid-of-bucket runtime size (e.g. 257 in (256, 4096]) gets an XBLOCK tuned
    # for 4096 -> too few programs -> core underutilization. The single (256,) tail
    # (representative 512) is a better all-round compromise. Reduction keeps one
    # boundary wherever an outer axis drives the grid; see
    # _FULL_REDUCTION_BUCKETS for the grid==1 case, where the tile is the only
    # thing a bucket can tune and one boundary is too coarse.
    _REDUCTION_BUCKETS = (8192,)
    _OUTER_BUCKETS = (256,)
    # Boundaries for an outer group that also carries static axes, in units of the
    # dynamic axis (see _scale_buckets_by_static_factor). Such a group spans every
    # runtime size from a grid-starved shape up to a device-saturating one, which
    # a single bucket cannot serve: the representative bakes the compile-time
    # sub-blocks, and those decide how many rows each program walks.
    #
    # The boundaries are multiples of the core count because that is what makes a
    # bucket internally uniform: every shape in (k-1)*cores .. k*cores wants the
    # same k rows per program, so the representative's sub-blocks are right for
    # all of them. Aligning the boundaries anywhere else leaves shapes that want
    # fewer rows sharing a variant tuned for more.

    @staticmethod
    def _outer_buckets_with_static_axes():
        vector_core = _num_vector_core()
        return tuple(vector_core * k for k in range(1, 6))

    # Boundaries for a reduction that owns the whole kernel: no outer axis, no
    # split axis, so grid==1 and the tile alone decides how many passes the loop
    # makes. The single _REDUCTION_BUCKETS boundary puts every such axis in one
    # bucket whose representative is its upper bound, so an axis running 64..256
    # elements is tuned as if it were 8192 and picks a tile it never fills.
    #
    # Boundaries step by four, so above the first bucket no shape shares a
    # variant tuned for more than four times its own size. The ladder starts at
    # 64 because the small end is where the loop's own overhead is the whole
    # cost, and it keeps 8192 on top so the open tail above it draws the same
    # representative it draws today.
    _FULL_REDUCTION_BUCKETS = (64, 256, 1024, 4096, 8192)

    def _axis_static_length(self, axis):
        try:
            return int(self.get_length_val(axis))
        except (TypeError, ValueError):
            try:
                return int(V.graph.sizevars.optimization_hint(axis.length))
            except (AttributeError, KeyError, TypeError, ValueError):
                return 1

    def _static_group_factor(self, axis_names):
        names = set(axis_names)
        factor = 1
        for axis in self.axis_entries:
            if axis.name in names and isinstance(axis.length, sympy.Integer):
                factor *= max(1, self._axis_static_length(axis))
        return factor

    def _scale_buckets_by_static_factor(self, buckets, axis_names, wide_buckets=None):
        # The boundaries describe the group PRODUCT, so the static axes of the group
        # are already baked into every runtime value. A group whose static factor
        # exceeds a boundary would otherwise put every reachable shape in the open
        # tail, and the tail representative (2 * boundary) divided by that factor
        # collapses the dynamic axis to a single element: the group then gets tuned
        # on a workload that cannot fill the grid. Scaling keeps the boundaries
        # expressed in the dynamic axis, which is what the buckets mean to separate.
        static_factor = self._static_group_factor(axis_names)
        if static_factor <= 1:
            return buckets
        if wide_buckets is not None:
            buckets = wide_buckets
        return tuple(boundary * static_factor for boundary in buckets)

    def _default_dynamic_axis_feature(
        self,
        dynamic_split_axes,
        static_split_axes,
        feature_name="pointwise",
        fallback_dynamic_axis=None,
    ):
        # The default policy is defined for one dynamic axis. Keep unsupported
        # multi-symbol split cases out of this feature construction.
        if len(dynamic_split_axes) > 1:
            return None

        dynamic_axis = (
            dynamic_split_axes[0]
            if dynamic_split_axes
            else fallback_dynamic_axis
        )
        if dynamic_axis is None or isinstance(dynamic_axis.length, sympy.Integer):
            return None
        axis_order = {
            axis.name: index for index, axis in enumerate(self.axis_entries)
        }
        dynamic_order = axis_order[dynamic_axis.name]
        prefix_axes = [
            axis
            for axis in static_split_axes
            if axis_order[axis.name] < dynamic_order
        ]
        suffix_axes = [
            axis
            for axis in static_split_axes
            if axis_order[axis.name] > dynamic_order
        ]

        # Static split axes retain their split role. Axes before the dynamic
        # axis are part of the grouped outer-product feature. All split axes
        # are excluded from the tiling product used to classify the dynamic
        # workload, so the resulting bounds already describe that product.
        split_axis_names = {axis.name for axis in self.kernel.split_axis}
        tiling_product = 1
        for axis in self.kernel.tiling_axis:
            if axis.name not in split_axis_names and axis.name != dynamic_axis.name:
                tiling_product *= max(1, self._axis_static_length(axis))

        vector_core = _num_vector_core()
        dtype_axis = (
            self.kernel.split_axis[0]
            if self.kernel.split_axis
            else dynamic_axis
        )
        axis_dtype = self.kernel.get_axis_dtype(dtype_axis)
        dtype_bytes = max(1, get_byte_per_numel(axis_dtype))
        base = max(1, (4096 * vector_core + tiling_product - 1) // tiling_product)
        lower = max(
            (4 * 1024) // dtype_bytes // max(1, tiling_product),
            next_power_of_2(2 * vector_core),
        )
        prefix_product = 1
        for axis in prefix_axes:
            prefix_product *= max(1, self._axis_static_length(axis))
        upper = max(
            prefix_product * _LARGE_GROUP_SYMBOLIC_AXIS,
            next_power_of_2(8 * vector_core),
            base,
        )
        boundaries = [lower, upper]
        if suffix_axes:
            boundaries.insert(0, next_power_of_2(max(1, vector_core // 2)))
        boundaries = _add_wide_group_midpoints(boundaries)

        feature_axis_names = tuple(axis.name for axis in (*prefix_axes, dynamic_axis))
        return GroupFeatureSpec(
            feature_name,
            "outer_product",
            feature_axis_names,
            boundaries,
        )

    def _build_group_features(
        self,
        workload,
        primary_axis,
        pointwise_layout=None,
        dynamic_split_axes=(),
        static_split_axes=(),
    ):
        if self.kernel.persistent_reduction or self.kernel.inside_reduction:
            outer_names = self.non_reduction_axis_names()
            reduction_names = self.reduction_axis_names()
            # Emit a feature only for a group with a dynamic axis: a static group
            # has a constant product (one reachable bucket), so bucketing it just
            # adds unreachable group ids. Works for the symbolic dim on either
            # side. Reduction axis stays grid==1; grid comes from outer split axes.
            features = []
            if outer_names and self._has_dynamic_axis(outer_names):
                features.append(
                    GroupFeatureSpec(
                        "outer",
                        "outer_product",
                        outer_names,
                        self._scale_buckets_by_static_factor(
                            self._OUTER_BUCKETS,
                            outer_names,
                            self._outer_buckets_with_static_axes(),
                        ),
                    )
                )
            if reduction_names and self._has_dynamic_axis(reduction_names):
                owns_whole_kernel = not outer_names and not self.kernel.split_axis
                features.append(
                    GroupFeatureSpec(
                        "reduction",
                        "reduction_product",
                        reduction_names,
                        self._scale_buckets_by_static_factor(
                            self._FULL_REDUCTION_BUCKETS
                            if owns_whole_kernel
                            else self._REDUCTION_BUCKETS,
                            reduction_names,
                        ),
                    )
                )
            return tuple(features)
        if workload == "elementwise":
            default_feature = self._default_dynamic_axis_feature(
                dynamic_split_axes,
                static_split_axes,
                feature_name="elementwise_numel",
                fallback_dynamic_axis=primary_axis,
            )
            if default_feature is not None:
                return (default_feature,)
            return (
                GroupFeatureSpec(
                    "elementwise_numel",
                    "outer_product",
                    self.all_axis_names(),
                    (_num_vector_core() * 4096,),
                ),
            )
        if pointwise_layout in ("broadcast", "transpose_broadcast"):
            return (
                GroupFeatureSpec(
                    "pointwise_broadcast_axis",
                    "axis",
                    (primary_axis.name,),
                    (16, 64, 256, 1024, 4096),
                ),
            )
        if pointwise_layout == "transpose":
            return (
                GroupFeatureSpec(
                    "pointwise_transpose_axis",
                    "axis",
                    (primary_axis.name,),
                    (64, 128, 256, 512),
                ),
            )
        default_feature = self._default_dynamic_axis_feature(
            dynamic_split_axes, static_split_axes
        )
        return (default_feature,) if default_feature is not None else ()

    @staticmethod
    def _alpha_rename_access_vars(dep):
        replacements = {
            var: sympy.Symbol(f"elementwise_dim_{idx}", integer=True, nonnegative=True)
            for idx, var in enumerate(dep.var_names)
        }
        return replacements

    def _make_access_signature(self, dep):
        if dep.is_indirect() or dep.mode is not None:
            return None
        normalized = dep.normalize()
        replacements = self._alpha_rename_access_vars(normalized)
        index = sympy_subs(
            normalized.index - normalized.get_offset(),
            replacements,
        )
        sizes = tuple(sympy_subs(size, replacements) for size in normalized.size)
        return (
            V.graph.sizevars.simplify(index),
            tuple(V.graph.sizevars.simplify(size) for size in sizes),
        )

    @staticmethod
    def _same_access_signature(left, right):
        left_index, left_sizes = left
        right_index, right_sizes = right
        if len(left_sizes) != len(right_sizes):
            return False
        sizevars = V.graph.sizevars
        return sizevars.statically_known_equals(left_index, right_index) and all(
            sizevars.statically_known_equals(left_size, right_size)
            for left_size, right_size in zip(left_sizes, right_sizes)
        )

    def _all_access_signatures_equal(self, signatures):
        if not signatures:
            return False
        reference = signatures[0]
        return all(
            self._same_access_signature(reference, signature)
            for signature in signatures[1:]
        )

    @staticmethod
    def _has_unsupported_elementwise_semantics(node):
        return any(node._body.has_op(op) for op in _ELEMENTWISE_UNSUPPORTED_OPS)

    @staticmethod
    def _is_constant_only_body(node):
        op_names = set(node._body.op_counts)
        return bool(node._body.op_counts.get("constant")) and op_names <= _NEUTRAL_CONSTANT_OPS

    def _classify_elementwise_node(self, node):
        if node.has_side_effects() or node.has_aliasing_or_mutation():
            return None
        if self._has_unsupported_elementwise_semantics(node):
            return None

        reads = tuple(node.read_writes.reads)
        writes = tuple(node.read_writes.writes)
        if not writes or node.read_writes.index_exprs:
            return None
        if not all(isinstance(dep, MemoryDep) for dep in writes):
            return None

        write_signatures = tuple(self._make_access_signature(dep) for dep in writes)
        if any(signature is None for signature in write_signatures):
            return None
        if not self._all_access_signatures_equal(write_signatures):
            return None
        reference = write_signatures[0]

        if not reads:
            # Constant-only producers are neutral only when the kernel also has
            # a direct external tensor read.
            if self._is_constant_only_body(node):
                return "neutral_constant", reference
            return None

        if not all(isinstance(dep, MemoryDep) for dep in reads):
            return None
        read_signatures = tuple(self._make_access_signature(dep) for dep in reads)
        if any(signature is None for signature in read_signatures):
            return None
        if not all(
            self._same_access_signature(reference, signature)
            for signature in read_signatures
        ):
            return None
        return "direct", reference

    @staticmethod
    def _neutral_outputs_are_consumed(classifications):
        # A neutral node must represent an internal value, not an independent
        # generated output fused horizontally into the same kernel.
        consumed_names = {
            dep.name
            for node, _, _ in classifications
            for dep in node.read_writes.reads
            if isinstance(dep, MemoryDep)
        }
        return all(
            dep.name in consumed_names
            for node, kind, _ in classifications
            if kind == "neutral_constant"
            for dep in node.read_writes.writes
        )

    @staticmethod
    def _has_external_direct_read(classifications):
        produced_names = {
            dep.name
            for node, _, _ in classifications
            for dep in node.read_writes.writes
            if isinstance(dep, MemoryDep)
        }
        return any(
            dep.name not in produced_names
            for node, kind, _ in classifications
            if kind == "direct"
            for dep in node.read_writes.reads
            if isinstance(dep, MemoryDep)
        )

    def _classify_group_workload(self, template):
        if template != "pointwise":
            return None
        nodes = tuple(self.kernel.features.scheduler_nodes())
        if not nodes:
            return None

        classifications = []
        for node in nodes:
            result = self._classify_elementwise_node(node)
            if result is None:
                return None
            kind, reference = result
            classifications.append((node, kind, reference))

        references = tuple(reference for _, _, reference in classifications)
        if not self._all_access_signatures_equal(references):
            return None
        if not self._neutral_outputs_are_consumed(classifications):
            return None
        if not self._has_external_direct_read(classifications):
            return None
        return "elementwise"

    def _build_grouped_meta(self):
        dynamic_split_axes, static_split_axes = self._classify_split_axes()
        template = self._grouped_template_name()
        workload = self._classify_group_workload(template)
        pointwise_layout = None
        secondary_names = ()
        if dynamic_split_axes:
            primary_axis = self._select_primary_group_axis(dynamic_split_axes)
            if primary_axis is None:
                return None
            plan = self.kernel.execution_plan
            entries = {
                root.axis_id: self.kernel.range_tree_nodes[symbol]
                for root, symbol in zip(plan.roots, self.kernel._planned_entry_symbols, strict=True)
            }
            secondary_axes = [entries[root] for root in plan.grouped_secondary_roots]
            dynamic_split_axes = [primary_axis, *secondary_axes]
            secondary_names = tuple(axis.name for axis in secondary_axes)
        else:
            if template in ("persistent_reduction", "reduction"):
                primary_axis = self._dynamic_reduction_tiling_axis()
            else:
                primary_axis = self._dynamic_pointwise_tiling_axis()
                pointwise_layout = self._pointwise_layout_kind()
            if primary_axis is None:
                return None
        static_names = tuple(axis.name for axis in static_split_axes)
        runtime_block_arg_names = tuple(
            f"{axis.name.upper()}BLOCK" for axis in self.kernel.split_axis
        )
        feature_specs = self._build_group_features(
            workload,
            primary_axis,
            pointwise_layout,
            dynamic_split_axes,
            static_split_axes,
        )
        if not feature_specs:
            return None
        return GroupedKernelMeta(
            enabled=True,
            template=template,
            workload=workload,
            primary_group_axis=primary_axis.name,
            static_split_axes=static_names,
            secondary_runtime_symbolic_axes=secondary_names,
            group_features=tuple(feature_specs),
            runtime_block_arg_names=runtime_block_arg_names,
        )
