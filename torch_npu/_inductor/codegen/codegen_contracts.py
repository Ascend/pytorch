"""Immutable logical-coordinate results and construction-time execution records."""

from dataclasses import dataclass, field
from typing import Literal

import sympy
from torch.utils._sympy.functions import FloorDiv, ModularIndexing


Ranges = tuple[tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]]
OperationSite = tuple[str | None, int]  # None is the root block; then FX position.


@dataclass(frozen=True)
class ExpressionRewrite:
    original: sympy.Basic
    rewritten: sympy.Basic
    # Uneliminated projections retain their exact semantics.
    residual: tuple[sympy.Expr, ...] = field(init=False)

    def __post_init__(self):
        projections = self.rewritten.atoms(FloorDiv, ModularIndexing)
        residual = tuple(sorted(projections, key=sympy.default_sort_key))
        object.__setattr__(self, "residual", residual)


@dataclass(frozen=True)
class IndirectBinding:
    site: OperationSite
    target: str
    symbol: sympy.Symbol
    size: ExpressionRewrite
    check: bool
    wrap_neg: bool
    # Original graph keys for this producer and its enclosing masks.
    source_index_names: frozenset[str] = frozenset()


@dataclass(frozen=True)
class NodeCoordinateMap:
    node_name: str
    region_id: int
    new_iter_vars: tuple[sympy.Symbol, ...]
    new_reduce_vars: tuple[sympy.Symbol, ...]
    new_ranges: Ranges
    # New -> old, in the original body's iter_vars + reduce_vars order.
    old_indices: tuple[sympy.Expr, ...]
    indexing: tuple[tuple[str, ExpressionRewrite], ...]
    indirect_bindings: tuple[IndirectBinding, ...] = ()
    operations: tuple[tuple[OperationSite, str], ...] = ()
    access_index_names: frozenset[str] = frozenset()

    @property
    def indirect_source_index_names(self) -> frozenset[str]:
        return frozenset(
            name for binding in self.indirect_bindings for name in binding.source_index_names
        )


@dataclass(frozen=True)
class AnalysisDiagnostic:
    status: Literal["DISPROVEN", "UNKNOWN", "UNSUPPORTED"]
    stage: str
    reason: str
    node_name: str | None = None
    expr: sympy.Basic | None = None


@dataclass(frozen=True)
class CoordinatePlan:
    mode: Literal["identity", "linearized"]
    kernel_ranges: Ranges
    node_maps: tuple[NodeCoordinateMap, ...]
    # Reasons alternatives were declined; they do not invalidate this plan.
    diagnostics: tuple[AnalysisDiagnostic, ...] = ()
    reuse_original_bodies: bool = False

    @property
    def has_loop_projections(self):
        for mapping in self.node_maps:
            variables = set(mapping.new_iter_vars + mapping.new_reduce_vars)
            if any(
                variables.intersection(projection.free_symbols)
                for name, rewrite in mapping.indexing
                if not self.reuse_original_bodies or name in mapping.access_index_names
                for projection in rewrite.residual
            ):
                return True
        return False


@dataclass(frozen=True)
class RootPlan:
    """One rewritten axis and its execution; no flattening or identity map."""

    axis_id: str
    role: Literal["spatial", "reduction"]
    extent: sympy.Expr
    prefix: str
    index: sympy.Symbol
    tensor_dim: int | None = None
    traversal: Literal["scalar", "whole", "loop"] = "scalar"
    vector_block: sympy.Integer | sympy.Symbol | None = None
    grid_dim: int | None = None
    program_block: sympy.Integer | sympy.Symbol | None = None
    program_id: sympy.Symbol | None = None

    @property
    def loop_step(self):
        if self.traversal == "scalar":
            return sympy.S.One
        if self.traversal == "loop":
            return self.vector_block
        return None

    @property
    def program_count(self):
        if self.program_block is None:
            return sympy.S.One
        from torch.utils._sympy.functions import FloorDiv

        block = self.program_block
        return FloorDiv(self.extent + block - 1, block)


@dataclass(frozen=True)
class ValueLayout:
    region_id: int
    phase: Literal["pointwise", "main", "post"]
    # Rewritten axis IDs in tensor_dim order; equal shapes do not imply
    # equal layouts. Each logical axis has exactly one Root.
    axes: tuple[str, ...]
    shape: tuple[sympy.Expr, ...]
    result_projection: tuple[int, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    roots: tuple[RootPlan, ...]
    loop_order: tuple[str, ...]
    region_id: int
    grouped_secondary_roots: tuple[str, ...] = ()

    @property
    def ordered_root_ids(self):
        traversed = iter(self.loop_order)
        return tuple(
            root.axis_id if root.traversal == "whole" else next(traversed)
            for root in self.roots
        )

    @property
    def value_layout(self):
        vectors = sorted(
            (root for root in self.roots if root.tensor_dim is not None),
            key=lambda root: root.tensor_dim,
        )
        return ValueLayout(
            self.region_id,
            "main" if any(r.role == "reduction" for r in self.roots) else "pointwise",
            tuple(r.axis_id for r in vectors),
            tuple(r.vector_block for r in vectors),
            tuple(i for i, r in enumerate(vectors) if r.role == "spatial"),
        )


@dataclass(frozen=True)
class AccessValue:
    # Only a local data producer identity or a typed literal/index, never an
    # FX Node or a serialized value graph. Producer sites belong to this body.
    kind: Literal["literal", "index", "producer"]
    value: str | sympy.Basic | OperationSite
    dtype: str | None = None
    coordinates: tuple[sympy.Symbol, ...] = ()
    indirect_symbols: tuple[sympy.Symbol, ...] = ()


@dataclass(frozen=True)
class MaskScope:
    predicate: AccessValue
    other: AccessValue


@dataclass(frozen=True)
class IndirectAccess:
    symbol: sympy.Symbol
    source: AccessValue
    size: sympy.Expr
    check: bool
    wrap_neg: bool


@dataclass(frozen=True)
class AccessKey:
    node_name: str
    region_id: int
    kind: Literal["load", "load_seed", "store", "store_reduction"]
    buffer: str
    address: sympy.Expr
    masks: tuple[MaskScope, ...]
    dtype: str
    mode: str | None
    indirect: tuple[IndirectAccess, ...] = ()


@dataclass(frozen=True)
class AccessFact:
    key: AccessKey
    site: OperationSite


@dataclass(frozen=True)
class AccessPlan:
    key: AccessKey
    pointer_axes: tuple[str, ...]
    value_layout: ValueLayout


@dataclass(frozen=True)
class ReductionFact:
    node_name: str
    region_id: int
    site: OperationSite
    kind: str
    dtypes: tuple[str, ...]
    source_dtypes: tuple[str, ...]
    inputs: tuple[AccessValue, ...]
    masks: tuple[MaskScope, ...]
    ranges: tuple[tuple[sympy.Symbol, sympy.Expr], ...]
    reduction_vars: tuple[sympy.Symbol, ...]
    # Canonical member name and group size identify the lowering-marked group.
    output_group: tuple[str, int] | None = None
    output_index: int | None = None


@dataclass(frozen=True)
class ReductionLayout:
    input_layout: ValueLayout
    kept_roots: tuple[str, ...]
    reduction_roots: tuple[str, ...]
    permutation: tuple[int, ...]
    reduction_dim: int
    result: ValueLayout

    @property
    def is_trailing(self):
        return self.reduction_dim == len(self.result.axes)

    def pack_shape(self, shape, block):
        """Use the same spatial slots for symbolic blocks and Triton Entry names."""
        spatial = [shape[i] for i in self.input_layout.result_projection]
        spatial.insert(self.reduction_dim, block)
        return tuple(spatial)

    @property
    def packed_shape(self):
        sizes = dict(zip(self.input_layout.axes, self.input_layout.shape))
        block = sympy.prod(sizes[axis] for axis in self.reduction_roots)
        return self.pack_shape(self.input_layout.shape, block)

    def keepdims_shape(self, shape, singleton):
        return tuple(
            singleton if axis in self.reduction_roots else size
            for axis, size in zip(self.input_layout.axes, shape, strict=True)
        )

    @property
    def keepdims(self):
        from dataclasses import replace

        return replace(
            self.input_layout,
            phase="post",
            shape=self.keepdims_shape(self.input_layout.shape, sympy.S.One),
        )


@dataclass(frozen=True)
class ReductionPlan:
    """One collective: input facts, value layout and selected mathematics.

    Full reductions initialize inside the spatial tile before all R loops and
    finalize after all R loops, before post. Scan carries use that same domain
    but expose each valid prefix tile. The layout includes scalar spatial axes.
    Arg reductions retain the original logical numbering and lowest-index ties.
    """

    fact: ReductionFact
    layout: ReductionLayout
    algorithm: str
    accumulation_dtypes: tuple[str, ...]
    output_components: tuple[str, ...]
    coverage: Literal["whole", "loop"]
    validity: tuple[sympy.Basic, ...]
    members: tuple[tuple[str, OperationSite, int], ...] = ()

    def _math(self):
        """Update, finalizer, and NaN convention for the selected algorithm."""
        kind = self.fact.kind
        if self.algorithm in ("whole_reduce", "lane_accumulate_then_reduce"):
            update = None
            if self.coverage == "loop":
                update = f"ir.get_reduction_combine_fn:{kind}"
            from torch._inductor.codegen.triton import get_triton_reduction_function

            final = get_triton_reduction_function(kind)
            nan_rule = "propagate_nan" if kind in ("min", "max") else "as_in_selected_helper"
            return update, final, nan_rule

        if self.algorithm == "logical_argreduce":
            extremum = "max" if kind.startswith("argmax") else "min"
            update = None
            if self.coverage == "loop":
                update = (
                    f"torch._inductor.runtime.triton_helpers.{extremum}imum_with_index"
                )
            final = f"torch_npu._inductor.runtime.triton_helpers.{extremum}_with_index"
            return update, final, "community_argreduce_nan_and_lowest_index"

        if self.algorithm == "ordered_associative_scan":
            return (
                "captured_scan_combine",
                "tl.associative_scan",
                "as_in_selected_helper",
            )
        if self.algorithm in ("npu_centered_two_pass", "npu_raw_moments"):
            update = (
                "sum_then_mean" if self.algorithm == "npu_centered_two_pass"
                else "sum_and_sum_of_squares"
            )
            final = "tl.sum"
        elif self.algorithm in (
            "online_welford_two_pass", "online_welford_raw_moments",
            "weighted_online_two_pass", "weighted_online_raw_moments",
        ):
            update = f"torch._inductor.runtime.triton_helpers.{kind}"
            helper = "welford_raw" if self.algorithm.endswith("raw_moments") else "welford"
            final = f"torch_npu._inductor.runtime.triton_helpers.{helper}"
        else:
            raise ValueError(f"unknown reduction algorithm: {self.algorithm}")
        return update, final, "selected_formula_without_clamp"

    @property
    def update_helper(self):
        return self._math()[0]

    @property
    def finalize_helper(self):
        return self._math()[1]

    @property
    def nan_rule(self):
        return self._math()[2]

    @property
    def logical_count(self):
        ranges = dict(self.fact.ranges)
        return sympy.prod(ranges[v] for v in self.fact.reduction_vars)

    @property
    def index_input(self):
        if (
            self.fact.kind.startswith(("argmax", "argmin"))
            and len(self.fact.inputs) == 2
        ):
            return self.fact.inputs[1]
        return None

    @property
    def count_mode(self):
        if self.fact.kind == "welford_combine":
            return "input_weights"
        if self.fact.kind == "welford_reduce":
            return "logical_domain" if self.coverage == "whole" else "valid_samples"
        return "not_statistical"

    @property
    def weight_input(self):
        return self.fact.inputs[2] if self.fact.kind == "welford_combine" else None

    @property
    def carry_rule(self):
        if self.fact.kind == "scan" and self.coverage == "loop":
            return "last_valid_packed_lane"
        return None

    @property
    def output_ready(self):
        return (
            "after_each_valid_prefix_tile"
            if self.fact.kind == "scan"
            else "after_all_r"
        )
