import dataclasses
import functools
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import MappingProxyType
from typing import Any, cast

import sympy

import torch
from torch._inductor import config, ir
from torch._inductor.codegen.common import (
    ArgName,
    IndentedBuffer,
    SizeArg,
    TensorArg,
    WorkspaceArg,
)
from torch._inductor.codegen.simd import DisableReduction, EnableReduction
from torch._inductor.codegen.triton import (
    constant_repr,
    CSEVariable,
    FixedTritonConfig,
    get_triton_reduction_function,
    IndexingOptions,
    is_welford_reduction,
    IterationRangesRoot,
    low_precision_fp,
    triton_acc_type,
    triton_compute_type,
    triton_reshape,
    TritonCSE,
    TritonCSEVariable,
    TritonKernel,
    TritonKernelOverrides,
    TritonPrinter,
    TritonSymbols,
    maybe_upcast_float32,
    upcast_acc_dtype,
)
from torch._inductor.codegen.triton_utils import (
    config_of,
    equal_1_arg_indices,
    select_tile_hint,
    should_unwrap_unspec_arg,
    signature_of,
    signature_to_meta,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import IRNode
from torch._inductor.loop_body import LoopBody
from torch._inductor.runtime import triton_heuristics
from torch._inductor.runtime.hints import DeviceProperties, ReductionHint
from torch._inductor.shape_propagation import get_broadcasted_shape
from torch._inductor.utils import (
    DelayReplaceLine,
    Placeholder,
    upcast_compute_type,
)
from torch._inductor.virtualized import ReductionType, V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv

from torch_npu._compat.inductor import triton_kernel_with_load_scope

from .. import config as npu_config
from ..config import log
from ..fx_passes.utils.schedule_node_utils import is_multi_stream
from ..lowering_common import run_once
from ..runtime import triton_heuristics as npu_triton_heuristics
from ..runtime.symbolic_grouping import (
    UnsupportedGroupedPlan,
    build_group_representatives,
    estimate_grouped_benchmark_footprint,
)
from .access_facts import CannotPlanAccess
from .codegen_contracts import AccessPlan, CoordinatePlan, ReductionLayout, RootPlan
from .loop_emitter import LoopEmitter
from .kernel_analysis import (
    CannotPlanReduction,
    IndexAnalysis,
    ORDINARY_REDUCTION_KINDS,
    ReductionAnalysis,
    reduction_acc_dtype,
)
from .split_tiling import SplitTiling, _low_axis_ids
from .triton_utils import get_axis_dtype, NPUKernelType


class NPUTritonPrinter(TritonPrinter):
    """Print symbolic expressions without introducing unsupported f64 DSL."""

    @staticmethod
    def _get_scalar_float_type() -> str:
        return "tl.float32"


npu_texpr = NPUTritonPrinter().doprint


@dataclasses.dataclass
class _ReductionFinalizer:
    kind: ReductionType
    dim: int
    result_shape: tuple[str, ...]
    operand: CSEVariable | None = None


class NPUTritonCSE(TritonCSE):
    def generate(self, buffer, expr, **kwargs):
        # Drop both deferred and resolved TritonKernel.load hints before CSE.
        # Block pointer loads can be nested in a reshape or broadcast.
        if isinstance(expr, DelayReplaceLine) and expr.key == "<EP>":
            expr = expr.line.replace(", eviction_policy='<EP>'", "")
        elif isinstance(expr, str) and "tl.load(" in expr:
            expr = expr.replace(", eviction_policy='evict_last'", "")
            expr = expr.replace(", eviction_policy='evict_first'", "")
        return super().generate(buffer, expr, **kwargs)


class NPULinearTritonCSE(NPUTritonCSE):
    def augment_key(self, cache_key):
        # Upstream keys reduction_cache by the broadcast value, after unpacking
        # the arg index. Distinguish inputs with different masks or explicit indices.
        kernel = V.kernel
        return super().augment_key(cache_key), kernel._reduction_mask_rows, kernel._reduction_index


class NPUTritonKernelOverrides(TritonKernelOverrides):
    """Device operations used by the linear kernel."""

    @staticmethod
    @maybe_upcast_float32()
    def tanh(x):
        return f"tl_math.tanh({x})"


class NPUIterationRangesRoot(IterationRangesRoot):
    """Expose the planned vector block and predicate to community indexing."""

    plan: RootPlan | None

    def block_size(self):
        if self.tensor_dim is None:
            return sympy.S.One
        symbol = self.var_list[0] if self.var_list else None
        if symbol is not None:
            return sympy.Symbol(
                f"{symbol.name.upper()}BLOCK_SUB", integer=True, positive=True
            )
        return super().block_size()

    def mask_name(self):
        symbol = self.var_list[0] if self.var_list else None
        if symbol is not None:
            return f"{symbol}_mask"
        return super().mask_name()


# 1. Both SIMT_ONLY and SIMD_SIMT_MIX request pure SIMT candidates. On
#    A2/A3 use the default template, which compiles through the SIMD pipeline.
# 2. On Ascend 950, all community kernels use pure SIMT, including kernels
#    emitted after linear planning fails.
# 3. Residual loop projections, indirect indexing and LoopBody ops.masked
#    select both modes for Linear kernels unless determinism is required.
#    Tail masks and ops.where alone keep the default template.
def _select_npu_kernel_type(
    features, *, coordinate_plan: CoordinatePlan | None = None,
) -> NPUKernelType:
    if not npu_config.is_ascend950:
        return NPUKernelType.SIMT_TEMPLATE

    if coordinate_plan is None:
        return NPUKernelType.SIMT_ONLY

    if (
        features.contains_op("indirect_indexing")
        or features.contains_op("masked")
        or coordinate_plan.has_loop_projections
    ):
        # Pure SIMT and template math can round differently even for the same tile.
        if config.deterministic or config.batch_invariant or torch.are_deterministic_algorithms_enabled():
            return NPUKernelType.SIMT_TEMPLATE
        return NPUKernelType.SIMD_SIMT_MIX
    return NPUKernelType.SIMT_TEMPLATE


def _single_reduction_pass_nodes(node_schedule):
    """Return nodes in the sole active reduction pass, or None for multi-pass schedules."""
    passes = []
    current = []
    enabled = True
    for entry in node_schedule:
        if entry is DisableReduction:
            if enabled and current:
                passes.append(current)
                current = []
            enabled = False
        elif entry is EnableReduction:
            enabled = True
        elif enabled:
            current.append(entry)
    if enabled and current:
        passes.append(current)
    return passes[0] if len(passes) == 1 else None


class _NPUTritonKernelBase(triton_kernel_with_load_scope(TritonKernel)):
    """Device policy shared by the community and planned NPU kernels."""

    kexpr = npu_texpr
    _helper_import = "from torch_npu._inductor.runtime import triton_helpers"

    @classmethod
    @functools.lru_cache(None)
    def gen_common_triton_imports(cls) -> str:
        imports = IndentedBuffer()
        imports.splice(super().gen_common_triton_imports())
        imports.splice(
            f"""
            import torch
            import torch_npu
            if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
                torch_npu.npu._initialized = True
            from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
            {cls._helper_import}
            from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math
            """
        )
        return imports.getvalue()

    def should_use_cooperative_reduction(self) -> bool:
        return False


@run_once
def patch_triton_get_block_shape():
    # pytorch/pytorch#209895: iteration_ranges_scalar_code emits tl.full([1] * ndim, ...).
    # A scalar range can therefore contribute missing leading dimensions to an index.
    original = TritonSymbols.get_block_shape.__func__

    @functools.wraps(original)
    def get_block_shape(cls, expr):
        shape = original(cls, expr)
        kernel = V.kernel
        if not isinstance(kernel, _NPUTritonKernelBase):
            return shape

        ndim = kernel.triton_tensor_ndim()
        if len(shape) >= ndim:
            return shape
        for symbol in expr.free_symbols:
            entry = kernel.range_tree_nodes.get(symbol)
            if entry is not None and entry.root.tensor_dim is None:
                return get_broadcasted_shape(shape, (1,) * ndim)
        return shape

    TritonSymbols.get_block_shape = classmethod(get_block_shape)


class NPUTritonKernel(_NPUTritonKernelBase):
    """Community range trees and loop emission with NPU launch metadata."""

    def __init__(self, tiling, *args, features, **kwargs):
        # Standalone source generation constructs a kernel directly.
        self.apply_feature_required_overrides(features, kwargs)
        super().__init__(tiling, *args, features=features, **kwargs)
        self.cse = NPUTritonCSE(self.newvar_prefix, self.suffix)

    def _has_constant_mask(self, tree: IterationRangesRoot) -> bool:
        # NPU autotuning can select non-power-of-two block sizes after codegen,
        # so divisibility by the heuristic max block does not prove that every
        # candidate has no tail. Fixed configs use the actual block size and
        # can safely retain the upstream optimization.
        if self.fixed_config is None:
            return False
        return super()._has_constant_mask(tree)

    def add_npu_inductor_meta(self, inductor_meta):
        normal_range_trees = [
            tree
            for tree in self.range_trees
            if not tree.is_reduction and tree.tensor_dim is not None
        ]
        reduction_range_trees = [tree for tree in self.range_trees if tree.is_reduction]

        split_axis = [tree.tensor_dim for tree in normal_range_trees]
        tiling_axis = [tree.tensor_dim for tree in normal_range_trees]
        axis_names = [tree.prefix for tree in normal_range_trees]
        if self.inside_reduction:
            tiling_axis += [tree.tensor_dim for tree in reduction_range_trees]
            axis_names += [tree.prefix for tree in reduction_range_trees]

        inductor_meta["requires_no_linear_block_remap"] = True
        inductor_meta["npu_kernel_type"] = str(_select_npu_kernel_type(self.features))
        inductor_meta["split_axis"] = split_axis
        inductor_meta["tiling_axis"] = tiling_axis
        inductor_meta["low_dims"] = [tiling_axis[-1]]
        inductor_meta["split_axis_dtype"] = torch.float32
        inductor_meta["dual_reduction"] = False
        inductor_meta["axis_names"] = axis_names
        return inductor_meta

    def inductor_meta_per_kernel(self):
        return self.add_npu_inductor_meta(super().inductor_meta_per_kernel())


class NPULinearTritonKernel(_NPUTritonKernelBase):
    """Planned NPU loops with community indexing and memory operations."""

    # Upstream block pointers cannot enforce the per-program bounds of NPU subtiles.
    allow_block_ptr = False
    overrides = NPUTritonKernelOverrides
    _helper_import = (
        "from torch_npu._inductor.runtime.triton_helpers import "
        "npu_adapted_upstream_helpers as triton_helpers"
    )

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        min_elem_per_thread=0,
        optimize_mask=True,
        fixed_config: FixedTritonConfig | None = None,
        allow_grouped_autotune: bool = True,
        coordinate_plan=None,
        planned_roots=None,
        **kwargs,
    ):
        # Set before construction selects split axes and builds grouped plans.
        self.allow_grouped_autotune = allow_grouped_autotune
        if coordinate_plan is None or planned_roots is None:
            raise CannotPlanReduction(
                "execution", "Linear kernel requires a coordinate plan and logical Roots"
            )
        self.coordinate_plan = coordinate_plan
        self._planned_roots = planned_roots
        self._planned_entry_symbols = ()
        self._reduction_mask_rows: tuple[str, ...] = ()
        self._reduction_index: CSEVariable | None = None
        self._reduction_finalizer: _ReductionFinalizer | None = None
        super().__init__(
            tiling=tiling,
            min_elem_per_thread=min_elem_per_thread,
            optimize_mask=optimize_mask,
            fixed_config=fixed_config,
            **kwargs,
        )
        self.cse = NPULinearTritonCSE(self.newvar_prefix, self.suffix)
        self.npu_kernel_type = _select_npu_kernel_type(self.features, coordinate_plan=coordinate_plan)
        self.node_schedule = self.features.node_schedule
        self.reduction_plans = MappingProxyType(
            ReductionAnalysis.plan_schedule(
                self.features, self.coordinate_plan, self.execution_plan,
                V.graph.sizevars, config.triton.codegen_upcast_to_fp32,
            ) if self.features.is_reduction() else {}
        )
        with self:
            self._bind_execution_entries()

    @property
    def _collecting_indexing(self):
        return self.loop_emitter.collecting

    def disable_reduction(self):
        if self._collecting_indexing:
            return super().disable_reduction()
        return self.loop_emitter.post_reduction(self)

    @staticmethod
    def _estimate_reduction_input_bytes(node_schedule, reduction_numel) -> sympy.Expr:
        """Estimate input-load pressure for persistent-reduction selection.

        Count each distinct external access as a full-R input in its source
        dtype. This coarse estimate does not model broadcasting, X tiles,
        dtype conversions, intermediates or value liveness. Actual peak UB
        usage depends on compiler scheduling and buffer reuse.
        """
        # Count distinct external accesses in the reduction loop. Buffers
        # produced by an earlier fused node can be reused without a load.
        reads = set()
        produced = set()
        for node in EnableReduction.filter(node_schedule):
            for dep in node.read_writes.reads:
                if (
                    isinstance(dep, MemoryDep)
                    and dep.name not in produced
                    and not V.graph.is_unspec_arg(dep.name)
                ):
                    reads.add(dep)
            produced.update(dep.name for dep in node.read_writes.writes)

        bytes_per_element = sum(V.graph.get_dtype(dep.name).itemsize for dep in reads)
        return reduction_numel * bytes_per_element

    def should_use_persistent_reduction(self) -> bool:
        return (
            self.features.is_reduction()
            and all(
                root.extent.is_Integer
                for root in self._planned_roots if root.role == "reduction"
            )
            and self.select_persistent_reduction(self.features)
            and not self._prefer_loop_for_indirect_outer_reduction()
        )

    def _prefer_loop_for_indirect_outer_reduction(self) -> bool:
        """Prefer an R loop for indirect outer reductions.

        Tiling R lets the autotuner trade reduction width for more independent
        rows or wider contiguous X loads within a single reduction pass.
        """
        roots = self._planned_roots
        if len(roots) < 3:
            return False

        *outer, x, r = roots
        sizevars = V.graph.sizevars
        if (
            x.role != "spatial"
            or r.role != "reduction"
            or not self.features.contains_op("indirect_indexing")
            or not sizevars.statically_known_geq(r.extent, 16)
        ):
            return False

        pass_nodes = _single_reduction_pass_nodes(self.features.node_schedule)
        if pass_nodes is None:
            return False

        reduction_nodes = [node for node in pass_nodes if node.is_reduction()]
        if not reduction_nodes:
            return False
        reduction_names = {node.get_name() for node in reduction_nodes}
        node_maps = {m.node_name: m for m in self.coordinate_plan.node_maps}
        for node in pass_nodes:
            if node.is_reduction():
                continue
            mapping = node_maps.get(node.get_name())
            reads_reduction = (
                not node.ancestors.isdisjoint(reduction_names)
                or any(dep.name in reduction_names for dep in node.read_writes.reads)
            )
            if (
                mapping is not None
                and len(mapping.new_iter_vars) + len(mapping.new_reduce_vars) == len(roots)
                and reads_reduction
            ):
                return False

        acc_bytes = 0
        for node in reduction_nodes:
            body = node._body
            if any(
                getattr(getattr(fn, "clone", None), "func", None) is LoopBody.bind_scan_shim
                for fn in body.submodules.values()
            ):
                return False
            if any(
                subblock.graph.find_nodes(op="call_method", target="reduction")
                for subblock in body.subblocks.values()
            ):
                return False
            ops_in_node = body.root_block.graph.find_nodes(op="call_method", target="reduction")
            if not ops_in_node:
                return False
            for op in ops_in_node:
                if op.args[3] not in ORDINARY_REDUCTION_KINDS:
                    return False
                acc_bytes = max(
                    acc_bytes,
                    reduction_acc_dtype(op.args[1]).itemsize,
                    reduction_acc_dtype(op.args[2]).itemsize,
                )

        outer_rows = sympy.prod(root.extent for root in outer)
        # Require room to batch rows and at least 128 bytes of accumulators along X.
        if (
            not sizevars.statically_known_geq(outer_rows, 16 * npu_config.num_vector_core)
            or not sizevars.statically_known_geq(x.extent * acc_bytes, 128)
        ):
            return False

        return SplitTiling.has_indirect_outer_reduction_accesses(
            self.coordinate_plan, roots, self.features, sizevars
        )

    @classmethod
    def select_persistent_reduction(cls, features) -> bool:
        """Choose traversal from the features before binding execution to Roots."""
        if not config.triton.persistent_reductions:
            return False
        reduction_numel = features.reduction_numel
        if npu_config.is_ascend950:
            threshold = {ReductionHint.INNER: 4096, ReductionHint.DEFAULT: 4096}.get(
                features.get_reduction_hint(), 64
            )
        else:
            threshold = {ReductionHint.INNER: 1024, ReductionHint.DEFAULT: 1024}.get(
                features.get_reduction_hint(), 64
            )
        # Many early loads over a large reduction can keep enough values live
        # to overflow UB. Use 256 KiB as an empirical input-pressure watermark,
        # not as the device's usable UB capacity. Keep the existing threshold
        # when exceeding the watermark cannot be proven statically.
        if (
            npu_config.is_ascend950
            and not V.graph.sizevars.statically_known_leq(reduction_numel, 1024)
            and V.graph.sizevars.statically_known_gt(
                cls._estimate_reduction_input_bytes(
                    features.node_schedule, reduction_numel
                ),
                256 * 1024,
            )
        ):
            threshold = min(threshold, 1024)

        if config.triton.multi_kernel:
            threshold *= 16
        return V.graph.sizevars.statically_known_leq(reduction_numel, threshold)

    def _get_grid_type(self) -> type[triton_heuristics.GridExpr]:
        return npu_triton_heuristics.GridNpu

    def _should_vectorize_welford_rows(self):
        if not (
            npu_config.enable_welford
            and self.persistent_reduction
            and all(
                root.extent.is_Integer
                for root in self._planned_roots if root.role == "reduction"
            )
        ):
            return False
        # Match the legacy selector's first reduction in schedule order.
        reduction = next(
            (
                node.node.data for node in self.features.scheduler_nodes()
                if isinstance(getattr(node.node, "data", None), ir.Reduction)
            ),
            None,
        )
        return getattr(reduction, "reduction_type", None) == "welford_reduce"

    def _prepare_execution_plan(self):
        self.execution_plan, self._logical_accesses = SplitTiling.execution_for_schedule(
            self.coordinate_plan, self._planned_roots,
            self.features, self.persistent_reduction,
            vectorize_welford_rows=self._should_vectorize_welford_rows(),
            allow_grouped_autotune=self.allow_grouped_autotune,
            shared_combo=self.is_combo_kernel and not self.per_subkernel_blocks,
            prefer_contiguous_rows=(
                self.features.is_reduction()
                and not self.is_native_matmul
                and not config.triton.use_tensor_descriptor
            ),
        )
        self.loop_emitter = LoopEmitter(self.execution_plan)

    def _bind_execution_entries(self):
        plan = self.execution_plan
        trees = (tree for tree in self.range_trees if tree.plan is not None)
        entries = {
            root.axis_id: tree.full_range()
            for root, tree in zip(plan.roots, trees, strict=True)
        }
        grid_roots = sorted(
            (root for root in plan.roots if root.grid_dim is not None),
            key=lambda root: root.grid_dim,
        )
        self.split_axis = [entries[r.axis_id] for r in grid_roots]
        ordered = [entries[axis] for axis in plan.ordered_root_ids]
        # Launch metadata and block arguments are indexed in logical Root order.
        self.tiling_axis = [entries[r.axis_id] for r in plan.roots if r.tensor_dim is not None]
        self._planned_entry_symbols = tuple(entry.symbol() for entry in entries.values())
        variables = tuple(root.index for root in self._planned_roots)
        substitutions = dict(zip(variables, self._planned_entry_symbols, strict=True))
        self.load_store_indexing = [
            expr.xreplace(substitutions) for expr in self._logical_accesses
        ]
        del self._logical_accesses
        self.low_dims = set(
            _low_axis_ids(
                self.load_store_indexing,
                tuple((i, e.symbol()) for i, e in enumerate(ordered)),
            )
        )
        if self.allow_grouped_autotune and npu_config.enable_symbolic_shape_group_autotune:
            SplitTiling(self).prepare_grouped_meta()

    def ordered_entries(self):
        by_root = {
            root.axis_id: self.range_tree_nodes[symbol]
            for root, symbol in zip(
                self.execution_plan.roots, self._planned_entry_symbols, strict=True
            )
        }
        return tuple(by_root[axis] for axis in self.execution_plan.ordered_root_ids)

    def _iter_schedule_nodes(self, node_schedule):
        """
        Iterate over real scheduled nodes, skipping reduction sentinels.
        """
        for node in node_schedule:
            if node not in (EnableReduction, DisableReduction):
                yield node

    def _mutation_alias_groups(self):
        groups = []
        mutated_buffers = OrderedSet()
        for node in self._iter_schedule_nodes(self.node_schedule):
            for output in node.get_outputs():
                mutations = OrderedSet(output.get_mutations())
                group = OrderedSet(
                    [output.get_name(), *output.get_aliases(), *mutations]
                )
                if len(group) > 1:
                    groups.append(group)
                if mutations:
                    mutated_buffers.update(group)

        for output_name, input_name in self.inplace_update_buffers.items():
            group = OrderedSet([output_name, input_name])
            groups.append(group)
            mutated_buffers.update(group)
        mutated_buffers.update(self.mutations)
        return groups, mutated_buffers

    @staticmethod
    def _expand_buffer_aliases(buffer_names, groups):
        expanded = OrderedSet(buffer_names)
        changed = True
        while changed:
            changed = False
            for group in groups:
                if expanded & group and group - expanded:
                    expanded.update(group)
                    changed = True
        return expanded

    def _full_static_welford_mutation_hazards(self) -> OrderedSet[str]:
        """Find mutated buffers whose values are used across the reduction."""
        reduction_buffers = OrderedSet()
        post_reduction_buffers = OrderedSet()
        welford_source_buffers = OrderedSet()
        welford_post_buffers = OrderedSet()
        alias_groups, mutated_buffers = self._mutation_alias_groups()
        inside_reduction = True
        seen_welford = False

        for node in self.node_schedule:
            if node is DisableReduction:
                inside_reduction = False
                continue
            if node is EnableReduction:
                inside_reduction = True
                continue

            used_buffers = node.used_buffer_names()
            input_buffers = OrderedSet(dep.name for dep in node.read_writes.reads)
            if inside_reduction:
                reduction_buffers.update(input_buffers)
            else:
                post_reduction_buffers.update(used_buffers)

            reduction = getattr(node.node, "data", None)
            if getattr(reduction, "reduction_type", None) in ("welford_reduce", "welford_combine"):
                welford_source_buffers.update(input_buffers)
                seen_welford = True
            elif seen_welford:
                welford_post_buffers.update(used_buffers)

        # Scheduler names may refer to either a logical output or the physical
        # input it aliases. Expand both sets to the same transitive alias closure.
        reduction_buffers = self._expand_buffer_aliases(reduction_buffers, alias_groups)
        post_reduction_buffers = self._expand_buffer_aliases(
            post_reduction_buffers, alias_groups
        )
        welford_source_buffers = self._expand_buffer_aliases(
            welford_source_buffers, alias_groups
        )
        welford_post_buffers = self._expand_buffer_aliases(
            welford_post_buffers, alias_groups
        )
        cross_reduction_buffers = (
            reduction_buffers & post_reduction_buffers
        ) | (welford_source_buffers & welford_post_buffers)
        mutated_buffers = self._expand_buffer_aliases(mutated_buffers, alias_groups)
        hazards = cross_reduction_buffers & mutated_buffers
        log.debug(
            "full-static Welford mutation analysis: reduction=%s, post=%s, "
            "welford_source=%s, welford_post=%s, cross=%s, mutated=%s, "
            "hazards=%s",
            sorted(reduction_buffers),
            sorted(post_reduction_buffers),
            sorted(welford_source_buffers),
            sorted(welford_post_buffers),
            sorted(cross_reduction_buffers),
            sorted(mutated_buffers),
            sorted(hazards),
        )
        return hazards

    def finalize_indexing(self, indices: Sequence[sympy.Expr]) -> None:
        super().finalize_indexing(indices)
        if (
            any(
                plan.coverage == "whole" and is_welford_reduction(plan.fact.kind)
                for plan in self.reduction_plans.values()
            )
            and self._full_static_welford_mutation_hazards()
        ):
            raise CannotPlanReduction("welford_whole_alias", "whole Welford crosses a mutation")
        # Exhaust validation even for pointwise kernels and disabled mask
        # elision. Only distinct writes feed the row-mask proof. The second
        # pass uses Root/Entry and community CSE directly.
        stores = {
            access.key: access
            for access in self._plan_accesses()
            if self.reduction_plans and access.key.kind in ("store", "store_reduction")
        }
        self._reduction_row_masks = self._plan_reduction_masks(stores.values())
        self.loop_emitter.begin_codegen()

    def _plan_accesses(self) -> Iterator[AccessPlan]:
        execution = self.execution_plan
        full_layout = execution.value_layout
        roots = execution.roots
        spatial, _ = self.coordinate_plan.kernel_ranges
        sizevars = V.graph.sizevars
        coordinate_maps = {
            mapping.node_name: mapping for mapping in self.coordinate_plan.node_maps
        }
        for node in self.features.scheduler_nodes():
            body = node._body
            mapping = coordinate_maps[node.get_name()]
            layout = dataclasses.replace(full_layout, region_id=mapping.region_id)
            bound_roots = roots
            if layout.phase == "main" and mapping.new_ranges == (spatial, ()):
                bound_roots = roots[:len(spatial)]
                kept = layout.result_projection
                layout = dataclasses.replace(
                    layout,
                    phase="post",
                    axes=tuple(layout.axes[i] for i in kept),
                    shape=tuple(layout.shape[i] for i in kept),
                    result_projection=tuple(range(len(kept))),
                )
            bindings = dict(zip(body.var_ranges, (root.axis_id for root in bound_roots)))
            facts = IndexAnalysis.collect_access_facts(
                body, node.get_name(), layout.region_id, sizevars, V.graph.get_dtype
            )
            if not facts:
                continue
            analysis = IndexAnalysis(body.var_ranges, bindings, roots, layout, sizevars)
            for fact in facts:
                key = fact.key
                if (
                    key.mode not in (None, "atomic_add")
                    or (key.masks and key.kind != "load" and key.mode != "atomic_add")
                ):
                    raise CannotPlanAccess("access_mode", f"unsupported {key.kind} of {key.buffer}")
                yield analysis.plan_bound_access(fact)

    def _single_lane_indexing(
        self, name: str, index: sympy.Expr
    ) -> IndexingOptions | None:
        """Select unmasked constant pointers that only need singleton dimensions."""
        if (
            not isinstance(index, sympy.Integer)
            or self._load_mask is not None
            or self._load_other is not None
            or should_unwrap_unspec_arg(name)
        ):
            return None

        # A 1D kernel needs a dense block, which a one-element reshape cannot supply.
        rank = self.triton_tensor_ndim()
        if rank < 2:
            return None

        # Fixed and combo kernels can add a spatial mask even for a constant.
        indexing = self.indexing(index, block_ptr=True)
        if (
            isinstance(indexing, IndexingOptions)
            and not indexing.has_mask()
            and indexing.expand_str is not None
            and tuple(indexing.expand_shape or ()) == (1,) * rank
        ):
            return indexing
        return None

    def load(self, name: str, index: sympy.Expr) -> TritonCSEVariable:
        indexing = self._single_lane_indexing(name, index)
        if indexing is None:
            return super().load(name, index)

        pointer = self.args.input(name)
        if index != 0:
            pointer = f"{pointer} + ({index})"
        line = f"tl.load({pointer} + tl.arange(0, 1))"

        # Match the pointer-load conversions in TritonKernel.load.
        dtype = V.graph.get_dtype(name)
        if dtype in (torch.float16, torch.bfloat16) and config.triton.codegen_upcast_to_fp32:
            line += ".to(tl.float32)"
            dtype = torch.float32
        elif dtype == torch.bool:
            line += ".to(tl.int1)"

        buffer = self.get_load_buffer(indexing)
        lane = self.cse.generate(buffer, line, dtype=dtype, shape=(1,))
        if lane.use_count == 1:
            self._load_counts[name] += 1
        result = self.cse.generate(
            buffer,
            f"tl.reshape({lane}, {indexing.expand_str})",
            dtype=dtype,
            shape=indexing.expand_shape,
        )
        # The reshape's CSE key contains the lane name. Keep both when hoisted.
        if not self.inside_reduction or buffer is self.body:
            self.outside_loop_vars.update((lane, result))
        return result

    def scan(
        self,
        dtypes: tuple[torch.dtype, ...],
        combine_fn: Callable[
            [tuple[CSEVariable, ...], tuple[CSEVariable, ...]], tuple[CSEVariable, ...]
        ],
        values: tuple[CSEVariable, ...],
    ) -> tuple[CSEVariable, ...]:
        assert self.inside_reduction  # noqa: S101
        plan = self.reduction_plans[self.current_node.get_name()]
        if (
            plan.algorithm != "ordered_associative_scan"
            or plan.fact.dtypes != tuple(map(str, dtypes))
            or len(values) != len(plan.output_components)
        ):
            raise ValueError("emitted scan differs from its captured fact")
        looped = plan.coverage == "loop"

        # Keep tail masks for the axes bound by the execution plan.
        masks = OrderedSet(tree.mask_name() for tree in self.active_range_trees())
        self.filter_masks(masks)
        masks = sorted(masks)
        assert not self._load_mask, "ops.scan not supported inside ops.masked"  # noqa: S101

        broadcasted_values: list[CSEVariable] = []
        accumulators: list[CSEVariable] = []

        dtypes = tuple(getattr(torch, d.removeprefix("torch.")) for d in plan.accumulation_dtypes)
        cse_compute = functools.partial(self.cse.generate, self.compute)
        combine_helper_fn = self._lift_helper(combine_fn, values, dtypes)

        (r_axis,) = plan.layout.reduction_roots
        dim = plan.layout.reduction_dim
        scan_axis_sym = self._value_axis_symbols((r_axis,))[r_axis]
        scan_axis_name = self.range_tree_nodes[scan_axis_sym].name
        dense_shape = tuple(self.dense_size_list())
        dense_ndim = len(dense_shape)
        rbase_sym = f"base_{scan_axis_name}"
        rblock_sym = f"{scan_axis_name.upper()}BLOCK_SUB"
        roffset_expr = f"(loop_{scan_axis_name} * {rblock_sym})"
        reshape_sizes = ["1"] * dense_ndim
        reshape_sizes[dim] = rblock_sym
        rbase_broadcast = (
            f"tl.broadcast_to({rbase_sym}.reshape({', '.join(reshape_sizes)}), {self.dense_size_str()})"
            if dense_ndim > 1
            else rbase_sym
        )
        if looped:
            carry_lane = f"(tl.minimum({rblock_sym}, {scan_axis_name}_numel - ({roffset_expr})) - 1)"

        for value, dtype in zip(values, dtypes):
            value_dtype = self.cse.generate(
                self.compute,
                f"{value}.to({triton_compute_type(dtype)})",
                dtype=dtype,
                shape=value.shape,
            )
            value = self.cse.generate(
                self.compute,
                f"tl.broadcast_to({value_dtype}, {self.dense_size_str()})",
                dtype=dtype,
                shape=dense_shape,
            )
            broadcasted_values.append(value)

            acc_type = triton_acc_type(dtype)

            if looped:
                reduced_size = self.dense_size_list()
                reduced_size[dim] = "1"
                accumulator = self.cse.newvar(dtype=dtype, shape=reduced_size)
                reduced_size = f"[{', '.join(reduced_size)}]"


                default = "float('nan')" if dtype.is_floating_point else "-1"
                self.body.writeline(
                    f"{accumulator} = tl.full({reduced_size}, {default}, {acc_type})"
                )
                accumulators.append(accumulator)

        def csv(vs):
            return " ".join(f"{v}," for v in vs)

        def cse_multiple(line, in_values, in_masks, in_dtypes):
            n = len(in_values)
            cache_keys = [f"{line}, {i}, {in_masks}" for i in range(n)]
            if all(self.cse.contains(cache_key) for cache_key in cache_keys):
                return [self.cse.get(cache_key) for cache_key in cache_keys]
            result_vars = [
                self.cse.newvar(dtype=dtype, shape=value.shape)
                for (dtype, value) in zip(in_dtypes, in_values)
            ]
            self.compute.writeline(f"{csv(result_vars)} = {line}")
            for result_var, cache_key in zip(result_vars, cache_keys):
                if in_masks:
                    result_var.mask_vars = in_masks  # type: ignore[attr-defined]
                self.cse.put(cache_key, result_var)
            return tuple(result_vars)

        partial_scan_vars = cse_multiple(
            f"tl.associative_scan(({csv(broadcasted_values)}), {dim}, {combine_helper_fn})",
            broadcasted_values,
            masks,
            dtypes,
        )

        if looped:
            carry_shape = tuple(1 if i == dim else size for i, size in enumerate(dense_shape))
            partial_reduce_vars = [
                cse_compute(
                    f"triton_helpers.select_one(({var}), ({rbase_broadcast}) == {carry_lane}, dim={dim}, keep_dims=True)",
                    dtype=upcast_compute_type(var.dtype),
                    shape=carry_shape,
                )
                for var in partial_scan_vars
            ]
            accs_next = combine_fn(tuple(accumulators), tuple(partial_reduce_vars))
            full_scan_vars = combine_fn(tuple(accumulators), partial_scan_vars)
            result_vars = [
                cse_compute(
                    f"tl.where(({roffset_expr}) > 0, {full_scan}, {partial_scan})",
                    dtype=partial_scan.dtype,
                    shape=dense_shape,
                )
                for full_scan, partial_scan in zip(full_scan_vars, partial_scan_vars)
            ]
            for acc_next, accumulator, partial_reduce in zip(
                accs_next, accumulators, partial_reduce_vars
            ):
                self.compute.writeline(
                    f"{accumulator} = tl.where(({roffset_expr}) > 0, {acc_next}, {partial_reduce})"
                )
        else:
            result_vars = partial_scan_vars

        for result_var in result_vars:
            assert isinstance(result_var, TritonCSEVariable)  # noqa: S101
            result_var.mask_vars = OrderedSet(masks)

        return tuple(result_vars)

    def codegen_range_tree(self):
        """Defer the constructor's eager headers until Entry binding.

        TritonKernel.__init__ calls this before _bind_execution_entries().
        A program can span several spatial tiles, each bounded by both its
        program end and numel. LoopEmitter.finish emits those coordinates
        around the tile. flush emits R coordinates and calls the community
        codegen_reduction_indices inside each active reduction scope.
        """

    def initialize_range_tree(self, pid_cache):
        # SIMDKernel.construct_range_trees fixes the x/y/z grid and puts
        # reduction dimensions last. The plan assigns grid and tensor axes
        # independently, including scalar spatial loops and non-last R.
        self._prepare_execution_plan()
        # The full-reduction X and pointwise R placeholders have no execution Root.
        roots_by_prefix = {root.prefix: root for root in self.execution_plan.roots}
        for i, (prefix, extent) in enumerate(self.numels.items()):
            root = roots_by_prefix.get(prefix)
            tensor_dim = root.tensor_dim if root is not None else None
            grid_dim = root.grid_dim if root is not None else None
            is_loop = root is not None and root.role == "reduction" and root.traversal == "loop"
            self.range_trees.append(
                NPUIterationRangesRoot(
                    f"{prefix}index",
                    extent,
                    prefix,
                    i if grid_dim is None else grid_dim,
                    self,
                    pid_cache=pid_cache,
                    is_loop=is_loop,
                    tensor_dim=tensor_dim,
                    grid_dim=grid_dim,
                    has_zdim=False,
                )
            )
            self.range_trees[-1].plan = root

    def codegen_reduction_numels(self, buffer) -> None:
        # Defer the constructor call until codegen_static_numels has declared
        # the Entry-based numel aliases and whole-tile BLOCK_SUB constants.
        if self._planned_entry_symbols and self.features.is_reduction():
            super().codegen_reduction_numels(buffer)

    def get_axis_dtype(self, axis):
        if axis is None or axis.symbol() not in self._planned_entry_symbols:
            return None
        # split_and_set_ranges binds each installed body's loop variables to a
        # prefix of the planned entries. Post-reduction bodies omit the tail.
        position = self._planned_entry_symbols.index(axis.symbol())
        return get_axis_dtype(self.features.scheduler_nodes(), position)

    def _kernel_cost_meta(self) -> dict[str, Any]:
        metadata = {}
        if config.benchmark_kernel or config.profile_bandwidth or config.benchmark_combo_kernel:
            metadata["kernel_num_gb"] = self.estimate_kernel_num_bytes() / 1e9
        if config.benchmark_kernel or config.benchmark_combo_kernel:
            flops = self.estimate_flops()
            if flops is not None:
                metadata["kernel_flop"] = flops
        return metadata

    def create_inductor_meta(self):
        # Adapted from TritonKernel.codegen_kernel. Upstream collects buffer
        # mutations and ZERO_ON_CALL workspaces inline.
        # Linear kernels share buffer mutations with combo members. Grouped benchmarks
        # carry workspace zero_mode separately in their argument specs.
        mutated_args = set()  # noqa: set_linter
        for mutation in self.mutations:
            if mutation in self.args.input_buffers:
                mutated_args.add(self.args.input_buffers[mutation])
            if (
                mutation in self.args.inplace_buffers
                and mutation not in V.graph.removed_buffers
                and mutation not in self.removed_buffers
            ):
                mutated_args.add(self.args.inplace_buffers[mutation].inner_name)
            if mutation in self.args.output_buffers:
                mutated_args.add(self.args.output_buffers[mutation])
        mutated_args = sorted(mutated_args)
        entries = self.ordered_entries()
        positions = {entry: pos for pos, entry in enumerate(entries)}
        tiling_axis = [positions[entry] for entry in self.tiling_axis]
        no_loop_axis = [
            positions[entry] for entry in self.tiling_axis
            if entry.root.plan.traversal == "whole" and not entry.is_reduction
        ]
        split_axis = [positions[entry] for entry in self.split_axis]
        axis_names = [x.name for x in entries]
        axis_static_values = []
        for axis in entries:
            length = axis.length
            if isinstance(length, (int, sympy.Integer)):
                axis_static_values.append((axis.name, int(length)))
        split_axis_dtype = (
            self.get_axis_dtype(self.split_axis[0]) if self.split_axis else None
        )
        grid_symbols = tuple(
            symbol for _, symbol in sorted(
                (root.grid_dim, symbol)
                for root, symbol in zip(
                    self.execution_plan.roots, self._planned_entry_symbols, strict=True
                )
                if root.grid_dim is not None
            )
        )
        axis_positions = {axis.symbol(): i for i, axis in enumerate(entries)}
        runtime_grid_axes = tuple(
            (f"{str(symbol).upper()}BLOCK", axis_positions[symbol])
            for symbol in grid_symbols
        )
        runtime_block_arg_names = tuple(name for name, _ in runtime_grid_axes)

        inductor_meta = {
            "grid_type": self._get_grid_type().__name__,
            "autotune_hints": set(self.autotune_hints),  # noqa: set_linter
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": mutated_args,
            # Due to breaking change of triton 3.0, the original invocation is broken
            "backend_hash": torch.utils._triton.triton_hash_with_backend(),
            "split_axis": split_axis,
            "tiling_axis": tiling_axis,
            "no_loop_axis": no_loop_axis,
            "axis_names": axis_names,
            "axis_static_values": tuple(axis_static_values),
            "low_dims": self.low_dims,
            "num_load": getattr(self, "num_load", 0),
            "num_store": getattr(self, "num_store", 0),
            "num_reduction": getattr(self, "num_reduction", 0),
            "atomic_add_found": getattr(self, "atomic_add_found", False),
            "numof_reduction_axis": self.numof_reduction_axis(),
            "split_axis_dtype": split_axis_dtype,
            "dual_reduction": self.numof_reduction_axis() > 1,
            "npu_kernel_type": str(self.npu_kernel_type),
            "traced_graph_hash": "TRACED_GRAPH_HASH",
            "traced_graph_dir": "TRACED_GRAPH_DIR",
            "are_deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "runtime_block_arg_names": runtime_block_arg_names,
            "runtime_grid_axes": runtime_grid_axes,
            **TritonKernel.inductor_meta_common(),
        }
        grouped_meta = getattr(self, "grouped_autotune_meta", None)
        if grouped_meta is not None:
            inductor_meta.update(
                {
                    "group_enabled": bool(grouped_meta.enabled),
                    "group_template": grouped_meta.template,
                    "group_workload": grouped_meta.workload,
                    "primary_group_axis": grouped_meta.primary_group_axis,
                    "static_split_axes": grouped_meta.static_split_axes,
                    "secondary_runtime_symbolic_axes": grouped_meta.secondary_runtime_symbolic_axes,
                    "group_features": tuple(
                        dataclasses.asdict(spec) for spec in grouped_meta.group_features
                    ),
                    "axis_shape_multiples": self._grouped_axis_shape_multiples(),
                    "runtime_block_arg_names": grouped_meta.runtime_block_arg_names,
                }
            )
        else:
            inductor_meta.update(
                {
                    "group_enabled": False,
                    "group_template": None,
                    "group_workload": None,
                    "primary_group_axis": None,
                    "static_split_axes": (),
                    "secondary_runtime_symbolic_axes": (),
                    "group_features": (),
                }
            )
        return inductor_meta

    # numels sent to autotune configs
    def get_size_hints(self):
        size_hints = {}
        for node in self.ordered_entries():
            numel_expr = node.length
            try:
                raw_hint = V.graph.sizevars.shape_env.optimization_hint(numel_expr)
                hint_val = int(raw_hint)
            except Exception:
                hint_val = 4096

            # A symbolic extent can be hinted as zero. Autotuning uses the
            # hint as a block divisor, while launch uses the actual extent.
            size_hints[node.name] = max(1, hint_val)
        return size_hints

    def add_numel_to_call_args(self, name, call_args, arg_types):
        # Adapted from TritonKernel.add_numel_to_call_args. Match gen_numel_args
        # in launch order, using Entry lengths and the NPU wrapper's symbol
        # names for compound extents. Placeholder axes have no arguments.
        for node in self.ordered_entries():
            numel_expr = node.length
            if isinstance(numel_expr, (sympy.Integer, sympy.Symbol)):
                expr = numel_expr
            else:
                expr = V.graph.wrapper_code.generate_node_numel_expr(
                    name, node, numel_expr
                )
            call_args.append(expr)
            arg_types.append(type(expr))

    def gen_numel_args(self, signature, triton_meta, triton_meta_signature, argdefs):
        for node in self.ordered_entries():
            arg_name = f"{node.name}_numel"
            sizearg = SizeArg(arg_name, node.length)
            signature.append(sizearg)
            triton_meta_signature[arg_name] = signature_of(
                sizearg, size_dtype=self.index_dtype
            )
            argdefs.append(ArgName(arg_name))

    # BLOCK and SUB_BLOCK definitions
    def add_autotune_args(self, argdefs, signature, triton_meta_signature):
        for axis in self.split_axis:
            arg_name = f"{axis.name.upper()}BLOCK"
            sizearg = SizeArg(arg_name, axis.length)
            signature.append(sizearg)
            triton_meta_signature[arg_name] = signature_of(
                sizearg, size_dtype=self.index_dtype
            )
            argdefs.append(ArgName(arg_name))

        for name in self.autotune_tile_args():
            argdefs.append(ArgName(name, is_constexpr=True))

    def autotune_tile_args(self):
        # Whole tiles are defined by codegen_static_numels for each member.
        return tuple(
            f"{axis.name.upper()}BLOCK_SUB" for axis in self.tiling_axis
            if axis.root.plan.traversal != "whole"
            or not isinstance(V.graph.sizevars.simplify(axis.length), (sympy.Integer, int))
        )

    def _disable_grouped_autotune(self, inductor_meta, reason: str):
        log.debug(
            "Disable grouped autotune for %s: %s",
            inductor_meta.get("kernel_name"),
            reason,
        )
        inductor_meta["group_enabled"] = False
        inductor_meta["group_template"] = None
        inductor_meta["group_workload"] = None
        inductor_meta["primary_group_axis"] = None
        inductor_meta["static_split_axes"] = ()
        inductor_meta["secondary_runtime_symbolic_axes"] = ()
        inductor_meta["group_features"] = ()
        inductor_meta["axis_shape_multiples"] = ()

    def _disable_grouped_autotune_if_unsupported(self, inductor_meta):
        if not inductor_meta.get("group_enabled", False):
            return
        try:
            build_group_representatives(
                inductor_meta.get("group_features", ()),
                inductor_meta.get("axis_names", ()),
                inductor_meta.get("axis_static_values", ()),
                inductor_meta.get("axis_shape_multiples", ()),
            )
        except UnsupportedGroupedPlan as exc:
            self._disable_grouped_autotune(inductor_meta, str(exc))

    def _disable_grouped_autotune_if_benchmark_too_large(
        self,
        inductor_meta,
        device,
    ):
        if not inductor_meta.get("group_enabled", False):
            return

        try:
            representatives = build_group_representatives(
                inductor_meta.get("group_features", ()),
                inductor_meta.get("axis_names", ()),
                inductor_meta.get("axis_static_values", ()),
                inductor_meta.get("axis_shape_multiples", ()),
            )
            footprint = estimate_grouped_benchmark_footprint(
                representatives,
                inductor_meta.get("ordered_arg_specs", ()),
                inductor_meta.get("mutated_arg_names", ()),
            )
            total_memory = int(
                torch.npu.get_device_properties(device).total_memory
            )
            if total_memory <= 0:
                raise UnsupportedGroupedPlan(
                    f"invalid NPU total memory: {total_memory}"
                )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            self._disable_grouped_autotune(
                inductor_meta,
                f"grouped benchmark footprint is not bounded: {exc}",
            )
            return

        ratio = npu_config.symbolic_group_max_benchmark_memory_ratio
        budget_bytes = int(total_memory * ratio)
        if footprint.total_bytes <= budget_bytes:
            return

        dominant = footprint.dominant_arg
        dominant_text = "none"
        if dominant is not None:
            dominant_text = (
                f"group_id={dominant.group_id} arg={dominant.name} "
                f"kind={dominant.kind} size={dominant.size} "
                f"stride={dominant.stride} dtype={dominant.dtype} "
                f"bytes={dominant.num_bytes}"
            )
        self._disable_grouped_autotune(
            inductor_meta,
            "grouped benchmark footprint exceeds budget: "
            f"estimated_bytes={footprint.total_bytes} "
            f"budget_bytes={budget_bytes} ratio={ratio} "
            f"largest_group_id={footprint.largest_group_id} "
            f"dominant=({dominant_text})",
        )

    def _has_dynamic_shape_axis(self):
        for axis in self.ordered_entries():
            length = V.graph.sizevars.simplify(axis.length)
            if not isinstance(length, (int, sympy.Integer)):
                return True
        return False

    def _record_legacy_auto_blockify_for_grouped_fallback(self, inductor_meta):
        """Record an auto-blockify request for older Triton-Ascend versions."""
        if not npu_config.enable_symbolic_shape_group_autotune:
            return
        if inductor_meta.get("group_enabled", False):
            return
        if not self._has_dynamic_shape_axis():
            return
        inductor_meta["enable_auto_blockify"] = True

    def _same_grouped_benchmark_expr(self, left, right) -> bool:
        return V.graph.sizevars.simplify(left - right) == 0

    def _grouped_axis_shape_multiples(self):
        multiples = []
        for axis in self.ordered_entries():
            extent = sympy.sympify(V.graph.sizevars.simplify(axis.length))
            factor, shape = extent.as_coeff_Mul()
            if shape.is_Symbol and factor.is_Integer and factor > 1:
                multiples.append((axis.name, int(factor)))
        return tuple(multiples)

    def _grouped_benchmark_affine_symbol_spec(self, symbol):
        """Recover a symbol that owns no axis from an axis that is affine in it.

        A tensor can be sized by a symbol no axis carries: x[1:] - x[:-1] leaves a
        single reduction axis spanning s2 - 1 while the input itself is s2 long, so
        no axis length equals s2. The axis still pins the symbol down, so encode it
        as that axis plus the offset between them.

        A planned axis can also recover a symbol from a positive integer
        multiple. Group representatives for that axis use the same multiple.
        """
        axis_multiples = dict(self._grouped_axis_shape_multiples())
        for node in self.ordered_entries():
            length = V.graph.sizevars.simplify(node.length)
            if not isinstance(length, sympy.Expr):
                continue
            if symbol not in length.free_symbols:
                continue
            try:
                poly = sympy.Poly(length, symbol)
            except (sympy.PolynomialError, TypeError, ValueError):
                continue
            if poly.degree() != 1:
                continue
            coefficient = poly.coeff_monomial(symbol)
            offset = poly.coeff_monomial(1)
            if offset == 0 and coefficient == axis_multiples.get(node.name):
                return {
                    "floordiv": (
                        {"axis_name": node.name},
                        {"const": int(coefficient)},
                    )
                }
            if coefficient != 1 or not offset.is_Integer:
                continue
            if offset == 0:
                return {"axis_name": node.name}
            return {
                "add": (
                    {"axis_name": node.name},
                    {"const": -int(offset)},
                )
            }
        return None

    def _grouped_benchmark_expr_spec(
        self, expr, runtime_arg_name_to_index=None, context=None
    ):
        runtime_arg_name_to_index = runtime_arg_name_to_index or {}
        expr = V.graph.sizevars.simplify(expr)
        for node in self.ordered_entries():
            if self._same_grouped_benchmark_expr(expr, node.length):
                return {"axis_name": node.name}
        if isinstance(expr, (int, sympy.Integer)):
            return {"const": int(expr)}
        if isinstance(expr, sympy.Symbol):
            symbol_name = str(expr)
            for node in self.ordered_entries():
                if symbol_name in (node.name, f"{node.name}_numel"):
                    return {"axis_name": node.name}
            if symbol_name in runtime_arg_name_to_index:
                return {"runtime_arg_index": runtime_arg_name_to_index[symbol_name]}
            affine_spec = self._grouped_benchmark_affine_symbol_spec(expr)
            if affine_spec is not None:
                return affine_spec
        if isinstance(expr, sympy.Mul):
            return {
                "mul": tuple(
                    self._grouped_benchmark_expr_spec(
                        arg, runtime_arg_name_to_index, context
                    )
                    for arg in expr.args
                )
            }
        if isinstance(expr, sympy.Add):
            return {
                "add": tuple(
                    self._grouped_benchmark_expr_spec(
                        arg, runtime_arg_name_to_index, context
                    )
                    for arg in expr.args
                )
            }
        if isinstance(expr, FloorDiv):
            return {
                "floordiv": tuple(
                    self._grouped_benchmark_expr_spec(
                        arg, runtime_arg_name_to_index, context
                    )
                    for arg in expr.args
                )
            }
        raise RuntimeError(
            f"grouped benchmark arg expr is not supported by V1: {expr}"
        )

    def _grouped_benchmark_tensor_spec(
        self,
        arg_name: str,
        source: str,
        size,
        stride,
        device,
        dtype,
        runtime_arg_name_to_index=None,
    ):
        return {
            "kind": "tensor",
            "source": source,
            "name": arg_name,
                    "dtype": str(dtype),
                    "device": str(device),
                    "size_exprs": tuple(
                        self._grouped_benchmark_expr_spec(
                            expr,
                            runtime_arg_name_to_index,
                            context=f"tensor:{arg_name}:size[{idx}]",
                        )
                        for idx, expr in enumerate(size)
                    ),
            "stride_exprs": tuple(
                        self._grouped_benchmark_expr_spec(
                            expr,
                            runtime_arg_name_to_index,
                            context=f"tensor:{arg_name}:stride[{idx}]",
                        )
                        for idx, expr in enumerate(stride)
                    ),
        }

    def build_grouped_benchmark_arg_specs(self, argdefs, signature):
        ordered_arg_specs = []
        tensor_arg_specs = []
        size_arg_specs = []
        workspace_arg_specs = []
        runtime_arg_name_to_index = {
            arg.name: idx for idx, arg in enumerate(argdefs)
        }

        for arg_index, (arg_name, arg_sig) in enumerate(
            zip((arg.name for arg in argdefs), signature)
        ):
            if isinstance(arg_sig, TensorArg):
                buf = V.graph.try_get_buffer(arg_sig.buffer)
                if buf is not None:
                    spec = self._grouped_benchmark_tensor_spec(
                        arg_name,
                        "buffer",
                        buf.get_size(),
                        buf.get_stride(),
                        buf.get_device(),
                        buf.get_dtype(),
                        runtime_arg_name_to_index,
                    )
                elif arg_sig.buffer in V.graph.constants:
                    const_tensor = V.graph.constants[arg_sig.buffer]
                    spec = self._grouped_benchmark_tensor_spec(
                        arg_name,
                        "constant",
                        const_tensor.size(),
                        const_tensor.stride(),
                        const_tensor.device,
                        const_tensor.dtype,
                        runtime_arg_name_to_index,
                    )
                else:
                    raise RuntimeError(
                        f"grouped benchmark tensor arg {arg_name} is missing buffer metadata"
                    )
                ordered_arg_specs.append(spec)
                tensor_arg_specs.append(spec)
                continue

            if isinstance(arg_sig, SizeArg):
                expr_spec = self._grouped_benchmark_expr_spec(
                    arg_sig.expr,
                    runtime_arg_name_to_index,
                    context=f"size:{arg_name}",
                )
                if expr_spec == {"runtime_arg_index": arg_index}:
                    spec = {
                        "kind": "size",
                        "source": "runtime_arg",
                        "name": arg_name,
                        "index": arg_index,
                    }
                else:
                    spec = {
                        "kind": "size",
                        "source": "axis_expr",
                        "name": arg_name,
                        "expr": expr_spec,
                    }
                ordered_arg_specs.append(spec)
                size_arg_specs.append(spec)
                continue

            if isinstance(arg_sig, WorkspaceArg):
                spec = {
                    "kind": "workspace",
                    "source": "workspace",
                    "name": arg_name,
                    "count_expr": self._grouped_benchmark_expr_spec(
                        arg_sig.count,
                        runtime_arg_name_to_index,
                        context=f"workspace:{arg_name}:count",
                    ),
                    "dtype": str(arg_sig.dtype),
                    "device": str(arg_sig.device),
                    "zero_mode": arg_sig.zero_mode.name,
                }
                ordered_arg_specs.append(spec)
                workspace_arg_specs.append(spec)

        return {
            "ordered_arg_specs": tuple(ordered_arg_specs),
            "tensor_arg_specs": tuple(tensor_arg_specs),
            "size_arg_specs": tuple(size_arg_specs),
            "workspace_arg_specs": tuple(workspace_arg_specs),
        }

    def _get_heuristic(self):
        # Adapted from TritonKernel._get_heuristic. Linear kernels have three launch
        # modes, all taking size_hints. Even a fixed tile used to prove a
        # mask constant must avoid the upstream fixed_config(config=...) ABI.
        if self.persistent_reduction:
            if not self.inside_reduction:
                raise RuntimeError("assert self.inside_reduction to be true")
            return "persistent_reduction"
        elif self.inside_reduction:
            return "reduction"
        return "pointwise"

    def codegen_kernel(self, name=None):
        """Adapted from TritonKernel.codegen_kernel.

        Upstream assembles the signature and decorator inline around one
        constexpr BLOCK per Root. Finish planned loops before reading args,
        specialize the original signature, then append Entry numels, runtime
        program BLOCKs and constexpr BLOCK_SUB tiles. Grouped benchmarks need
        the numels before tile args. NPU supplies its own runtime imports.
        """

        self.codegen_body()

        code = IndentedBuffer()
        size_hints = self.get_size_hints()
        heuristics = self._get_heuristic()
        if name is None:
            code.splice(self.gen_common_triton_imports())

            if config.benchmark_kernel:
                code.splice(self.imports_for_benchmark_kernel())

        argdefs, _, signature, _ = self.args.python_argdefs()

        for i, arg in enumerate(signature):
            if isinstance(arg, SizeArg):
                symbol = cast(sympy.Symbol, arg.expr)
                if symbol in V.graph.sizevars.inv_precomputed_replacements:
                    signature[i] = SizeArg(
                        arg.name, V.graph.sizevars.inv_precomputed_replacements[symbol]
                    )

        triton_meta_signature = signature_to_meta(
            signature, size_dtype=self.index_dtype, argdefs=argdefs
        )

        triton_meta = {
            "signature": triton_meta_signature,
            "device": DeviceProperties.create(V.graph.get_current_device_or_throw()),
            "constants": {},
            **TritonKernel.triton_meta_common(),
            # special config for NPU, specify compile target
            "mix_mode": "aiv",
        }

        inductor_meta = self.create_inductor_meta()
        # Keep constants consistent with the specialized signature during TTIR checks.
        for arg_num in equal_1_arg_indices(signature):
            triton_meta["constants"][signature[arg_num].name] = 1
        self._disable_grouped_autotune_if_unsupported(inductor_meta)
        inductor_meta.update(self._kernel_cost_meta())

        self.gen_numel_args(signature, triton_meta, triton_meta_signature, argdefs)

        triton_meta["configs"] = [config_of(signature)]

        if inductor_meta.get("group_enabled", False):
            try:
                inductor_meta.update(
                    self.build_grouped_benchmark_arg_specs(argdefs, signature)
                )
                inductor_meta.setdefault("extra_launcher_arg_specs", ())
                self._disable_grouped_autotune_if_benchmark_too_large(
                    inductor_meta,
                    V.graph.get_current_device_or_throw(),
                )
            except RuntimeError as exc:
                self._disable_grouped_autotune(inductor_meta, str(exc))

        self._record_legacy_auto_blockify_for_grouped_fallback(inductor_meta)

        # add in tiling args
        self.add_autotune_args(argdefs, signature, triton_meta_signature)
        declarations = tuple(arg.full_name() for arg in argdefs)
        aliases = tuple(self.args.aliases())
        self.triton_meta = triton_meta
        self.inductor_meta = inductor_meta

        for helper in self.helper_functions:
            code.writeline("")
            code.splice(helper)

        if self.inside_reduction:
            reduction_hint = self.features.get_reduction_hint()
            heuristics_line = f"""
                @triton_heuristics.{heuristics}(
                    size_hints={size_hints},
                    reduction_hint={reduction_hint},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        else:
            hint = select_tile_hint(size_hints, signature)
            tile_hint = f"tile_hint=TileHint.{hint.name}," if hint is not None else ""
            heuristics_line = f"""
                @triton_heuristics.{heuristics}(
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
            f"def {name or str(Placeholder.KERNEL_NAME)}({', '.join(declarations)}):"
        )
        with code.indent():
            self.codegen_static_numels(code)
            for old, new in aliases:
                code.writeline(f"{old} = {new}")
            code.splice(self.body)

        if config.benchmark_kernel:
            code.splice(self.codegen_kernel_benchmark(inductor_meta.get("kernel_num_gb")))

        return code.getvalue()

    def codegen_static_numels(self, code):
        for root, symbol in zip(self.execution_plan.roots, self._planned_entry_symbols, strict=True):
            if root.role != "reduction" or self.inside_reduction:
                extent = V.graph.sizevars.simplify(root.extent)
                if isinstance(extent, (sympy.Integer, int)):
                    code.writeline(f"{symbol}_numel = {int(extent)}")
            code.writeline(f"{root.prefix}numel = {symbol}_numel")
            if root.traversal == "whole":
                code.writeline(f"{str(symbol).upper()}BLOCK_SUB: tl.constexpr = {root.vector_block}")
        self.codegen_reduction_numels(code)

    def codegen_body(self):
        cast = ".to(tl.int64)" if self.index_dtype == "tl.int64" and npu_config.is_ascend950 else ""
        self.loop_emitter.finish(self, index_cast=cast)

    def is_unified_simt_kernel(self):
        return (
            self.npu_kernel_type == NPUKernelType.SIMT_ONLY
            or self.npu_kernel_type == NPUKernelType.SIMD_SIMT_MIX
        )

    def _has_constant_mask(self, tree):
        # Adapted from TritonKernel._has_constant_mask. Upstream uses a
        # power-of-two block bound. An NPU program can span several BLOCK_SUB
        # tiles, so both the axis extent and any program BLOCK must be exact
        # multiples of BLOCK_SUB. Otherwise a tile can cross the program
        # boundary even when every lane is within the axis extent.
        root = tree.plan
        if root is None or root.tensor_dim is None:
            # The X and R placeholders have no lanes. Scalar loops enforce
            # their own bounds in LoopEmitter.
            return True
        if not self.optimize_mask:
            return False
        vector = root.vector_block
        program = root.program_block
        if self.fixed_config is not None:
            if root.traversal != "whole":
                vector = self.fixed_config.config.get(tree.block_size_str(), vector)
            if program is not None:
                program = self.fixed_config.config.get(
                    f"{tree.var_list[0].name.upper()}BLOCK", program
                )
        sizevars = V.graph.sizevars
        return sizevars.statically_known_multiple_of(root.extent, vector) and (
            program is None or sizevars.statically_known_multiple_of(program, vector)
        )

    def filter_masks(self, mask_vars: OrderedSet[str]) -> None:
        super().filter_masks(mask_vars)
        # Reduction emission sets this scope after inputs and explicit indices have
        # been emitted. Whole Welford's count expression also uses this scope.
        mask_vars.difference_update(self._reduction_mask_rows)

    def codegen_iteration_ranges_entry(self, entry):
        # LoopEmitter declares full coordinates before their dependent fragments.
        if entry.symbol() not in self._planned_entry_symbols:
            super().codegen_iteration_ranges_entry(entry)

    def numof_reduction_axis(self):
        return sum(root.role == "reduction" for root in self.execution_plan.roots)

    def _store_guard_masks(self, access: AccessPlan) -> OrderedSet[str]:
        key = access.key
        binding = dict(zip(
            (root.index for root in self.execution_plan.roots),
            self._planned_entry_symbols, strict=True,
        ))
        previous = self.inside_reduction
        self.inside_reduction = access.value_layout.phase == "main"
        try:
            # Query actual community store options using full Root entries,
            # whose declarations are owned by LoopEmitter.
            indexing = self.indexing(
                key.address.xreplace(binding),
                dense_indexing=key.kind == "store",
                block_ptr=key.mode is None,
                mask_constant_index=key.mode == "atomic_add",
            )
        finally:
            self.inside_reduction = previous
        if isinstance(indexing, IndexingOptions):
            return indexing.mask_vars
        # Descriptor stores retain the full reduction contribution masks.
        return OrderedSet()

    def _spatial_masks(self) -> tuple[str, ...]:
        return tuple(
            tree.mask_name() for tree in self.range_trees
            if not tree.is_reduction and not self._has_constant_mask(tree)
        )

    def _plan_reduction_masks(
        self, stores: Iterable[AccessPlan]
    ) -> dict[str, tuple[str, ...]]:
        masks = self._spatial_masks()
        if not self.reduction_plans or not masks or config.runtime_triton_nan_asserts:
            return dict.fromkeys(self.reduction_plans, ())
        nodes = list(self.features.scheduler_nodes())
        store_masks = {node.get_name(): OrderedSet(masks) for node in nodes}
        for access in stores:
            store_masks[access.key.node_name].intersection_update(self._store_guard_masks(access))
        return ReductionAnalysis.elidable_spatial_masks(
            self.reduction_plans, nodes, masks, store_masks,
        )

    def _reduction_conditions(self):
        masks = OrderedSet(tree.mask_name() for tree in self.range_trees)
        self.filter_masks(masks)
        conditions = sorted(masks)
        if self._load_mask:
            conditions.append(str(self._load_mask))
        return masks, " & ".join(conditions)

    def welford_reduce_fallback(self, dtype, value):
        """Emit the NPU whole-tile statistics in the current spatial scope.

        SIMDKernel.welford_reduce_fallback always takes two sums using the
        logical reduction size. NPU also supports raw moments and computes
        the scalar path's count from valid lanes to exclude padding.
        """
        masks, condition = self._reduction_conditions()

        def masked(expression):
            return f"tl.where({condition}, {expression}, 0.0)" if condition else expression

        valid_value = self.cse.generate(
            self.compute, masked(str(value)), dtype=value.dtype, shape=value.shape,
        )
        packed = self.reduction_collapse_dims(self.compute, valid_value, dtype)
        dim = self._reduction_layout.reduction_dim
        shape = (*packed.shape[:dim], 1, *packed.shape[dim + 1:])
        acc_dtype = upcast_acc_dtype(dtype)
        acc_type = triton_acc_type(dtype)
        mean, m2, weight = (
            self.cse.newvar(dtype=acc_dtype, shape=shape) for _ in range(3)
        )
        two_pass = npu_config.enable_welford_two_pass
        acc_sum = f"{mean}_acc_sum"
        acc_m2 = f"{mean}_acc_m2" if two_pass else f"{mean}_acc_sum_sq"
        shape_str = f"[{', '.join(map(str, shape))}]"
        # Whole R coverage completes in this tile. Initialize inside its
        # spatial scope, including when this reduction is itself an epilogue.
        for accumulator in (acc_sum, acc_m2):
            self.compute.writeline(f"{accumulator} = tl.zeros({shape_str}, {acc_type})")
        self.compute.writeline(
            f"{acc_sum} += tl.sum({packed}, axis={dim}, keep_dims=True)"
        )
        if not two_pass:
            self.compute.writeline(
                f"{acc_m2} += tl.sum({packed} * {packed}, axis={dim}, keep_dims=True)"
            )

        vectorized_rows = self._should_vectorize_welford_rows() and any(
            root.role == "spatial" and root.traversal == "loop"
            and root.tensor_dim is not None for root in self.execution_plan.roots
        )
        if vectorized_rows:
            count = f"{int(self.features.reduction_numel)}.0"
            self.compute.writeline(f"{mean} = {acc_sum} / {count}")
            self.compute.writeline(f"{weight} = tl.full({shape_str}, {count}, {acc_type})")
        else:
            # The baseline scalar path counts valid lanes and excludes padding.
            valid = condition or f"tl.full({value}.shape, True, tl.int1)"
            count_value = self.cse.generate(
                self.compute,
                f"tl.broadcast_to(({valid}).to({acc_type}), {self.dense_size_str()})",
                dtype=acc_dtype, shape=value.shape,
            )
            count_value = self.reduction_collapse_dims(self.compute, count_value, acc_dtype)
            count = f"{mean}_acc_count"
            self.compute.writeline(f"{count} = tl.zeros({shape_str}, {acc_type})")
            self.compute.writeline(
                f"{count} += tl.sum({count_value}, axis={dim}, keep_dims=True)"
            )
            self.compute.writeline(f"{mean} = tl.where({count} == 0.0, 0.0, {acc_sum} / {count})")
            self.compute.writeline(f"{weight} = {count}")

        result_shape = self._reduction_layout.keepdims_shape(self.dense_size_list(), 1)
        result_shape_str = f"[{', '.join(map(str, result_shape))}]"
        if two_pass:
            broadcast_mean = mean
            if self.num_reduction_dims > 1:
                broadcast_mean = self.cse.generate(
                    self.compute, f"tl.reshape({mean}, {result_shape_str})",
                    dtype=acc_dtype, shape=result_shape,
                )
            centered = self.cse.generate(
                self.compute, masked(f"{valid_value} - {broadcast_mean}"),
                dtype=acc_dtype, shape=value.shape,
            )
            centered = self.reduction_collapse_dims(self.compute, centered, acc_dtype)
            self.compute.writeline(
                f"{acc_m2} += tl.sum({centered} * {centered}, axis={dim}, keep_dims=True)"
            )
            self.compute.writeline(f"{m2} = {acc_m2}")
        else:
            self.compute.writeline(f"{m2} = {acc_m2} - {acc_sum} * {acc_sum} / {count}")
        results = (mean, m2, weight)
        if self.num_reduction_dims > 1:
            results = tuple(
                self.cse.generate(
                    self.compute, f"tl.reshape({result}, {result_shape_str})",
                    dtype=acc_dtype, shape=result_shape,
                ) for result in results
            )
        for result in results:
            result.mask_vars.update(
                tree.mask_name() for tree in self.range_trees
                if not tree.is_reduction and tree.mask_name() in masks
            )
        return results

    def welford_reduce(
        self, result_var, reduction_type, value, where_cond, acc_type, dtype
    ):
        """Adapted from TritonKernel.welford_reduce.

        Upstream uses roffset == 0 for the entire tile and finalizes over
        trailing R dimensions. Initialize each lane on its first valid
        sample and pass the physical R dimension to the shared finalizer.
        """
        accumulator_shape = tuple(self.dense_size_list())
        accumulator_dtype = upcast_acc_dtype(dtype)
        accumulators = [
            self.cse.namedvar(
                f"{result_var}_{suffix}",
                dtype=accumulator_dtype,
                shape=accumulator_shape,
            )
            for suffix in ("mean", "m2", "weight")
        ]
        mean, m2, weight = accumulators
        for accumulator in accumulators:
            self.body.writeline(
                f"{accumulator} = tl.zeros({self.dense_size_str()}, {acc_type})"
            )

        if reduction_type == "welford_reduce":
            self.compute.writeline(
                f"{mean}_next, {m2}_next, {weight}_next = "
                f"triton_helpers.welford_reduce({value}, {mean}, {m2}, {weight}, False)"
            )
            # The first valid sample can occur after the first loop iteration
            # for a masked lane. Avoid relying on a global loop counter.
            self.compute.writeline(
                f"{mean}_next = tl.where({weight} == 0, {value}, {mean}_next)"
            )
            self.compute.writeline(
                f"{m2}_next = tl.where({weight} == 0, 0.0, {m2}_next)"
            )
        else:
            assert reduction_type == "welford_combine"
            other_mean, other_m2, other_weight = value
            self.compute.writeline(
                f"{mean}_next, {m2}_next, {weight}_next = "
                f"triton_helpers.welford_combine({mean}, {m2}, {weight}, "
                f"{other_mean}, {other_m2}, {other_weight})"
            )
        for accumulator in accumulators:
            self.compute.writeline(
                f"{accumulator} = {where_cond(f'{accumulator}_next', accumulator)}"
            )

        dim = self._reduction_layout.reduction_dim
        results = self.welford_reduce_final_reduction(
            self.post_loop_combine, result_var, None, None,
            mean, m2, weight, dim, dtype,
        )
        self.outside_loop_vars.update(accumulators)
        self.outside_loop_vars.update(results)
        return results

    @property
    def _reduction_layout(self) -> ReductionLayout:
        return self.reduction_plans[self.current_node.get_name()].layout

    def _keepdims_view(self, expr: str) -> str:
        slots = self._reduction_layout.keepdims_shape([":"] * self.triton_tensor_ndim(), "None")
        return f"{expr}[{', '.join(slots)}]"

    def reduction_collapse_dims(self, buffer, value, dtype):
        # Work around an upstream PyTorch Inductor bug in multi-axis
        # reductions. Reshape preserves the operand dtype, but Inductor can
        # record the FP16 output dtype even when the operand is already FP32.
        # Keep the caller's dtype for indices passed as variable names.
        if isinstance(value, CSEVariable) and value.dtype is not None:
            dtype = value.dtype
        layout = self._reduction_layout
        if len(layout.reduction_roots) > 1 and not layout.is_trailing:
            old_shape = self.dense_size_list()
            new_shape = layout.pack_shape(old_shape, "RBLOCK")
            operand = self.cse.generate(
                buffer,
                triton_reshape(str(value), old_shape, list(new_shape)),
                dtype=dtype,
                shape=new_shape,
            )
        else:
            operand = super().reduction_collapse_dims(buffer, value, dtype)
        finalizer = self._reduction_finalizer
        if finalizer is not None:
            # PyTorch 2.13's TritonKernel.reduction.final_reduction calls this
            # hook once before reduction_resize_and_shape. Recheck that order
            # on upgrades for both the masked tile and the loop accumulator.
            if finalizer.operand is not None:
                raise CannotPlanReduction("value_layout", "unexpected second reduction operand")
            finalizer.operand = operand
        return operand

    def reduction_resize_and_shape(self, value, shape):
        finalizer = self._reduction_finalizer
        if finalizer is not None:
            operand = finalizer.operand
            fn = get_triton_reduction_function(finalizer.kind)
            # On PyTorch upgrades, verify that final_reduction still passes
            # the preceding reduction_collapse_dims result here as fn(operand, dim)
            # and operand.shape. Forward any new arguments when rebuilding the call.
            if (
                operand is None or shape != operand.shape
                or value != f"{fn}({operand}, {self.triton_tensor_ndim() - self.num_reduction_dims})"
            ):
                raise CannotPlanReduction("value_layout", "unexpected community reduction finalizer")
            finalizer.operand = None
            expr = f"{fn}({operand}, {finalizer.dim})"
            return self._keepdims_view(expr), finalizer.result_shape

        expression, result_shape = super().reduction_resize_and_shape(value, shape)
        if self.triton_tensor_ndim() == 1:
            # promote_to_tensor produces [1]. Reusing the input R block shape
            # broadcasts the constant store pointer across the reduction block.
            # After https://github.com/triton-lang/triton-ascend/issues/3744 is fixed,
            # remove this workaround once upstream CSE also tracks the singleton shape.
            result_shape = (1,)
        return expression, result_shape

    def _nonlast_argreduce(self, dtype, src_dtype, kind, values, dim, result_shape):
        """Adapted from the argreduce branches of TritonKernel.reduction.

        Its nested final_argreduce writes a trailing dim into *_with_index
        before reduction_resize sees the result. Use the physical R axis in
        both the helper and the singleton view, preserving logical indices.
        """
        value, index = values if isinstance(values, tuple) else (values, None)
        index_dtype = self.features.select_index_dtype()
        dense = self.dense_size_str()
        shape = tuple(self.dense_size_list())
        upcast = low_precision_fp(value.dtype)
        if upcast:
            value = V.ops.to_dtype(value, torch.float32)

        def broadcast(operand, operand_dtype):
            return self.cse.generate(
                self.compute, f"tl.broadcast_to({operand}, {dense})",
                dtype=operand_dtype, shape=shape,
            )

        value = broadcast(value, value.dtype)
        cache_key = (src_dtype, kind, value)
        if cache_key in self.cse.reduction_cache:
            return self.cse.reduction_cache[cache_key]

        _, condition = self._reduction_conditions()

        def guarded(valid, other):
            return TritonKernelOverrides.where(condition, valid, other) if condition else valid

        op = "max" if kind.startswith("argmax") else "min"
        acc_dtype = upcast_acc_dtype(value.dtype)
        peak = self.cse.newvar(dtype=acc_dtype, shape=result_shape)
        winner = self.cse.newvar(dtype=index_dtype, shape=result_shape)
        if index is None:
            # Match TritonKernel.reduction. LoopEmitter already emits rindex
            # with the tile offset, and the loop update broadcasts it implicitly.
            index = broadcast("rindex", index_dtype) if self.persistent_reduction else "rindex"
        else:
            index = broadcast(index, index.dtype)
            if index.dtype != index_dtype:
                index = f"({index}).to({self.dtype_to_str(index_dtype)})"

        if self.persistent_reduction:
            default = constant_repr(ir.Reduction.default_value(kind, value.dtype))
            value = self.cse.generate(
                self.compute, guarded(value, default), dtype=value.dtype, shape=shape,
            )
            buffer = self.compute
        else:
            acc, acc_index = f"_{peak}", f"_{winner}"
            default = constant_repr(ir.Reduction.default_accumulator(kind, src_dtype))
            self.body.writeline(f"{acc} = tl.full({dense}, {default}, {triton_acc_type(acc_dtype)})")
            self.body.writeline(
                f"{acc_index} = tl.full({dense}, {torch.iinfo(index_dtype).max}, "
                f"{self.dtype_to_str(index_dtype)})"
            )
            self.compute.writeline(
                f"{acc}_next, {acc_index}_next = triton_helpers.{op}imum_with_index("
                f"{acc}, {acc_index}, {value}, {index})"
            )
            for name in (acc, acc_index):
                self.compute.writeline(f"{name} = {guarded(f'{name}_next', name)}")
            value, index = acc, acc_index
            buffer = self.post_loop_combine

        buffer.writeline(f"{peak}, {winner} = triton_helpers.{op}_with_index({value}, {index}, {dim})")
        if kind.endswith("_with_value"):
            result = (peak, winner)
        elif kind.endswith("_value"):
            result = peak
        else:
            result = winner

        components = result if isinstance(result, tuple) else (result,)
        for component in components:
            buffer.writeline(f"{component} = {self._keepdims_view(str(component))}")
        # Match the community cast for the first output. A paired index uses
        # the independently selected index dtype throughout the reduction.
        first = components[0]
        target_dtype = src_dtype if first is peak else dtype
        if upcast and first.dtype != target_dtype:
            self.post_loop_combine.writeline(f"{first} = {first}.to({triton_compute_type(target_dtype)})")
        self.cse.reduction_cache[cache_key] = result
        self.outside_loop_vars.update(components)
        return result

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        is_argreduce = reduction_type.startswith(("argmin", "argmax"))
        rows = self._reduction_row_masks[self.current_node.get_name()]
        layout = self._reduction_layout
        dim = layout.reduction_dim
        result_shape = None
        if not layout.is_trailing:
            result_shape = layout.keepdims_shape(self.dense_size_list(), "1")

        previous_rows = self._reduction_mask_rows
        previous_index = self._reduction_index
        previous_finalizer = self._reduction_finalizer
        self._reduction_mask_rows = rows
        self._reduction_index = value[1] if is_argreduce and isinstance(value, tuple) else None
        self._reduction_finalizer = None
        try:
            if result_shape is not None and is_argreduce:
                result = self._nonlast_argreduce(dtype, src_dtype, reduction_type, value, dim, result_shape)
            else:
                if result_shape is not None and not is_welford_reduction(reduction_type):
                    self._reduction_finalizer = _ReductionFinalizer(reduction_type, dim, result_shape)
                result = super().reduction(dtype, src_dtype, reduction_type, value)
            if self._reduction_finalizer is not None and self._reduction_finalizer.operand is not None:
                raise CannotPlanReduction("value_layout", "missing community reduction resize")
        finally:
            self._reduction_finalizer = previous_finalizer
            self._reduction_index = previous_index
            self._reduction_mask_rows = previous_rows
        results = result if isinstance(result, tuple) else (result,)
        if result_shape is not None:
            rows = self._spatial_masks()
        for component in results:
            if result_shape is not None:
                # final_reduction_define discards the returned shape and
                # assigns to a variable preallocated with trailing R slots.
                component.shape = result_shape
            component.mask_vars.update(rows)
        return result

    def _welford(self, buffer, mean, m2, weight, dim, dtype):
        nonlast = not self._reduction_layout.is_trailing
        two_pass = npu_config.enable_welford_two_pass
        if two_pass and not nonlast:
            return super()._welford(buffer, mean, m2, weight, dim, dtype)

        # Adapted from TritonKernel._welford. Upstream fixes the helper
        # name and restores trailing singleton axes. Raw moments
        # require welford_raw and a non-last R needs its original slot back.
        values = tuple(
            self.reduction_collapse_dims(buffer, value, dtype)
            for value in (mean, m2, weight)
        )
        results = tuple(
            self.cse.newvar(dtype=dtype, shape=value.shape[:dim] + value.shape[dim + 1:])
            for value in values
        )
        helper = "welford" if two_pass else "welford_raw"
        buffer.writeline(
            f"{', '.join(map(str, results))} = triton_helpers.{helper}("
            f"{', '.join(map(str, values))}, {dim})"
        )
        if nonlast:
            return tuple(
                (self._keepdims_view(str(value)), (*value.shape[:dim], 1, *value.shape[dim:]))
                for value in results
            )
        return tuple(self.reduction_resize_and_shape(value, value.shape) for value in results)

    def _value_axis_symbols(self, axes):
        symbols = {
            root.axis_id: symbol
            for root, symbol in zip(
                self.execution_plan.roots, self._planned_entry_symbols, strict=True
            )
        }
        return {axis: symbols[axis] for axis in axes}

    def split_and_set_ranges(self, lengths: Sequence[Sequence[sympy.Expr]]):
        # The installed body already has the proven logical Root order.
        # Re-splitting by extent can change Entry identity on singleton axes.
        iters, reductions = lengths
        symbols = self._planned_entry_symbols
        num_iters = len(iters)
        return [list(symbols[:num_iters]), list(symbols[num_iters:num_iters + len(reductions)])]

    def call_kernel(
        self,
        name: str,
        node: IRNode | None = None,
        deallocate_ws: bool = True,
        origin_node=None,
    ):
        if not is_multi_stream():
            return super().call_kernel(name, node, deallocate_ws)
        # The same scheduled node owns the launch and both workspace events.
        # TritonKernel.call_kernel controls their order and deallocate_ws.
        with V.graph.wrapper_code.triton_kernel_origin(origin_node):
            return super().call_kernel(name, node, deallocate_ws)
