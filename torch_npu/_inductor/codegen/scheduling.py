import contextlib
import dataclasses
import itertools
import os
from typing import List, Any, Union
import sympy

from torch._inductor import ir
from torch._inductor.codegen.common import BackendFeature
from torch.fx.immutable_collections import immutable_dict
from torch._dynamo.utils import counters
from torch._inductor import metrics
from torch._inductor.codecache import code_hash, PyCodeCache
from torch._inductor.codegen.simd import (
    DisableReduction, EnableReduction, NodeInfo, SIMDKernelFeatures,
)
from torch._inductor.codegen.simd import scheduler, WhyNoFuse
from torch._inductor.ir import TritonTemplateBuffer
from torch._inductor.codegen.triton import (
    TritonScheduling, BaseSchedulerNode, config, schedule_log,
    get_fused_kernel_name, get_kernel_category_by_source_code, Placeholder,
    get_kernel_metadata, get_path, IndentedBuffer)
from torch._inductor.virtualized import V
from torch._inductor.dependencies import StarDep, WeakDep
from torch.utils._ordered_set import OrderedSet

from .access_facts import CannotPlanAccess, has_simple_indirect_sum, is_low_precision_copy
from .axis_analysis import NPUAxisAnalyzer, UNSUPPORTED_LINEAR_OPS
from .codegen_contracts import AnalysisDiagnostic
from .kernel_analysis import CannotPlanReduction
from .loop_body import reindex_loop_body
from .split_tiling import CannotPlanRoots, SplitTiling
from .triton import NPULinearTritonKernel, NPUTritonKernel
from .triton_combo_kernel import NPUComboKernel
from .. import config as npu_config
from ..lowering_fx import (
    create_fx_from_snodes_by_traced_graph,
    create_compile_kwargs,
    generate_fx_graph_code,
    dump_fx_graph_code
)
from ..fx_passes.utils.schedule_node_utils import is_multi_stream
from ..config import log
from ..runtime.combo_grid import SequentialComboDispatch
from ..select_algorithm import NPUTritonTemplateKernel
from ..kernel.flex_attention_dispatch import (
    FlexAttentionDispatchTemplateBuffer,
    codegen_flex_attention_dispatch_template,
)


class UnsupportedLinearSchedule(RuntimeError):
    pass


# Ascend profiler derived tables keep at most 49 visible kernel-name characters.
MAX_TRITON_KERNEL_NAME_LENGTH = 49


def _make_triton_kernel_name(
    kernel_category: str, fused_name: str, suffix: str
) -> str:
    fixed_name_length = len("triton") + len(kernel_category) + len(suffix) + 3
    fused_name_length = max(
        0, MAX_TRITON_KERNEL_NAME_LENGTH - fixed_name_length
    )
    return "_".join(
        ["triton", kernel_category, fused_name[:fused_name_length], suffix]
    )


def _canonical_group_size(size):
    # Dynamic cat/view graphs can represent the same product in expanded and
    # factored SymPy forms.  Codegen scheduling compares group sizes directly,
    # so canonicalize scalar expressions before matching reduction epilogues.
    if isinstance(size, sympy.Expr):
        return V.graph.sizevars.simplify(size)
    return size


def _clear_coordinate_caches(node):
    """Clear actual node-owned conclusions that can refer to a working body."""
    node.clear_read_writes_dependent_caches()
    for method in (
        node.get_read_write_buffers_sizes,
        node.get_read_buffer_sizes,
        node.get_write_buffer_sizes,
        node._get_estimated_runtime,
        node.can_codegen_in_low_precision,
        node.can_codegen_without_upcasts,
    ):
        method.clear_cache(node)
    if isinstance(node, scheduler.SchedulerNode):
        # Community clear_loop_body_dependent_caches clears pointwise RW and
        # tilings, but does not clear the independently cached reduction RW.
        node.reduction_read_writes.clear_cache(node)
        node._get_atomic_add_buffers.clear_cache(node)
        node.has_side_effects.clear_cache(node)


def _restore_coordinate_node(node, state):
    try:
        node.restore_loop_state(state)
    finally:
        _clear_coordinate_caches(node)


def _restore_coordinate_group(node, read_writes, unmet, group):
    node.read_writes, node.unmet_dependencies = read_writes, unmet
    if isinstance(node, scheduler.FusedSchedulerNode):
        node.group = group
    _clear_coordinate_caches(node)


def _generate_npu_node_schedule(self, nodes, numel, rnumel):
    node_schedule: list[Any] = []
    done = OrderedSet[scheduler.BaseSchedulerNode]()
    not_ready_yet_nodes: OrderedSet[str] = OrderedSet()
    current_loop_buffer_usage: OrderedSet[str] = OrderedSet()
    maybe_split_index: int | None = None
    sizevars = V.graph.sizevars

    def same_size(left, right):
        if left == right:
            return True
        if isinstance(left, sympy.Expr) and isinstance(right, sympy.Expr):
            return sizevars.statically_known_equals(left, right)
        return False

    def fits_in_main_body(n):
        _, (node_numel, node_rnumel) = n.group
        return (same_size(node_numel, numel) and same_size(node_rnumel, rnumel)) or (
            same_size(node_numel, numel * rnumel) and same_size(node_rnumel, 1)
        )

    def fits_outside_reduction(n):
        _, (node_numel, node_rnumel) = n.group
        return same_size(node_numel, numel) and same_size(node_rnumel, 1) and rnumel != 1

    def expect_improved_memory_usage(n):
        return any(read.name in current_loop_buffer_usage for read in n.read_writes.reads)

    def schedule_node_in_loop(n):
        node_schedule.append(n)
        current_loop_buffer_usage.update(x.name for x in n.read_writes.reads)
        if (
            n.is_reduction()
            and isinstance(n, scheduler.SchedulerNode)
            and isinstance(n.node, ir.ComputedBuffer)
            and not isinstance(n.node.data, ir.Scan)
        ):
            not_ready_yet_nodes.add(n.get_name())
        else:
            current_loop_buffer_usage.update(x.name for x in n.read_writes.writes)

    @contextlib.contextmanager
    def end_current_reduction_loop():
        nonlocal maybe_split_index
        if node_schedule and node_schedule[-1] is EnableReduction:
            node_schedule.pop()
        else:
            node_schedule.append(DisableReduction)
        if maybe_split_index:
            node_schedule.insert(maybe_split_index, DisableReduction)
            node_schedule.insert(maybe_split_index + 1, EnableReduction)
            maybe_split_index = None
        yield
        node_schedule.append(EnableReduction)
        not_ready_yet_nodes.clear()
        current_loop_buffer_usage.clear()

    for node in nodes:
        if node in done:
            continue
        done.add(node)
        if fits_in_main_body(node):
            if rnumel != 1 and not_ready_yet_nodes & node.ancestors:
                with end_current_reduction_loop():
                    pass
            if current_loop_buffer_usage and not expect_improved_memory_usage(node):
                maybe_split_index = maybe_split_index or len(node_schedule)
            else:
                maybe_split_index = None
            schedule_node_in_loop(node)
        elif fits_outside_reduction(node):
            with end_current_reduction_loop():
                node_schedule.append(node)
        else:
            raise NotImplementedError(
                f"unexpected group: ({numel}, {rnumel}) != {node.group[1]}"
            )
    return node_schedule


class _NPUTritonSchedulingBase(TritonScheduling):
    @contextlib.contextmanager
    def _use_loop_bodies(self, nodes, bodies):
        """Install independent working bodies while preparing a kernel.

        ``nodes`` are leaf or fused/grouped boundaries; ``bodies`` maps each
        unique leaf to its freshly recaptured body. Build features, source and
        metadata inside this scope and restore the original loop state on exit.
        """
        leaves = bodies.keys()

        # Discover enclosing boundaries even if the caller passed flat leaves.
        # Grouped nodes may contain fused nodes, so refresh in postorder.
        groups = []
        affected = {}

        def visit(node):
            if node in affected:
                return affected[node]
            hit = node in leaves
            if isinstance(
                node, (scheduler.FusedSchedulerNode, scheduler.GroupedSchedulerNode)
            ):
                for child in node.snodes:
                    hit = visit(child) or hit
                if hit:
                    groups.append(node)
            affected[node] = hit
            return hit

        for node in itertools.chain(
            nodes, self.scheduler.nodes, self.scheduler.name_to_fused_node.values()
        ):
            visit(node)

        states = {node: node.snapshot_loop_state() for node in leaves}
        group_states = {
            node: (
                node.read_writes,
                node.unmet_dependencies,
                node.group if isinstance(node, scheduler.FusedSchedulerNode) else None,
            )
            for node in groups
        }
        # ExitStack runs every restoration even if a later restore/cache clear
        # raises. Register all callbacks before invoking mutation listeners.
        with contextlib.ExitStack() as restore:
            for node in reversed(groups):
                restore.callback(_restore_coordinate_group, node, *group_states[node])
            for node in leaves:
                restore.callback(_restore_coordinate_node, node, states[node])
            for node in leaves:
                node._before_loop_state_mutation()
                node._body = bodies[node]
                node._sizes = node._body.sizes
                device = node.node.get_device_or_error()
                node.group = (
                    device,
                    self.scheduler.get_backend(device).group_fn(node._sizes),
                )
                # Preserves manually added WeakDep/StarDep reads and applies
                # this leaf's mutation_renames, using community extraction.
                node.refresh_dependencies(normalize=False, need_clear_tiling_cache=True)
                star_writes = OrderedSet(
                    dep for dep in states[node][3].writes if isinstance(dep, StarDep)
                )
                if star_writes:
                    node.set_read_writes(
                        dataclasses.replace(
                            node.read_writes, writes=node.read_writes.writes | star_writes
                        )
                    )
                _clear_coordinate_caches(node)
            for node in groups:
                original_rw, _, _ = group_states[node]
                scheduler.refresh_group_node_dependencies(node)
                # GroupedSchedulerNode.add_fake_dep can attach ordering edges
                # to the boundary itself, not to any child.
                fake_reads = OrderedSet(
                    dep for dep in original_rw.reads if isinstance(dep, (WeakDep, StarDep))
                )
                star_writes = OrderedSet(
                    dep for dep in original_rw.writes if isinstance(dep, StarDep)
                )
                node.read_writes = dataclasses.replace(
                    node.read_writes.with_read(fake_reads),
                    writes=node.read_writes.writes | star_writes,
                )
                node.unmet_dependencies = (
                    node.unmet_dependencies
                    | OrderedSet(
                        dep
                        for dep in fake_reads
                        if dep.name not in self.scheduler.available_buffer_names
                        and dep.name not in node.get_buffer_names()
                    )
                ) - node.read_writes.writes
                if isinstance(node, scheduler.FusedSchedulerNode):
                    node.group = max(node.snodes, key=lambda n: int(n.is_reduction())).group
                _clear_coordinate_caches(node)
            yield

    @classmethod
    def get_backend_features(cls, device):
        # Cooperative reduction is not a supported NPU execution mode.
        return cls.backend_features

    def create_kernel_choices(self, kernel_features, kernel_args, kernel_kwargs):
        self.kernel_type.apply_feature_required_overrides(kernel_features, kernel_kwargs)
        return [self.kernel_type(*kernel_args, **kernel_kwargs)]

    def generate_node_schedule(self, nodes, numel, rnumel):
        if not npu_config.enable_welford:
            return super().generate_node_schedule(nodes, numel, rnumel)
        from ..choices import contains_welford_group
        if not contains_welford_group(nodes):
            # Kernels without Welford reductions keep the baseline (upstream)
            # scheduling so unrelated fusion decisions stay unchanged.  The
            # caller may have canonicalized numel/rnumel; recompute the raw
            # group extents so the default scheduler's equality checks match
            # the (uncanonicalized) node groups exactly as in the baseline.
            _, (numel, rnumel) = max(nodes, key=lambda x: int(x.is_reduction())).group
            return super().generate_node_schedule(nodes, numel, rnumel)
        return _generate_npu_node_schedule(self, nodes, numel, rnumel)


class NPUNoLinearTritonScheduling(_NPUTritonSchedulingBase):
    kernel_type = NPUTritonKernel
    supports_sub_parent_epilogue = False


class NPUTritonScheduling(_NPUTritonSchedulingBase):
    kernel_type = NPULinearTritonKernel
    # Sub-parent epilogue capability switch (not implemented on NPU yet).
    supports_sub_parent_epilogue = False
    backend_features = OrderedSet(
        [
            BackendFeature.BUCKETIZE,
            BackendFeature.FOREACH,
            BackendFeature.INPLACE_BUFFERS,
            BackendFeature.MASKED_SCATTER_WITH_INDEX,
            BackendFeature.SCAN,
            BackendFeature.SORT,
            BackendFeature.TRITON_TEMPLATES,
            BackendFeature.TUPLE_REDUCTION,
        ]
    )

    def make_ttir_for_check(self, src_code):
        # InterpretedFunction has no JIT metadata for TTIR precompilation.
        if os.environ.get("TRITON_INTERPRET") == "1":
            return

        # Keep the checker separate from the executable kernel in PyCodeCache.
        source = src_code.replace(str(Placeholder.KERNEL_NAME), "triton_")
        with config.patch(force_disable_caches=True):
            # Generated DSL can fail during module initialization or TTIR construction.
            try:
                mod = PyCodeCache.load(source, extra="npu_ttir_check", set_sys_modules=False)
                mod.triton_._triton_make_ttir()
            except Exception as error:
                message = str(error)
                log.warning("TTIR check failed, falling back: %s: %s", type(error).__name__, message)
                raise UnsupportedLinearSchedule(f"TTIR check failed: {message}") from error

    @staticmethod
    def _supports_planned_schedule(coordinate):
        spatial, reduction = coordinate.kernel_ranges
        if not (spatial or reduction):
            # A scalar body has no logical axis for linear tiling.
            return False
        if coordinate.has_loop_projections and not npu_config.is_ascend950:
            # Residual loop-dependent div/mod uses the Ascend 950 SIMT path.
            return False
        for mapping in coordinate.node_maps:
            for _, op in mapping.operations:
                if op in UNSUPPORTED_LINEAR_OPS:
                    return False
                if op == "scan" and len(reduction) != 1:
                    # scan() takes its prefix carry from the last valid lane of
                    # one R axis. Multiple R tiles need a logical traversal order.
                    return False
        return True

    def _coordinate_plan(self, kernel_features):
        # Ordinary emission, standalone source and fusion benchmarks share this entry.
        sizevars = V.graph.sizevars
        coordinate = NPUAxisAnalyzer(sizevars).build_best_plan(
            kernel_features.node_schedule,
            root_limits=SplitTiling.root_limits,
        )
        if isinstance(coordinate, AnalysisDiagnostic):
            raise UnsupportedLinearSchedule(
                f"{coordinate.status} at {coordinate.stage} ({coordinate.node_name}): {coordinate.reason}"
            )
        if not self._supports_planned_schedule(coordinate):
            raise UnsupportedLinearSchedule(f"unsupported linear schedule for {coordinate.kernel_ranges}")
        try:
            roots = SplitTiling.build_roots(coordinate, sizevars)
        except CannotPlanRoots as error:
            raise UnsupportedLinearSchedule(f"{error.diagnostic.stage}: {error}") from error

        # Use the original bodies for both probe and emission, before reindexing.
        simt_only_indirect_sum = (
            npu_config.is_ascend950
            and kernel_features.is_reduction()
            and any(has_simple_indirect_sum(node._body) for node in kernel_features.scheduler_nodes())
        )
        return coordinate, roots, simt_only_indirect_sum

    @contextlib.contextmanager
    def _install_coordinate_plan(self, kernel_features, nodes, coordinate):
        if coordinate.reuse_original_bodies:
            try:
                yield kernel_features
            finally:
                for node in kernel_features.scheduler_nodes():
                    node._body.indexing = None
            return
        sizevars = V.graph.sizevars
        by_name = {leaf.get_name(): leaf for leaf in nodes}
        bodies = {
            by_name[m.node_name]: reindex_loop_body(
                by_name[m.node_name]._body, m, sizevars
            )
            for m in coordinate.node_maps
        }
        with self._use_loop_bodies(nodes, bodies):
            features = SIMDKernelFeatures(
                kernel_features.node_schedule,
                kernel_features.numel,
                kernel_features.reduction_numel,
            )
            yield features

    @staticmethod
    @contextlib.contextmanager
    def _candidate_argument_scope():
        graph = V.graph
        sizevars = graph.sizevars
        precomputed = sizevars.precomputed_replacements.copy()
        inverse = sizevars.inv_precomputed_replacements.copy()
        kernel_count = metrics.generated_kernel_count
        # Community inplace analysis propagates input alignment to the output.
        unaligned = graph.unaligned_buffers
        candidate_unaligned = unaligned.copy()
        graph.unaligned_buffers = candidate_unaligned
        # KernelArgs.python_argdefs may emit a precomputed size in either
        # wrapper. Its declaration and the replacement must survive together.
        wrapper = getattr(graph, "wrapper_code", None)
        if wrapper is not None:
            first_line = len(wrapper.lines)
            computed_sizes = wrapper.computed_sizes.copy()
        accepted = False

        def accept():
            nonlocal accepted
            accepted = True

        try:
            yield accept
        finally:
            graph.unaligned_buffers = unaligned
            if accepted:
                unaligned.update(candidate_unaligned)
            else:
                if wrapper is not None:
                    del wrapper.lines[first_line:]
                    wrapper.computed_sizes.clear()
                    wrapper.computed_sizes.update(computed_sizes)
                sizevars.precomputed_replacements.clear()
                sizevars.precomputed_replacements.update(precomputed)
                sizevars.inv_precomputed_replacements.clear()
                sizevars.inv_precomputed_replacements.update(inverse)
                metrics.generated_kernel_count = kernel_count

    def codegen_node_schedule(
        self, kernel_features, nodes, origin_node=None, *, on_unsupported=None
    ):
        try:
            source = self._schedule_source(kernel_features, nodes)
        except UnsupportedLinearSchedule as error:
            if on_unsupported is None:
                raise
            return on_unsupported(str(error))

        # Only a prepared kernel reaches publication. Errors here propagate.
        return self._publish_node_schedule(kernel_features, nodes, origin_node, source)

    def _schedule_source(self, kernel_features, nodes, *, source_only=False):
        coordinate, roots, simt_only = self._coordinate_plan(kernel_features)

        def prepare(**options):
            with self._candidate_argument_scope() as accept:
                with self._install_coordinate_plan(kernel_features, nodes, coordinate) as features:
                    try:
                        source = self._codegen_schedule_source(
                            features, coordinate, roots,
                            check_ttir=not source_only or config.benchmark_kernel,
                            simt_only_indirect_sum=simt_only, **options,
                        )
                    except (CannotPlanAccess, CannotPlanReduction, CannotPlanRoots) as error:
                        return None, error
                if not source_only:
                    accept()
                return source, None

        source, rejection = prepare()
        if isinstance(rejection, CannotPlanReduction) and rejection.diagnostic.stage == "welford_whole_alias":
            source, rejection = prepare(override_persistent_reduction=False)
        if rejection is not None:
            raise UnsupportedLinearSchedule(
                f"Linear plan ({coordinate.mode}) {coordinate.kernel_ranges} rejected at "
                f"{rejection.diagnostic.stage}: {rejection}"
            ) from rejection
        return source

    def _create_schedule_kernel(self, kernel_features, coordinate, roots, **options):
        kernel_kwargs = {"features": kernel_features, **options}
        # Fusion uses community tilings; emission uses the independently planned
        # Roots, including up to six spatial axes. Do not re-tile them here.
        spatial, reduction = coordinate.kernel_ranges
        tiling = {root.prefix: root.extent for root in roots}
        if not reduction:
            tiling[SplitTiling.reduction_prefixes[0]] = sympy.S.One
        elif not spatial:
            # Keep X active after a full reduction so community indexing can
            # distinguish scalar size expressions from dense block values.
            tiling = {"x": sympy.S.One, **tiling}
        tiling = immutable_dict(tiling)
        kernel_kwargs.update(coordinate_plan=coordinate, planned_roots=roots)
        [kernel] = self.create_kernel_choices(kernel_features, [tiling], kernel_kwargs)
        return kernel

    def _codegen_linear_body(self, kernel):
        kernel_features = kernel.features
        precision_scope = contextlib.nullcontext()
        if (
            config.triton.codegen_upcast_to_fp32
            and not kernel_features.is_reduction()
            and all(is_low_precision_copy(node._body, V.graph.get_dtype) for node in kernel_features.scheduler_nodes())
        ):
            precision_scope = config.patch("triton.codegen_upcast_to_fp32", False)
        with precision_scope:
            self.codegen_node_schedule_with_kernel(kernel_features.node_schedule, kernel)

    def _codegen_schedule_source(self, kernel_features, coordinate, roots, *, check_ttir=True, **options):
        kernel = self._create_schedule_kernel(kernel_features, coordinate, roots, **options)
        self._codegen_linear_body(kernel)
        with V.set_kernel_handler(kernel):
            src_code = kernel.codegen_kernel()
            if check_ttir and npu_config.enable_ttir_check:
                self.make_ttir_for_check(src_code)
        return kernel, src_code

    def _publish_node_schedule(self, kernel_features, nodes, origin_node, source):
        node_schedule = kernel_features.node_schedule
        kernel, src_code = source
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove

        traced_graph_hash = None
        kernel_graph_hash = None
        if npu_config.dump_fx_graph:
            if not npu_config.traced_fx_graph_cache:
                npu_config.traced_fx_graph_cache = os.path.join(
                    os.getenv("TORCHINDUCTOR_CACHE_DIR"), "traced_fx_graph_cache"
                )
            os.makedirs(npu_config.traced_fx_graph_cache, exist_ok=True)
            try:
                traced_graph, fx_call_args, fx_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(nodes)
            except Exception as e:  # noqa: BLE001
                traced_graph = None
                log.warning(
                    "fx graph dump prep failed for nodes %s, comparison disabled: %s",
                    nodes, repr(e))
            if traced_graph is None:
                log.warning("For nodes %s, could not gen fx graph while dump-graph.", nodes)
            else:
                fx_arg_shapes_str = str([getattr(a, "shape", a) for a in fx_args])
                traced_graph_hash = code_hash(src_code + traced_graph.code + fx_arg_shapes_str)
                kernel_graph_hash = code_hash(src_code + traced_graph.code)

        kernel_name, src_code = self.define_kernel(
            src_code, node_schedule, kernel, traced_graph_hash, kernel_graph_hash
        )
        kernel.kernel_name = kernel_name
        kernel.code_hash = code_hash(src_code)

        with V.set_kernel_handler(kernel):
            for node in kernel_features.scheduler_nodes():
                node.mark_run()

        self.codegen_comment(node_schedule, kernel_name)
        kernel.call_kernel(name=kernel_name, origin_node=origin_node if is_multi_stream() else None)

        if npu_config.dump_fx_graph and traced_graph is not None:
            new_compile_kwargs = create_compile_kwargs(
                kernel, fx_call_args, fx_args,
                view_offsets=compile_kwargs.get("view_offsets"))
            if new_compile_kwargs:
                compile_kwargs |= new_compile_kwargs
                fx_dump_path = os.path.join(npu_config.traced_fx_graph_cache, traced_graph_hash)
                os.makedirs(fx_dump_path, exist_ok=True)
                fx_code = generate_fx_graph_code(traced_graph.code, src_code, kernel_name, compile_kwargs)
                dump_fx_graph_code(fx_code, fx_dump_path, traced_graph_hash)

        if config.nan_asserts:
            kernel.codegen_nan_check()
        if config.warn_mix_layout:
            kernel.warn_mix_layout(kernel_name)

        if (
                V.graph.wrapper_code.supports_intermediate_hooks
                and config.generate_intermediate_hooks
        ):
            # Not every node in the schedule will actually be live on output;
            # we can't check dead buffers.
            live_outs = kernel.args.live_output_buffers()
            for node in kernel_features.scheduler_nodes():
                name = node.get_name()
                if name not in live_outs:
                    continue
                origin_node = node.node.get_origin_node()
                if origin_node is not None:
                    counters["inductor"]["intermediate_hooks"] += 1
                    V.graph.wrapper_code.writeline(
                        f"run_intermediate_hooks({origin_node.name!r}, {name})"
                    )

        self.scheduler.free_buffers()

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes=(), *, only_gen_src_code=False):
        if isinstance(
            template_node.node,
            FlexAttentionDispatchTemplateBuffer,
        ):
            if only_gen_src_code:
                raise NotImplementedError(
                    "source-only codegen is unsupported for composite "
                    "FlexAttention dispatch templates"
                )
            return codegen_flex_attention_dispatch_template(
                self, template_node, epilogue_nodes
            )
        _, (numel, rnumel) = template_node.group
        assert rnumel == 1
        kernel, render = template_node.node.make_kernel_render(template_node.node)
        if isinstance(kernel, NPUTritonTemplateKernel):
            kernel.has_fused_epilogue = bool(epilogue_nodes)

        # ---- Prologue fusion: build buf_name_to_prologue_group ----
        buf_name_to_prologue_group = {}
        template_reads = template_node.used_buffer_names()
        prologue_group = []
        for prologue in prologue_nodes:
            names = prologue.get_buffer_names()
            prologue_group.append(prologue)
            if names & template_reads:
                assert len(names) == 1, (
                    f"prologue node {prologue} feeds multiple template "
                    f"inputs {names}; prologue fusion requires 1-to-1"
                )
                buf_name = next(iter(names))
                buf_name_to_prologue_group[buf_name] = prologue_group
                kernel.prologue_fused_inputs.add(buf_name)
                prologue_group = []
        assert len(prologue_group) == 0, (
            f"leftover prologue nodes without template consumer: "
            f"{[p.get_name() for p in prologue_group]}"
        )

        with kernel:
            kernel._compute_fusion_metadata(self, epilogue_nodes, prologue_nodes, {})
            if not only_gen_src_code:
                for node in [template_node, *epilogue_nodes]:
                    node.mark_run()
            partial_code = render()
            # Handle both legacy "<STORE_OUTPUT>" (without index) and torch
            # 2.10's "<STORE_OUTPUT_N>" (with index) subgraph body naming.
            if "<STORE_OUTPUT>" in kernel.subgraph_bodies:
                with kernel.set_subgraph_body("<STORE_OUTPUT>"):
                    for node in epilogue_nodes:
                        node.codegen(kernel.split_and_set_ranges(node.get_ranges()))
            # torch 2.10+ creates indexed store_output subgraphs.
            if hasattr(kernel, "get_store_output_count"):
                num_store_subgraphs = kernel.get_store_output_count()
                for i in range(num_store_subgraphs):
                    subgraph_name = kernel._get_store_output_subgraph_name(i)
                    if subgraph_name in kernel.subgraph_bodies:
                        with kernel.set_subgraph_body(subgraph_name):
                            for node in epilogue_nodes:
                                node.codegen(kernel.split_and_set_ranges(node.get_ranges()))

            # ---- Prologue fusion: codegen LOAD_INPUT subgraphs ----
            # Must be inside `with kernel:` so V.kernel handler is set.
            from torch._inductor import config as _inductor_config
            for input_name, buffer in kernel.named_input_nodes.items():
                subgraph_name = f"<LOAD_INPUT_{input_name}>"
                if subgraph_name not in kernel.subgraph_bodies:
                    continue
                prologue_grp = buf_name_to_prologue_group.get(buffer.get_name(), [])
                if not prologue_grp:
                    continue
                can_upcast = all(
                    p_n.can_codegen_without_upcasts() for p_n in prologue_grp
                )
                with _inductor_config.patch(
                    "triton.codegen_upcast_to_fp32", not can_upcast
                ):
                    with kernel.set_subgraph_body(subgraph_name):
                        for prologue_node in prologue_grp:
                            prologue_node.codegen(
                                kernel.split_and_set_ranges(
                                    prologue_node.get_ranges()
                                )
                            )
                        kernel.cse.invalidate(set())

        if not isinstance(partial_code, str):
            partial_code.finalize_hook("<DEF_KERNEL>")
            partial_code.finalize_hook("<ARGDEFS>", strict=False)
            # Finalize <LOAD_INPUT_*> hooks registered by {{load_input}}.
            for input_name in kernel.named_input_nodes:
                subgraph_name = f"<LOAD_INPUT_{input_name}>"
                if subgraph_name in kernel.subgraph_bodies:
                    partial_code.finalize_hook(subgraph_name, strict=False)
        # finalize must be called after adding epilogue above
        with V.set_kernel_handler(kernel):
            # Finalize legacy "<STORE_OUTPUT>" (without index) if present.
            has_store_output = "<STORE_OUTPUT>" in kernel.subgraph_bodies
            if has_store_output and not isinstance(partial_code, str):
                with kernel.set_subgraph_body("<STORE_OUTPUT>"):
                    partial_code.finalize_hook("<STORE_OUTPUT>")
            # Now safe to extract the final source code.
            # Use finalize_remaining() to catch any leftover hooks (e.g.
            # torch 2.10's indexed "<STORE_OUTPUT_N>" hooks).
            if isinstance(partial_code, str):
                src_code = partial_code
            elif hasattr(partial_code, "finalize_remaining"):
                src_code = partial_code.finalize_remaining()
            else:
                src_code = partial_code.code
            node_schedule = [*prologue_nodes, template_node, *epilogue_nodes]

            if config.benchmark_kernel:
                num_gb = kernel.estimate_kernel_num_bytes() / 1e9
                grid_args = V.graph.sizevars.optimization_hints(kernel.call_sizes)
                assert kernel.meta is not None, "meta is None"
                grid = kernel.grid_fn(*grid_args, kernel.meta)

                src_code = (
                    f"{kernel.imports_for_benchmark_kernel()}\n"
                    f"{src_code}\n"
                    f"{kernel.codegen_kernel_benchmark(num_gb).getvalue()}"
                )

            if only_gen_src_code:
                return src_code
            traced_graph_hash = None
            kernel_name, src_code = self.define_kernel(src_code, node_schedule, kernel, traced_graph_hash)

        self.codegen_comment(node_schedule, kernel_name)
        kernel.call_kernel(kernel_name, template_node.node)

        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
        self.scheduler.free_buffers()
        return None

    def codegen_combo_kernel(self, combo_kernel_node, *, codegen_member=None):
        if codegen_member is None:
            codegen_member = self.codegen_node
        custom_algorithm = combo_kernel_node.use_custom_partition_algo
        per_subkernel_blocks = (
            combo_kernel_node.per_subkernel_blocks if custom_algorithm
            else config.combo_kernel_per_subkernel_blocks
        )
        mixed_sizes = config.combo_kernel_allow_mixed_sizes > 1 or (
            config.combo_kernel_allow_mixed_sizes == 1 and custom_algorithm
        )
        partitions = self.generate_combo_kernel_code(
            combo_kernel_node.get_subkernel_nodes(), custom_algorithm,
            combo_kernel_node.enable_autotune, mixed_sizes,
            per_subkernel_blocks=per_subkernel_blocks,
        )
        has_standalone = any(kernel is None for _, kernel, _ in partitions)
        if has_standalone:
            # An ordinary kernel frees buffers immediately. Recompute last uses
            # in actual launch order before publishing any partition.
            future_used = OrderedSet(
                self.scheduler.mutation_real_name.get(name, name)
                for name in combo_kernel_node.used_or_aliased_buffer_names()
            ) - combo_kernel_node.last_usage
            for _, _, members in reversed(partitions):
                for member in reversed(members):
                    member.set_last_usage(future_used, self.scheduler.mutation_real_name)
                    future_used.update(member.last_usage)
            self.scheduler.buffer_names_to_free.difference_update(combo_kernel_node.last_usage)

        for src_code, kernel, members in partitions:
            if has_standalone:
                for member in members:
                    self.scheduler.buffer_names_to_free.update(member.last_usage)
            if kernel is None:
                [member] = members
                codegen_member(member)
            else:
                self.emit_combo_partition(combo_kernel_node, src_code, kernel, members)
        self.free_buffers_in_scheduler()

    def emit_combo_partition(self, combo_kernel_node, src_code, kernel, members):
        for member, subkernel in zip(members, kernel.sub_kernels, strict=True):
            with V.set_kernel_handler(subkernel):
                for snode in member.get_nodes():
                    snode.mark_run()
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
        kernel_name, _ = self.define_kernel(src_code, [combo_kernel_node], kernel, None)
        self.codegen_comment(combo_kernel_node.snodes, kernel_name)
        kernel.call_kernel(kernel_name)

    @contextlib.contextmanager
    def _combo_member_kernel(self, member, plan, kernel_options):
        features, coordinate, roots, simt_only = plan
        with self._install_coordinate_plan(features, member.get_nodes(), coordinate) as installed:
            yield self._create_schedule_kernel(
                installed, coordinate, roots, simt_only_indirect_sum=simt_only, **kernel_options
            )

    def _plan_combo_partitions(self, members, custom_algorithm, kernel_options, source_only):
        plans, probes, node_info = {}, {}, {}
        for member in members:
            nodes = member.get_nodes()
            _, (numel, rnumel) = max(nodes, key=lambda node: int(node.is_reduction())).group
            if npu_config.enable_welford:
                numel, rnumel = map(_canonical_group_size, (numel, rnumel))
            schedule = self.generate_node_schedule(nodes, numel, rnumel)
            features = SIMDKernelFeatures(schedule, numel, rnumel)
            with self._candidate_argument_scope():
                try:
                    plan = (features, *self._coordinate_plan(features))
                    with self._combo_member_kernel(member, plan, kernel_options) as probe:
                        persistent = probe.persistent_reduction
                except (UnsupportedLinearSchedule, CannotPlanRoots, CannotPlanReduction, CannotPlanAccess):
                    log.debug("Standalone combo member %s", member, exc_info=True)
                    continue
                # The upstream partition callback consumes scheduling tiling;
                # block compatibility comes from the installed linear plan.
                node_info[member] = NodeInfo(
                    node_schedule=schedule, tiling=self.select_tiling(schedule, numel, rnumel),
                    tiling_scores=None, numel=numel, rnumel=rnumel, features=features,
                    is_persistent_reduction=persistent,
                )
                probes[member] = probe
                plans[member] = plan

        standalone = [[member] for member in members if member not in probes]
        if not probes:
            return standalone, plans
        try:
            partitions = NPUComboKernel.horizontal_partition(
                nodes=list(probes), triton_scheduling=self, custom_algorithm=custom_algorithm,
                kernel_map=probes, node_info_map=node_info,
                per_subkernel_blocks=kernel_options["per_subkernel_blocks"],
            )
        except Exception:
            if source_only:
                raise
            log.debug("Combo horizontal partitioning failed", exc_info=True)
            return [[member] for member in members], plans
        return [*partitions, *standalone], plans

    def _generate_combo_partition(self, members, plans, kernel_options, enable_autotune, source_only):
        # Build against fresh argument state. Discard precomputed sizes,
        # alignment changes and kernel counts on rejection or source-only use.
        with self._candidate_argument_scope() as accept:
            kernel = NPUComboKernel(
                triton_kernel_cls=self.kernel_type, enable_autotune=enable_autotune,
                mixed_sizes=not kernel_options["optimize_mask"],
                per_subkernel_blocks=kernel_options["per_subkernel_blocks"],
            )
            with contextlib.ExitStack() as bodies:
                try:
                    for member in members:
                        subkernel = bodies.enter_context(
                            self._combo_member_kernel(member, plans[member], kernel_options)
                        )
                        kernel.create_sub_kernel(subkernel)
                except (CannotPlanAccess, CannotPlanRoots, CannotPlanReduction):
                    log.debug("Rejected combo partition %s", members, exc_info=True)
                    return None
                try:
                    for subkernel in kernel.sub_kernels:
                        self._codegen_linear_body(subkernel)
                    with V.set_kernel_handler(kernel):
                        src_code = kernel.codegen_kernel()
                except (CannotPlanAccess, CannotPlanRoots, CannotPlanReduction):
                    log.debug("Rejected combo partition %s", members, exc_info=True)
                    return None
                except Exception:
                    if source_only:
                        raise
                    log.debug("Combo source preparation failed for %s", members, exc_info=True)
                    return None
            # The combo benchmark uses source-only partitions and charges
            # rejected partitions at their standalone member costs.
            if npu_config.enable_ttir_check:
                with V.set_kernel_handler(kernel):
                    try:
                        self.make_ttir_for_check(src_code)
                    except UnsupportedLinearSchedule:
                        return None
            if not source_only:
                accept()
            return src_code, kernel, members

    def generate_combo_kernel_code(
        self,
        subkernel_nodes: list[BaseSchedulerNode],
        custom_part_algorithm: bool,
        enable_autotune: bool,
        mixed_sizes: bool,
        only_gen_src_code: bool = False,
        per_subkernel_blocks: bool = False,
    ) -> list[tuple[str | None, Any, Any]]:
        kernel_options = dict(
            is_combo_kernel=True, per_subkernel_blocks=per_subkernel_blocks,
            allow_grouped_autotune=False, optimize_mask=per_subkernel_blocks or not mixed_sizes,
            override_cooperative_reduction=False,
            pid_cache=SequentialComboDispatch.pid_cache(),
        )
        partitions, plans = self._plan_combo_partitions(
            subkernel_nodes, custom_part_algorithm, kernel_options, only_gen_src_code,
        )
        result = []
        for members in partitions:
            if len(members) > 1:
                prepared = self._generate_combo_partition(
                    members, plans, kernel_options, enable_autotune, only_gen_src_code,
                )
                if prepared is not None:
                    result.append(prepared)
                    continue
            # Production emits ordinary kernels; the upstream benchmark uses
            # each singleton's cached standalone cost.
            result.extend((None, None, [member]) for member in members)
        return result

    def benchmark_combo_kernel(self, node_list, node_benchmark_results):
        # Upstream installs copies for the benchmark and restores them on the
        # success path. A failed compile may still be caught by the scheduler.
        graph = V.graph
        removed, inplaced = graph.removed_buffers, graph.inplaced_to_remove
        try:
            return super().benchmark_combo_kernel(node_list, node_benchmark_results)
        finally:
            graph.removed_buffers, graph.inplaced_to_remove = removed, inplaced

    def define_kernel(self, src_code, node_schedule, kernel, traced_graph_hash: str, kernel_graph_hash: str = None):
        wrapper = V.graph.wrapper_code
        kernel_cache_key = (src_code, kernel_graph_hash)
        if kernel_cache_key in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[kernel_cache_key]
            if npu_config.dump_fx_graph:
                src_code = src_code.replace(str(Placeholder.DESCRIPTIVE_NAME), kernel_name)
                subs_name = kernel_name if config.triton.unique_kernel_names else "triton_"
                src_code = src_code.replace(str(Placeholder.KERNEL_NAME), subs_name)
                if traced_graph_hash:
                    src_code = src_code.replace('TRACED_GRAPH_HASH', traced_graph_hash)
                    src_code = src_code.replace('TRACED_GRAPH_DIR', npu_config.traced_fx_graph_cache)
                else:
                    # Never leave the literal placeholders in inductor_meta.
                    src_code = src_code.replace(
                        ", 'traced_graph_hash': 'TRACED_GRAPH_HASH', "
                        "'traced_graph_dir': 'TRACED_GRAPH_DIR'", "")
        else:
            fused_name = (
                get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )
            npu_extra_name = getattr(kernel, "npu_extra_name", None)
            if npu_extra_name:
                fused_name = "_".join(filter(None, (fused_name, npu_extra_name)))
            kernel_category = get_kernel_category_by_source_code(src_code)[:3]
            kernel_name = _make_triton_kernel_name(
                kernel_category, fused_name, wrapper.next_kernel_suffix()
            )
            # use the original src_code as the key
            wrapper.src_to_kernel[kernel_cache_key] = kernel_name
            subs_name = kernel_name if config.triton.unique_kernel_names else "triton_"

            # DESCRIPTIVE_NAME is used for profiling purposes; it shows the full kernel name
            # even when unique_kernel_names is turned off. Meanwhile, KERNEL_NAME is sometimes set
            # to "triton_" to maximize caching opportunities (when unique_kernel_names = False).
            src_code = src_code.replace(str(Placeholder.DESCRIPTIVE_NAME), kernel_name)
            src_code = src_code.replace(str(Placeholder.KERNEL_NAME), subs_name)
            if traced_graph_hash:
                src_code = src_code.replace('TRACED_GRAPH_HASH', traced_graph_hash)
                src_code = src_code.replace('TRACED_GRAPH_DIR', npu_config.traced_fx_graph_cache)
            elif npu_config.dump_fx_graph:
                # Never leave the literal placeholders in inductor_meta; the
                # tool-off source keeps its stock literals.
                src_code = src_code.replace(
                    ", 'traced_graph_hash': 'TRACED_GRAPH_HASH', "
                    "'traced_graph_dir': 'TRACED_GRAPH_DIR'", "")

            src_code = src_code.replace("#pragma CMT", "#")

            basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")

            compile_wrapper = IndentedBuffer()
            current_device = V.graph.get_current_device_or_throw()
            if isinstance(kernel, NPUComboKernel) and kernel.per_subkernel_blocks:
                kernel.write_member_compile_call(wrapper, compile_wrapper, subs_name, src_code, current_device.type)
            else:
                compile_wrapper.writeline(f"async_compile.triton({subs_name!r}, '''")
                compile_wrapper.splice(src_code, strip=True)
                compile_wrapper.writeline(f"''', device_str='{current_device.type}')")

            metadata_comment = f"# kernel path: {kernel_path}"
            origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
            metadata_comment += "\n" + origins + "\n" + detailed_origins
            # Extra debug message for npu.
            snode_str = ""
            snodes = [node for node in node_schedule if node not in (DisableReduction, EnableReduction)]
            snode_str = f"\n# SchedulerNodes: {snodes}"
            metadata_comment += snode_str + "\n"
            if npu_config.dump_fx_graph:
                from ..lowering import snodes_to_fx
                gm = snodes_to_fx.get(str(snodes), "")
                gm_str = "\n# Graph Module str:\n"
                gm_str += "\n".join([f"# {line}" for line in gm.split("\n")])
                metadata_comment += gm_str + "\n"

            wrapper.define_kernel(
                kernel_name, compile_wrapper.getvalue(), metadata_comment
            )

            # log kernel metadata for offline analysis.
            # E.g. one can find all unaligned inner reduction and check if
            # padding helps with the perf kernel by kernel.
            if metrics.is_metric_table_enabled("kernel_metadata"):
                metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)

        return kernel_name, src_code

    def generate_kernel_code_from_nodes(self, nodes, benchmark_kernel=False, hint_override=None):
        # Scan ALL nodes to locate the template (prologue cast nodes may
        # precede the template node in the schedule).
        template_index = next(
            (i for i, n in enumerate(nodes) if n.is_template()), None
        )
        if template_index is None:
            _, (numel, rnumel) = max(nodes, key=lambda x: int(x.is_reduction())).group
            if npu_config.enable_welford:
                numel = _canonical_group_size(numel)
                rnumel = _canonical_group_size(rnumel)
            node_schedule = self.generate_node_schedule(nodes, numel, rnumel)
            features = SIMDKernelFeatures(node_schedule, numel, rnumel)
            with config.patch("benchmark_kernel", benchmark_kernel):
                _, src_code = self._schedule_source(features, nodes, source_only=True)
        else:
            template_node = nodes[template_index]
            prologue_nodes = nodes[:template_index]
            epilogue_nodes = nodes[template_index + 1:]

            with config.patch("benchmark_kernel", benchmark_kernel):
                src_code = self.codegen_template(
                    template_node, epilogue_nodes,
                    prologue_nodes=prologue_nodes,
                    only_gen_src_code=True,
                )

        src_code = src_code.replace(str(Placeholder.KERNEL_NAME), "triton_")
        return src_code

    def codegen_node(
        self,
        node: Union[scheduler.FusedSchedulerNode, scheduler.SchedulerNode],
        *,
        on_unsupported=None,
    ):
        """
        Given a set of pre-fused nodes, generate a Triton kernel.
        """

        nodes: List[scheduler.SchedulerNode] = node.get_nodes()  # type: ignore[assignment]
        _, (numel, rnumel) = max(nodes, key=lambda x: int(x.is_reduction())).group
        if npu_config.enable_welford:
            numel = _canonical_group_size(numel)
            rnumel = _canonical_group_size(rnumel)

        node_schedule = self.generate_node_schedule(nodes, numel, rnumel)
        schedule_log.debug("Schedule:\n %s", node_schedule)
        return self.codegen_node_schedule(
            SIMDKernelFeatures(node_schedule, numel, rnumel),
            nodes,
            node if is_multi_stream() else None,
            on_unsupported=on_unsupported,
        )

    def can_fuse(self, node1, node2):
        why = WhyNoFuse(node1, node2)
        for node in (node1, node2):
            if node.is_template() and isinstance(
                node.get_template_node(),
                FlexAttentionDispatchTemplateBuffer,
            ):
                why("composite FlexAttention templates do not support fusion")
                return False

        if node1.is_template() and getattr(
            node1.get_template_node(),
            "_npu_flex_attention_template",
            False,
        ):
            # A template's own output value is available directly to its
            # epilogue.  An input produced by a different template requires a
            # load using xindex, which is not part of the template range tree.
            own_buffers = node1.get_buffer_names()
            for buffer_name in node2.used_buffer_names():
                if buffer_name in own_buffers:
                    continue
                scheduler_buffer = self.scheduler.name_to_buf.get(buffer_name)
                if scheduler_buffer is None:
                    continue
                producer = scheduler_buffer.defining_op
                if producer is node1 or not producer.is_template():
                    continue
                if isinstance(producer.get_template_node(), TritonTemplateBuffer):
                    why(
                        "NPU FlexAttention epilogues cannot load another "
                        "Triton template output"
                    )
                    return False

        if npu_config.enable_welford and node1.is_reduction() and not node2.is_template():
            from ..choices import is_welford_epilogue_fusion

            if is_welford_epilogue_fusion(node1, node2):
                _, (numel, rnumel) = node1.group
                _, (consumer_numel, _) = node2.group
                numel, rnumel = map(_canonical_group_size, (numel, rnumel))
                if V.graph.sizevars.statically_known_equals(consumer_numel, numel * rnumel):
                    nodes = [*node1.get_nodes(), *node2.get_nodes()]
                    features = SIMDKernelFeatures(
                        self.generate_node_schedule(nodes, numel, rnumel), numel, rnumel
                    )
                    # Linear codegen uses proven Roots for the complete domain, which
                    # need not match the community flattened tiling.
                    try:
                        self._coordinate_plan(features)
                    except UnsupportedLinearSchedule:
                        pass
                    else:
                        return True

        return super().can_fuse(node1, node2)

    can_fuse_vertical = can_fuse
    can_fuse_horizontal = can_fuse
