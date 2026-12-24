from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

from torch._inductor import config
from torch._inductor.codegen.cuda_combined_scheduling import CUDACombinedScheduling
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.dependencies import MemoryDep
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    BaseScheduling,
    FusedSchedulerNode,
    Scheduler,
    SchedulerNode,
)
from torch.utils._ordered_set import OrderedSet

from ..autotune_process import FusedCATLASSBenchmarkRequest
from .. import config as npu_config
from ..config import log
from .catlass.catlass_scheduling import CATLASSScheduling
from .scheduling import (
    NPUNoLinearTritonScheduling,
    NPUTritonScheduling,
    UnsupportedLinearSchedule,
    _canonical_group_size,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


class NPUCombinedScheduling(CUDACombinedScheduling, TritonScheduling):
    """
    Scheduler for NPU Kernels, which delegates calls as appropriate
    to the CATLASS and Triton Schedulers, which both work for NPU devices
    and use a unified-wrapper for codegen.

    If Scheduling code needs to be specialized for the case of mixed Triton / CATLASS code,
    this would also be the place to do it.

    instead of patch is_triton() function, we make NPUCombinedScheduling extends TritonScheduling
    """
    supports_sub_parent_epilogue = False

    def __init__(self, scheduler: Scheduler | None) -> None:
        BaseScheduling.__init__(self, scheduler)
        self._nolinear_triton_scheduling = NPUNoLinearTritonScheduling(scheduler)
        self._triton_scheduling = NPUTritonScheduling(scheduler)
        self._catlass_scheduling = CATLASSScheduling(scheduler)

    def group_fn(self, sizes):
        return self._triton_scheduling.group_fn(sizes)

    def choose_node_backend(self, node: BaseSchedulerNode) -> BaseScheduling:
        if self._catlass_scheduling.is_catlass_template(node):
            return self._catlass_scheduling
        return self._triton_scheduling

    def can_fuse_vertical(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode):
        if self._catlass_scheduling.can_fuse_vertical(node1, node2):
            return True
        elif self._catlass_scheduling.is_catlass_template(
            node1
        ) or self._catlass_scheduling.is_catlass_template(node2):
            return False
        return self._triton_scheduling.can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode):
        for node in (node1, node2):
            if self._catlass_scheduling.is_catlass_template(node):
                return self._catlass_scheduling.can_fuse_horizontal(
                    node1, node2
                )  # always False at the moment
        return self._triton_scheduling.can_fuse_horizontal(node1, node2)

    def can_fuse_reduction_pair(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # CUDACombinedScheduling asks the NV universal-GEMM scheduler whether the
        # pair carries conflicting epilogue reductions.  NPU never produces NV
        # universal-GEMM templates, so such a conflict cannot exist here.
        return True

    def can_fuse_reduction_epilogue(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # CUDACombinedScheduling returns False for every node that is not an NV
        # universal-GEMM template, which is always the case on NPU.
        return False

    def get_fusion_pair_priority(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> int:
        if not npu_config.enable_welford:
            # Preserve the backend default ordering when the Welford path is
            # disabled.
            return self._triton_scheduling.get_fusion_pair_priority(node1, node2)

        from ..choices import (
            is_same_welford_output_group,
            is_welford_epilogue_fusion,
        )

        # Merge the mean/M2/count siblings first.  Their pointwise consumer can
        # then fuse vertically with the complete Welford reduction.
        if is_same_welford_output_group(node1, node2):
            return 0
        if is_welford_epilogue_fusion(node1, node2):
            return 1
        # Pairs without Welford nodes keep the baseline ordering so unrelated
        # fusion decisions stay identical to the upstream default.
        return self._triton_scheduling.get_fusion_pair_priority(node1, node2)

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
    ):
        if self._catlass_scheduling.is_catlass_template(template_node):
            assert not prologue_nodes  # noqa: S101
            return self._catlass_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes
            )
        else:
            return self._triton_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes
            )

    def _regroup_for_nolinear(self, nodes: Sequence[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        snodes = list(dict.fromkeys(snode for node in nodes for snode in node.get_nodes()))
        use_canonical_group = False
        if npu_config.enable_welford:
            from ..choices import contains_welford_group

            use_canonical_group = contains_welford_group(snodes)
        for snode in snodes:
            group = self._nolinear_triton_scheduling.group_fn(snode._sizes)
            if use_canonical_group:
                group = tuple(_canonical_group_size(size) for size in group)
            snode.group = (snode.group[0], group)
        return snodes

    def _split_nolinear_nodes(self, snodes: Sequence[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        # Fusion was accepted with linear scheduling groups. Revalidate it with the
        # fallback backend after rebuilding scalar groups from merged loops.
        assert self.scheduler is not None
        snodes = self.scheduler.topological_sort_schedule(list(snodes))
        groups: list[BaseSchedulerNode] = []
        backend = self._nolinear_triton_scheduling
        for snode in snodes:
            if groups:
                previous = groups[-1]
                vertical = bool(previous.get_operation_names() & snode.ancestors)
                can_fuse = backend.can_fuse_vertical if vertical else backend.can_fuse_horizontal
                if can_fuse(previous, snode):
                    groups[-1] = FusedSchedulerNode.fuse(previous, snode)
                    continue
            groups.append(snode)
        return groups

    def _codegen_nolinear_groups(self, node: BaseSchedulerNode, groups: Sequence[BaseSchedulerNode]) -> None:
        assert self.scheduler is not None
        scheduler = self.scheduler
        # Preserve buffers needed outside the original fused node, then compute
        # last uses at the new kernel boundaries (including aliases/mutations).
        future_used_buffers = OrderedSet(
            scheduler.mutation_real_name.get(name, name)
            for name in node.used_or_aliased_buffer_names()
        ) - node.last_usage
        for group in reversed(groups):
            group.set_last_usage(future_used_buffers, scheduler.mutation_real_name)
            future_used_buffers.update(group.last_usage)
            for snode in group.get_nodes():
                scheduler.name_to_fused_node[snode.get_name()] = group

        # The outer scheduler queued all of node.last_usage before entering
        # codegen.  Each subkernel must free only its own last uses instead.
        scheduler.buffer_names_to_free.difference_update(node.last_usage)
        # Keep current_node as the original entry in scheduler.nodes: wrapper
        # memory planning uses its position in that list for allocations/frees.
        for group in groups:
            scheduler.buffer_names_to_free.update(group.last_usage)
            self._nolinear_triton_scheduling.codegen_node(group)
            scheduler.available_buffer_names.update(group.get_buffer_names())
            scheduler.completed_operations.update(group.get_operation_names())

    def _codegen_upstream(self, original_node: BaseSchedulerNode, reason: str) -> None:
        """Generate from original nodes without entering linear codegen.

        The caller restores coordinate changes and discards attempt-local
        resources before handoff. Upstream LoopBody optimizations may remain;
        upstream codegen creates a new kernel and binds its indices anew.
        Regrouping changes scheduler groups/lifetimes, not the model FX graph.
        """
        log.debug("upstream codegen for node %s: %s", original_node, reason)
        snodes = self._regroup_for_nolinear([original_node])
        groups = self._split_nolinear_nodes(snodes)
        return self._codegen_nolinear_groups(original_node, groups)

    def _prefer_community_simt(self, nodes: Sequence[SchedulerNode]) -> bool:
        # Preserve a flat indirect read before linear codegen splits auxiliary div/mod
        # projections into separate Roots. A scalar group size loses the rank.
        if not npu_config.is_ascend950 or not any(
            isinstance(dep, MemoryDep) and dep.is_indirect()
            for node in nodes for dep in node.read_writes.reads
        ):
            return False
        for node in nodes:
            if node.is_template() or node.is_reduction():
                return False
            spatial, _ = node.get_ranges()
            if sum(size != 1 for size in spatial) != 1:
                return False

        # A performance preference must preserve fusion and Grid1D. Probe
        # with the original loop bodies and restore groups on either outcome.
        with self._upstream_kernel_groups(nodes) as groups:
            if len(groups) != 1:
                return False
            group = groups[0]
            _, (numel, rnumel) = group.group
            backend = self._nolinear_triton_scheduling
            schedule = backend.generate_node_schedule(group.get_nodes(), numel, rnumel)
            coalesce = group.get_coalesce_analysis() if config.triton.coalesce_tiling_analysis else None
            tiling = backend.select_tiling(schedule, numel, rnumel, coalesce)
            return "y" not in tiling and "z" not in tiling

    def codegen_node(self, node: FusedSchedulerNode | SchedulerNode):
        if self._prefer_community_simt(node.get_nodes()):
            return self._nolinear_triton_scheduling.codegen_node(node)
        return self._triton_scheduling.codegen_node(
            node, on_unsupported=partial(self._codegen_upstream, node)
        )

    def benchmark_fused_nodes(self, nodes):
        if self._prefer_community_simt(nodes):
            return self._nolinear_triton_scheduling.benchmark_fused_nodes(nodes)
        try:
            return self._triton_scheduling.benchmark_fused_nodes(nodes)
        except UnsupportedLinearSchedule:
            log.debug(
                "Linear plan rejected while benchmarking nodes %s, using upstream scheduling",
                {n.get_name() for n in nodes},
                exc_info=True,
            )
        with self._upstream_kernel_groups(nodes) as groups:
            if len(groups) != 1:
                # A split kernel is not the fused candidate being benchmarked.
                return float("inf"), ""
            return self._nolinear_triton_scheduling.benchmark_fused_nodes(groups[0].get_nodes())

    @contextmanager
    def _upstream_kernel_groups(self, nodes):
        snodes = list(dict.fromkeys(snode for node in nodes for snode in node.get_nodes()))
        original_groups = [(snode, snode.group) for snode in snodes]
        try:
            self._regroup_for_nolinear(nodes)
            yield self._split_nolinear_nodes(snodes)
        finally:
            for snode, group in original_groups:
                snode.group = group

    def benchmark_codegened_module(self, module):
        if isinstance(module, FusedCATLASSBenchmarkRequest):
            return module.benchmark()
        return self._triton_scheduling.benchmark_codegened_module(module)

    def generate_kernel_code_from_nodes(self, nodes, benchmark_kernel=False, hint_override=None):
        if self._catlass_scheduling.is_catlass_template(nodes[0]):
            return self._catlass_scheduling.generate_kernel_code_from_nodes(
                nodes, benchmark_kernel, hint_override
            )
        if self._prefer_community_simt(nodes):
            return self._nolinear_triton_scheduling.generate_kernel_code_from_nodes(
                nodes, benchmark_kernel, hint_override
            )
        try:
            return self._triton_scheduling.generate_kernel_code_from_nodes(
                nodes, benchmark_kernel, hint_override
            )
        except UnsupportedLinearSchedule as error:
            with self._upstream_kernel_groups(nodes) as groups:
                if len(groups) != 1:
                    raise UnsupportedLinearSchedule("source request requires one upstream kernel") from error
                return self._nolinear_triton_scheduling.generate_kernel_code_from_nodes(
                    groups[0].get_nodes(), benchmark_kernel, hint_override
                )

    def codegen_combo_kernel(self, node) -> None:
        self._triton_scheduling.codegen_combo_kernel(node, codegen_member=self.codegen_node)
