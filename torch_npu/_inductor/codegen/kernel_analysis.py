import dataclasses
import sympy
from torch._inductor import ir
from torch._inductor.virtualized import V
from .. import config as npu_config
from .axis_analysis import NPUAxisAnalyzer
from .access_facts import (
    CannotPlanAccess, collect_access_facts, collect_indirect_dependencies,
    collect_reduction_facts,
)
from .codegen_contracts import (
    AccessPlan, AnalysisDiagnostic,
    ReductionLayout,
    ReductionPlan, ValueLayout,
)


class CannotPlanReduction(ValueError):
    def __init__(self, stage, reason):
        self.diagnostic = AnalysisDiagnostic("UNSUPPORTED", stage, reason)
        super().__init__(reason)


ORDINARY_REDUCTION_KINDS = frozenset({"sum", "prod", "min", "max", "any", "xor_sum"})


def reduction_acc_dtype(dtype, *, upcast_low_precision=True):
    """Match the community Triton accumulator type without querying V.graph."""
    import torch
    from torch._prims_common import is_integer_dtype

    if is_integer_dtype(dtype) and dtype.is_signed and dtype.itemsize <= 4:
        return torch.int32
    if upcast_low_precision and dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _reduction_axis_order(axes, reduction_axes):
    if (
        len(set(axes)) != len(axes)
        or len(set(reduction_axes)) != len(reduction_axes)
        or not set(reduction_axes) <= set(axes)
    ):
        raise CannotPlanReduction(
            "value_layout", "reduction axes must be unique members of the value layout"
        )
    kept = tuple(a for a in axes if a not in reduction_axes)
    # An ordered, contiguous R group can collapse in place at any position.
    start = axes.index(reduction_axes[0])
    if axes[start:start + len(reduction_axes)] == tuple(reduction_axes):
        return kept, axes, start
    return kept, kept + tuple(reduction_axes), len(kept)


class IndexAnalysis:
    collect_access_facts = staticmethod(collect_access_facts)

    def __init__(self, var_ranges, root_bindings, root_plans, value_layout, sizevars):
        """Bind the installed body's coordinates to the planned Roots in order."""
        roots = {r.axis_id: r for r in root_plans}
        bindings = dict(root_bindings)
        bound_ids = set(bindings.values())
        if tuple(bindings[var] for var in var_ranges) != tuple(
            axis for axis in roots if axis in bound_ids
        ):
            raise CannotPlanAccess(
                "root_binding",
                "Root bindings must preserve the proven new-body axis order",
            )
        self.layout = dataclasses.replace(
            value_layout,
            shape=tuple(sympy.sympify(size) for size in value_layout.shape),
        )
        self.bindings = bindings
        self.roots = roots
        self.replacements = {var: roots[axis].index for var, axis in bindings.items()}
        self.root_ranges = {r.index: r.extent for r in roots.values()}
        self.analyzer = NPUAxisAnalyzer(sizevars)
        self._bound_addresses = {}

    def _bind_address(self, address, opaque):
        key = (address, opaque)
        if key not in self._bound_addresses:
            self._bound_addresses[key] = self.analyzer.analyze_expression(
                address.xreplace(self.replacements), self.root_ranges, opaque_symbols=opaque
            ).rewritten
        return self._bound_addresses[key]

    def plan_bound_access(self, fact):
        layout = self.layout
        bindings = self.bindings
        if layout.region_id != fact.key.region_id:
            raise CannotPlanAccess("value_layout", "layout region/axes differ from this body")
        if fact.key.kind == "store_reduction":
            projection = layout.result_projection
            layout = dataclasses.replace(
                layout,
                phase="post",
                axes=tuple(layout.axes[i] for i in projection),
                shape=tuple(layout.shape[i] for i in projection),
                result_projection=tuple(range(len(projection))),
            )
        elif fact.key.kind == "load_seed":
            # Seed loads have an explicit scalar ABI; broadcasting seed values
            # is not interchangeable with the RNG consumer's counter layout.
            layout = dataclasses.replace(
                layout, axes=(), shape=(), result_projection=()
            )
        replacements = self.replacements
        opaque = tuple(item.symbol for item in fact.key.indirect)
        address = self._bind_address(fact.key.address, opaque)
        indirect = {item.symbol: item for item in fact.key.indirect}
        access_symbols = fact.key.address.free_symbols.intersection(indirect)
        for scope in fact.key.masks:
            for ref in (scope.predicate, scope.other):
                access_symbols.update(ref.indirect_symbols)
        # AccessKey also retains the stored value's provenance. A gather's
        # reduction lanes do not become dependencies of its output address.
        access_indirect = collect_indirect_dependencies(access_symbols, indirect, opaque)
        used = {axis for var, axis in bindings.items() if fact.key.address.has(var)}
        for symbol in access_indirect:
            item = indirect[symbol]
            used.update(bindings[var] for var in item.source.coordinates)
            used.update(bindings[var] for var in bindings if item.size.has(var))
        for scope in fact.key.masks:
            used.update(
                bindings[var]
                for ref in (scope.predicate, scope.other)
                for var in ref.coordinates
            )
        if fact.key.masks:
            # A semantic predicate can already be represented in canonical
            # value shape by its producer. Preserve all predicate lanes in
            # the shared value layout.
            used.update(layout.axes)
        if access_indirect:
            # Opaque index values are produced in the value layout. Keep
            # their lanes in that layout through address and mask emission.
            used.update(layout.axes)
        if fact.key.kind in ("store", "store_reduction"):
            # Preserve per-lane writes, especially repeated-address atomics.
            # A reduction store receives its already-projected result value.
            used.update(layout.axes)
        omitted = set(self.layout.axes) - set(layout.axes)
        if omitted.intersection(used):
            raise CannotPlanAccess(
                "reduction_store",
                "reduction output address depends on a reduced value axis",
            )
        present = tuple(axis for axis in layout.axes if axis in used)

        def bind_value(ref):
            return dataclasses.replace(
                ref,
                value=ref.value.xreplace(replacements)
                if ref.kind == "index"
                else ref.value,
                coordinates=tuple(replacements[var] for var in ref.coordinates),
            )

        # Bind captured addresses and scopes to the Roots used by codegen
        # so upfront validation uses the same coordinate identities.
        key = dataclasses.replace(
            fact.key,
            address=address,
            masks=tuple(
                dataclasses.replace(
                    scope,
                    predicate=bind_value(scope.predicate),
                    other=bind_value(scope.other),
                )
                for scope in fact.key.masks
            ),
            indirect=tuple(
                dataclasses.replace(
                    item,
                    source=bind_value(item.source),
                    size=item.size.xreplace(replacements),
                )
                for item in fact.key.indirect
            ),
        )
        return AccessPlan(key, present, layout)


class ReductionAnalysis:
    collect_reduction_facts = staticmethod(collect_reduction_facts)

    @staticmethod
    def elidable_spatial_masks(plans, nodes, masks, store_masks):
        """Intersect observable guards along each scheduled reduction's consumers.

        Fusion has already checked forwarding and mutation dependencies. The
        coordinate plan preserves S/R roles, and reduction admission excludes
        masked collectives, dot and sort. Scalar operations
        preserve rows, with side effects and opaque assembly checked below.
        """
        groups = {}
        for name, plan in plans.items():
            groups.setdefault(plan.fact.node_name, set()).add(name)
        result = {}
        for names in groups.values():
            removable = set(masks)
            for node in nodes:
                name = node.get_name()
                if name not in names and names.isdisjoint(node.ancestors):
                    continue
                removable.intersection_update(store_masks[name])
                # Explicit assertions and opaque assembly can observe padding
                # independently of the node's memory writes.
                if (
                    node.has_side_effects()
                    or node._body.indirect_vars
                    or node._body.has_op("inline_asm_elementwise")
                ):
                    removable.clear()
            rows = tuple(mask for mask in masks if mask in removable)
            result.update((name, rows) for name in names)
        return result

    @classmethod
    def plan_schedule(cls, features, coordinate, execution, sizevars, upcast_low_precision):
        if not coordinate.kernel_ranges[1]:
            return {}
        regions = {mapping.node_name: mapping.region_id for mapping in coordinate.node_maps}
        nodes = [node for node in features.scheduler_nodes() if node.is_reduction()]
        facts = cls.collect_schedule_facts(nodes, regions, sizevars, V.graph.get_dtype)
        groups = {}
        seen = set()
        for fact in facts:
            if fact.node_name in seen:
                raise CannotPlanReduction("site", "expected one collective in the reduction node")
            seen.add(fact.node_name)
            groups.setdefault(fact.output_group or fact.node_name, []).append(fact)

        plans = {}
        for members in groups.values():
            fact = members[0]
            region = dataclasses.replace(execution, region_id=fact.region_id)
            bindings = dict(zip(
                (var for var, _ in fact.ranges),
                (root.axis_id for root in region.roots), strict=True,
            ))
            plan = cls.plan_group(
                members,
                region,
                bindings,
                sizevars,
                upcast_low_precision=upcast_low_precision,
            )
            # Explicit analysis layouts can request a permutation. The Triton
            # emitter only reshapes the actual tile and cannot perform that move.
            layout = plan.layout
            if layout.permutation != tuple(range(len(layout.input_layout.axes))):
                raise CannotPlanReduction("value_layout", "R packing requires a permutation")
            if (
                len(layout.reduction_roots) > 1 and not layout.is_trailing
                and plan.algorithm not in ("whole_reduce", "lane_accumulate_then_reduce")
            ):
                raise CannotPlanReduction("value_layout", "non-trailing multi-R requires ordinary reduction")
            plans.update((member.node_name, plan) for member in members)
        return plans

    @staticmethod
    def collect_schedule_facts(nodes, regions, sizevars, get_dtype):
        """Resolve the existing lowering's multi-output marker inside this scope."""
        from ..choices import _WELFORD_OUTPUT_GROUP

        facts, groups = [], {}
        for node in nodes:
            node_facts = collect_reduction_facts(
                node._body,
                node.get_name(),
                regions[node.get_name()],
                sizevars,
                get_dtype,
            )
            marker = getattr(node.node, _WELFORD_OUTPUT_GROUP, None)
            for fact in node_facts:
                if marker is not None and fact.kind.startswith("welford"):
                    if len(node_facts) != 1 or not isinstance(
                        node.node.data, ir.WelfordReduction
                    ):
                        raise CannotPlanReduction(
                            "output_group",
                            "Welford marker must identify one actual Welford IR operation",
                        )
                    fact = dataclasses.replace(
                        fact, output_index=node.node.data.output_index
                    )
                    groups.setdefault(marker, []).append(len(facts))
                facts.append(fact)
        for positions in groups.values():
            group = (min(facts[i].node_name for i in positions), len(positions))
            for i in positions:
                facts[i] = dataclasses.replace(facts[i], output_group=group)
        return tuple(facts)

    @staticmethod
    def for_region(candidate, *, input_layout=None):
        """Pack value dimensions using Root roles, without changing coordinates."""
        default_layout = candidate.value_layout
        layout = default_layout if input_layout is None else input_layout
        roots = {r.axis_id: r for r in candidate.roots}
        reduction = tuple(r.axis_id for r in candidate.roots if r.role == "reduction")
        if not reduction:
            raise CannotPlanReduction(
                "reduction_domain", "no reduction Root is present"
            )
        kept, packed_axes, reduction_dim = _reduction_axis_order(layout.axes, reduction)
        if input_layout is not None:
            if layout.region_id != candidate.region_id or set(layout.axes) != set(default_layout.axes):
                raise CannotPlanReduction(
                    "value_layout", "input layout must describe the same region and vector Roots"
                )
            if len(layout.axes) != len(layout.shape) or any(
                sympy.sympify(shape) != roots[axis].vector_block
                for axis, shape in zip(layout.axes, layout.shape)
            ):
                raise CannotPlanReduction("value_layout", "input tile shape differs from execution blocks")
            if layout.result_projection != tuple(layout.axes.index(a) for a in kept):
                raise CannotPlanReduction(
                    "value_layout", "result projection must retain only spatial value axes"
                )
        seen_r = False
        for root in candidate.loop_order:
            if roots[root].role == "reduction":
                seen_r = True
            elif seen_r:
                raise CannotPlanReduction(
                    "completion_scope",
                    "spatial tile loops must enclose all reduction traversal",
                )
        shape = dict(zip(layout.axes, map(sympy.sympify, layout.shape)))
        result = ValueLayout(
            layout.region_id,
            "post",
            kept,
            tuple(shape[a] for a in kept),
            tuple(range(len(kept))),
        )
        return ReductionLayout(
            layout,
            tuple(r.axis_id for r in candidate.roots if r.role == "spatial"),
            reduction,
            tuple(layout.axes.index(axis) for axis in packed_axes),
            reduction_dim,
            result,
        )

    @staticmethod
    def plan_reduction(
        fact,
        candidate,
        root_bindings,
        sizevars,
        *,
        upcast_low_precision,
        input_layout=None,
    ):
        """Validate collective inputs, logical coordinates and execution coverage."""
        import torch

        if type(upcast_low_precision) is not bool:
            raise CannotPlanReduction(
                "dtype", "precision policy must be an explicit boolean"
            )

        layout = ReductionAnalysis.for_region(
            candidate, input_layout=input_layout
        )
        if fact.region_id != layout.input_layout.region_id:
            raise CannotPlanReduction(
                "region", "reduction and input layout belong to different regions"
            )
        if fact.masks:
            raise CannotPlanReduction(
                "masked_collective",
                "conditional collective requires a uniform completion proof",
            )
        roots = {r.axis_id: r for r in candidate.roots}
        bindings = dict(root_bindings)
        if set(bindings) != dict(fact.ranges).keys() or tuple(
            bindings[v] for v, _ in fact.ranges
        ) != tuple(roots):
            raise CannotPlanReduction(
                "root_binding", "bind the complete new-body domain in proven Root order"
            )
        analyzer = NPUAxisAnalyzer(sizevars)
        if any(
            not analyzer._known(sympy.Eq(extent, roots[bindings[v]].extent))
            for v, extent in fact.ranges
        ):
            raise CannotPlanReduction(
                "root_binding", "new-body extents differ from Root extents"
            )
        if tuple(bindings[v] for v in fact.reduction_vars) != layout.reduction_roots:
            raise CannotPlanReduction(
                "reduction_domain",
                "new-body R roles differ from the Root reduction domain",
            )
        inputs = fact.inputs
        coverage = (
            "whole"
            if all(roots[a].traversal == "whole" for a in layout.reduction_roots)
            else "loop"
        )
        validity = []
        for root in candidate.roots:
            validity.append(root.index < root.extent)
            if root.program_block is not None:
                validity.append(root.index < (root.program_id + 1) * root.program_block)
        kind = fact.kind
        ordinary = ORDINARY_REDUCTION_KINDS
        arg = kind in {
            "argmax",
            "argmin",
            "argmax_value",
            "argmin_value",
            "argmax_with_value",
            "argmin_with_value",
        }
        if (
            kind not in ordinary
            and not arg
            and kind not in ("welford_reduce", "welford_combine", "scan")
        ):
            raise CannotPlanReduction(
                "algorithm", f"unmapped reduction operation: {kind}"
            )
        if not fact.source_dtypes or not fact.dtypes:
            raise CannotPlanReduction("dtype", "reduction dtype is missing")
        dtype = getattr(torch, fact.source_dtypes[0].removeprefix("torch."))
        # Community reduction() explicitly promotes small floating values
        # before calling the accumulator helper, even if load upcasting is
        # disabled. scan() uses only the configured compute-type upcast.
        acc_dtype = str(
            reduction_acc_dtype(
                dtype, upcast_low_precision=upcast_low_precision or fact.kind != "scan"
            )
        )
        if kind in ordinary:
            if len(inputs) != 1:
                raise CannotPlanReduction(
                    "arity", "ordinary reduction expects one value"
                )
            algorithm = (
                "whole_reduce" if coverage == "whole" else "lane_accumulate_then_reduce"
            )
            outputs = ("value",)
        elif arg:
            if len(inputs) not in (1, 2):
                raise CannotPlanReduction(
                    "arity", "arg reduction expects value and optional logical index"
                )
            algorithm = "logical_argreduce"
            outputs = (
                ("value", "index")
                if kind.endswith("_with_value")
                else (("value",) if kind.endswith("_value") else ("index",))
            )
        elif kind == "scan":
            if len(inputs) != len(fact.dtypes):
                raise CannotPlanReduction(
                    "scan_callback",
                    "scan requires one dtype per input component",
                )
            # A tile stream must follow logical lexicographic R order. If an
            # inner R is tiled, each outer R must contribute at most one lane.
            for i, axis in enumerate(layout.reduction_roots):
                execution = roots[axis]
                block = execution.vector_block
                if not any(roots[outer].vector_block != 1 for outer in layout.reduction_roots[:i]):
                    continue
                if execution.traversal == "loop" and not analyzer._known(block >= execution.extent):
                    raise CannotPlanReduction(
                        "scan_order", "inner-R tiles interleave multiple outer-R lanes"
                    )
                if not analyzer._known(sympy.Eq(block, execution.extent)):
                    raise CannotPlanReduction(
                        "scan_order", "packed inner-R padding would enter a later valid prefix"
                    )
            if tuple(
                a for a in candidate.loop_order if a in layout.reduction_roots
            ) != tuple(
                a for a in layout.reduction_roots if roots[a].traversal != "whole"
            ):
                raise CannotPlanReduction(
                    "scan_order", "R tile traversal differs from logical order"
                )
            algorithm = "ordered_associative_scan"
            outputs = tuple(f"value_{i}" for i in range(len(inputs)))
        else:
            if not dtype.is_floating_point:
                raise CannotPlanReduction("dtype", "Welford requires floating state")
            outputs = ("mean", "m2", "weight")
            if kind == "welford_combine":
                if len(inputs) != 3:
                    raise CannotPlanReduction(
                        "arity", "Welford combine requires mean/m2/weight inputs"
                    )
                if coverage == "whole":
                    raise CannotPlanReduction(
                        "welford_combine", "persistent Welford combine uses community fallback"
                    )
                algorithm = (
                    "weighted_online_two_pass" if npu_config.enable_welford_two_pass
                    else "weighted_online_raw_moments"
                )
            else:
                if len(inputs) != 1:
                    raise CannotPlanReduction(
                        "arity", "Welford reduce requires one sample value"
                    )
                if coverage == "whole":
                    algorithm = (
                        "npu_centered_two_pass" if npu_config.enable_welford_two_pass
                        else "npu_raw_moments"
                    )
                else:
                    algorithm = (
                        "online_welford_two_pass" if npu_config.enable_welford_two_pass
                        else "online_welford_raw_moments"
                    )
        return ReductionPlan(
            fact=fact,
            layout=layout,
            coverage=coverage,
            validity=tuple(validity),
            algorithm=algorithm,
            accumulation_dtypes=(
                tuple(
                    str(
                        reduction_acc_dtype(
                            getattr(torch, d.removeprefix("torch.")),
                            upcast_low_precision=upcast_low_precision,
                        )
                    )
                    for d in fact.dtypes
                )
                if kind == "scan"
                else (acc_dtype,) * (3 if kind.startswith("welford") else 1)
            ),
            output_components=outputs,
        )

    @staticmethod
    def plan_group(
        facts,
        candidate,
        root_bindings,
        sizevars,
        *,
        upcast_low_precision,
        input_layout=None,
    ):
        """One plan for a lowering-marked Welford group, with all member sites."""
        if not facts:
            raise CannotPlanReduction("output_group", "empty reduction group")
        first = facts[0]
        members = ()
        if first.output_group is not None or len(facts) > 1:
            names = {f.node_name for f in facts}
            expected = (min(names), len(facts))
            if (
                len(names) != len(facts)
                or not first.kind.startswith("welford")
                or any(
                    f.output_group != expected
                    or f.kind != first.kind
                    or f.region_id != first.region_id
                    or f.dtypes != first.dtypes
                    or f.source_dtypes != first.source_dtypes
                    or f.ranges != first.ranges
                    or f.reduction_vars != first.reduction_vars
                    for f in facts
                )
            ):
                raise CannotPlanReduction(
                    "output_group",
                    "only one explicit consistent Welford output group can share a plan",
                )
            indices = [f.output_index for f in facts]
            if any(i not in (0, 1, 2) for i in indices) or len(set(indices)) != len(
                indices
            ):
                raise CannotPlanReduction(
                    "output_group", "Welford output slots must be distinct"
                )
            members = tuple(
                sorted((f.node_name, f.site, f.output_index) for f in facts)
            )
        plan = ReductionAnalysis.plan_reduction(
            first,
            candidate,
            root_bindings,
            sizevars,
            upcast_low_precision=upcast_low_precision,
            input_layout=input_layout,
        )
        return dataclasses.replace(plan, members=members)
