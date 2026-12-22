"""Read access semantics from a recaptured LoopBody without executing it."""

import enum
import functools
import struct
from typing import NamedTuple

import sympy
import torch
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch.utils._sympy.functions import Identity

from .axis_analysis import NPUAxisAnalyzer
from .codegen_contracts import (
    AccessFact,
    AccessKey,
    AccessValue,
    AnalysisDiagnostic,
    IndirectAccess,
    MaskScope,
    ReductionFact,
)


class CannotPlanAccess(ValueError):
    def __init__(self, stage, reason):
        self.diagnostic = AnalysisDiagnostic("UNSUPPORTED", stage, reason)
        super().__init__(reason)


_MASK_OPS = {
    "ge", "gt", "le", "lt", "eq", "ne", "and_", "or_",
    "logical_and", "logical_or", "logical_xor", "logical_not",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
}
_INDEX_DTYPES = (torch.int32, torch.int64, torch.bool)


class AxisStride(enum.Enum):
    """Address change for one step along an axis with all other axes fixed."""

    BROADCAST = "B"
    CONTIGUOUS = "C"
    STRIDED = "S"
    SPECIAL = "N"  # Projected, nonlinear or reversed.
    UNKNOWN = "U"  # Indirect dependency or insufficient stride information.


class AccessStrides(NamedTuple):
    kinds: dict[sympy.Symbol, AxisStride]
    strides: dict[sympy.Symbol, sympy.Expr]
    # Only a direct affine address can establish a complete stride order.
    affine: bool
    indirect_axes: frozenset[sympy.Symbol] | None


# 1. Use each binding's producer, enclosing masks and bound in the coordinate
#    map. A recaptured body can rename both index keys and indirect symbols.
# 2. Bind the resulting coordinates to Roots by position. A producer or bound
#    using an earlier indirect inherits its dependencies in capture order.
def bind_indirect_axes(mapping, variables, installed_symbols):
    coordinates = mapping.new_iter_vars + mapping.new_reduce_vars
    roots = dict(zip(coordinates, variables))
    indexing = dict(mapping.indexing)
    dependencies = {}
    result = {}
    for binding, installed in zip(mapping.indirect_bindings, installed_symbols, strict=True):
        symbols = set(binding.size.rewritten.free_symbols)
        for name in binding.source_index_names:
            symbols.update(indexing[name].rewritten.free_symbols)
        axes = {roots[s] for s in symbols if s in roots}
        for parent in symbols.intersection(dependencies):
            axes.update(dependencies[parent])
        dependencies[binding.symbol] = frozenset(axes)
        result[installed] = dependencies[binding.symbol]
    return result


# 1. A varying indirect base or coefficient obscures just the affected axis.
# 2. A projected, nonlinear or reversed axis is special. An absent axis is
#    broadcast only after ruling out dependencies through the address.
# 3. Prove unit and larger strides from existing shape facts, without hints.
def _axis_stride(axis, coeffs, nonlinear, indirect, dependencies, analyzer):
    if axis in dependencies:
        return AxisStride.UNKNOWN
    for term in nonlinear:
        if term.has(axis):
            if not term.free_symbols.isdisjoint(indirect):
                return AxisStride.UNKNOWN
            return AxisStride.SPECIAL
    stride = coeffs.get(axis, sympy.S.Zero)
    if stride == 0:
        return AxisStride.BROADCAST
    if stride == 1:
        return AxisStride.CONTIGUOUS
    if stride.is_integer is not True:
        return AxisStride.UNKNOWN
    if analyzer._known(stride > 1):
        return AxisStride.STRIDED
    if stride.is_negative:
        return AxisStride.SPECIAL
    if analyzer._known(sympy.Eq(stride, 1)):
        return AxisStride.CONTIGUOUS
    if analyzer._known(sympy.Eq(stride, 0)):
        return AxisStride.BROADCAST
    return AxisStride.UNKNOWN


# 1. Classify each requested Root independently for this load or store.
#    Only indirect values referenced by its address affect the result.
# 2. Unwrap Identity on an analysis copy and keep the original address for
#    emission. Retain affine coefficients for stride ordering.
def analyze_access_strides(index, variables, indirect_axes, analyzer):
    address = sympy.sympify(index)
    if address.has(Identity):
        address = address.replace(Identity, lambda value: value)
    indirect = address.free_symbols.intersection(indirect_axes)
    dependencies = frozenset().union(*(indirect_axes[s] for s in indirect))
    coeffs = sympy.expand_mul(address).as_coefficients_dict(*variables, *indirect)
    nonlinear = [term for term in coeffs if term != 1 and term not in variables]
    strides = {var: coeffs[var] for var in variables if var in coeffs}
    kinds = {
        var: _axis_stride(var, coeffs, nonlinear, indirect, dependencies, analyzer)
        for var in variables
    }
    return AccessStrides(
        kinds,
        strides,
        not nonlinear and all(c.is_integer is True for c in coeffs.values()),
        dependencies if indirect else None,
    )


# Resolve indices in the installed body, including recaptured get_index calls.
# Reading indexing_exprs keeps this analysis independent of body replay.
def _captured_index(body, value):
    if not isinstance(value, torch.fx.Node) or value.op != "call_module":
        return None
    fn = body.submodules.get(value.target)
    if getattr(fn, "__self__", None) is body and getattr(fn, "__func__", None) is LoopBody.get_index:
        return body.indexing_exprs[value.args[0]]
    return None


# Only call_method nodes represent operations of the LoopBody handler.
def _is_method(node, *targets):
    return isinstance(node, torch.fx.Node) and node.op == "call_method" and node.target in targets


# Only integer constants and captured indices can bound a segment. A load
# addressed by R supplies data and cannot prove a boundary.
def _interval_operand(body, op):
    if not _is_method(op, "constant", "index_expr") or op.args[2] not in (torch.int32, torch.int64):
        return None
    value = op.args[1]
    if op.target == "constant":
        return sympy.Integer(value) if isinstance(value, (int, sympy.Integer)) else None
    return _captured_index(body, value)


# 1. Accept R >= start, R < end, or both in either order. Conjunctions and
#    nested masked scopes impose the same pair of bounds on a load.
# 2. An omitted bound is the corresponding edge of the logical R domain.
# 3. Boundaries may depend on shape symbols, never on a loop coordinate.
def _reduction_interval(body, r, *terms):
    if len(terms) == 1 and _is_method(terms[0], "and_", "logical_and", "bitwise_and"):
        terms = terms[0].args[1:]
    bounds = {}
    for term in terms:
        if not _is_method(term, "ge", "lt") or term.target in bounds:
            return None
        if _interval_operand(body, term.args[1]) != r:
            return None
        bound = _interval_operand(body, term.args[2])
        if bound is None or not bound.free_symbols.isdisjoint(body.var_ranges):
            return None
        bounds[term.target] = bound
    return bounds.get("ge", sympy.S.Zero), bounds.get("lt", body.var_ranges[r])


# Follow the returned value through its enclosing masks. Only a direct load
# with at most one lower and one upper bound can witness an interval.
def _masked_load_interval(body, r, value):
    predicates = []
    while isinstance(value, torch.fx.Node) and value.op == "call_module":
        if value.target not in body.subblocks or len(predicates) == 2:
            return None
        predicates.append(value.args[0])
        value = body.subblocks[value.target].graph.output_node().args[0]
    if not predicates or not _is_method(value, "load"):
        return None
    return _reduction_interval(body, r, *predicates)


# A segmented reduction input selects one load per logical R position.
# The proof depends on the input. ReductionAnalysis checks the operation,
# number of arguments and dtypes when it plans the reduction.
# 1. Follow the reduced value through casts and a chain of where operations.
#    A separate logical R index carries no data. Other tuples require a
#    separate partition proof for each component.
# 2. Each arm, including the final else, returns one masked load. Count load
#    sites even when addresses coincide. Each selected arm must read over
#    exactly its where interval.
# 3. The nonempty half-open intervals must partition [0, R) exactly. A tail
#    check, a gap, an overlap or an unknown boundary cannot establish this.
def has_segmented_reduction_input(body: LoopBody, analyzer: NPUAxisAnalyzer) -> bool:
    if len(body.reduce_vars) != 1 or len(body.subblocks) < 2:
        return False
    reductions = body.root_block.graph.find_nodes(op="call_method", target="reduction")
    if len(reductions) != 1:
        return False
    (r,) = body.reduce_vars
    value = reductions[0].args[4]
    if isinstance(value, (tuple, list)):
        if len(value) == 2 and _interval_operand(body, value[1]) == r:
            value = value[0]
        elif len(value) == 1:
            (value,) = value
        else:
            return False
    while _is_method(value, "to_dtype"):
        value = value.args[1]

    intervals = {}
    while True:
        is_select = _is_method(value, "where")
        arm = value.args[2] if is_select else value
        interval = _masked_load_interval(body, r, arm)
        if interval is None:
            return False
        if is_select and _reduction_interval(body, r, value.args[1]) != interval:
            return False
        start, end = interval
        if start in intervals or not analyzer._known(start < end):
            return False
        intervals[start] = end
        if not is_select:
            break
        value = value.args[3]

    if len(intervals) < 2 or len(intervals) != len(body.memory_usage[MemoryUsageType.LOAD]):
        return False
    cursor = sympy.S.Zero
    while cursor in intervals:
        cursor = intervals.pop(cursor)
    return not intervals and cursor == body.var_ranges[r]


def has_simple_indirect_sum(body: LoopBody) -> bool:
    """Match the linear kernel's SIMT heuristic within one root block."""
    if not body.indirect_vars:
        return False
    for op in body.root_block.graph.nodes:
        if op.op != "call_method" or op.target != "reduction" or op.args[3] != "sum":
            continue
        value = op.args[4]
        if not isinstance(value, torch.fx.Node):
            continue
        # Match a load or one add/mul with a load operand. Looking through a
        # cast, a masked block or a fused producer would narrow the MIX search.
        operands = (value,)
        if value.op == "call_method" and value.target in ("add", "mul"):
            operands = value.all_input_nodes
        for operand in operands:
            if operand.op != "call_method" or operand.target != "load":
                continue
            address = body.indexing_exprs[operand.args[2].args[0]]
            if address.free_symbols.intersection(body.indirect_vars):
                return True
    return False


def collect_indirect_dependencies(symbols, available, opaque):
    """Close indirect dependencies through both value producers and bounds."""
    used = set(symbols)
    pending = list(used)
    while pending:
        symbol = pending.pop()
        if symbol not in available:
            raise CannotPlanAccess(
                "indirect_scope", "indirect value is not defined in this access scope"
            )
        binding = available[symbol]
        more = set(binding.source.indirect_symbols) | binding.size.free_symbols.intersection(opaque)
        pending.extend(more - used)
        used.update(more)
    return used


def is_low_precision_copy(body: LoopBody, get_dtype) -> bool:
    """Every store copies a same-dtype load, optionally selected by index or boolean masks."""
    stores = body.memory_usage[MemoryUsageType.STORE]
    if not stores:
        return False
    dtype = get_dtype(stores[0].buffer_name)
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(store.mode is not None or get_dtype(store.buffer_name) != dtype for store in stores):
        return False

    for block in (body.root_block, *body.subblocks.values()):
        mask_values = set()
        copied = set()
        for node in block.graph.nodes:
            target, args = node.target, node.args
            if node.op == "call_method":
                if target == "load":
                    load_dtype = get_dtype(args[1])
                    if load_dtype == dtype:
                        copied.add(node)
                    elif load_dtype == torch.bool:
                        mask_values.add(node)
                    else:
                        return False
                elif target == "where" and args[1] in mask_values and all(v in copied for v in args[2:]):
                    copied.add(node)
                elif target in ("constant", "index_expr", "value_expr") and args[2] in _INDEX_DTYPES:
                    mask_values.add(node)
                elif target in _MASK_OPS and all(arg in mask_values for arg in args[1:]):
                    mask_values.add(node)
                elif target == "store" and args[3] in copied:
                    continue
                else:
                    return False
            elif node.op == "call_module":
                if target == "get_index":
                    continue
                # Masked children are checked below under the same dtype contract.
                if target not in body.subblocks or args[0] not in mask_values or args[1] != 0:
                    return False
                copied.add(node)
            elif node.op == "output":
                if block is not body.root_block and args[0] not in copied:
                    return False
            elif node.op != "placeholder":
                return False
    return True


def _literal(value, dtype=None):
    # Preserve floating-point bits, including signed zero and NaN payloads;
    # NaN keys must not depend on Python object identity for equality.
    if isinstance(value, (bool, int, float)) or value is None:
        text = (
            struct.pack("!d", value).hex() if isinstance(value, float) else repr(value)
        )
        return AccessValue("literal", f"{type(value).__name__}:{text}", dtype)
    if isinstance(value, sympy.Basic) and not value.free_symbols:
        return AccessValue("index", value, dtype)
    raise CannotPlanAccess(
        "access_value", f"unsupported captured literal: {type(value).__name__}"
    )


def collect_access_facts(body, node_name, region_id, sizevars, get_dtype):
    return _collect_body_facts(body, node_name, region_id, sizevars, get_dtype, reductions_only=False)


def collect_reduction_facts(body, node_name, region_id, sizevars, get_dtype):
    return _collect_body_facts(body, node_name, region_id, sizevars, get_dtype, reductions_only=True)


def _collect_body_facts(body, node_name, region_id, sizevars, get_dtype, *, reductions_only):
    """Collect reachable access events and their lexical masked scopes.

    Mask ``other`` is the result of the whole masked child, not necessarily
    the fill of each load inside it. Keep scopes intact; lowering that scope
    to load-other versus where belongs to the actual emitter.
    """
    analyzer = NPUAxisAnalyzer(sizevars)
    coordinates = tuple(body.var_ranges)
    opaque = tuple(body.indirect_vars)
    graphs = {
        None: body.root_block.graph,
        **{k: b.graph for k, b in body.subblocks.items()},
    }
    sites = {
        op: (block, i)
        for block, graph in graphs.items()
        for i, op in enumerate(graph.nodes)
    }
    facts = []
    ranges = tuple(body.var_ranges.items())

    def expression(value):
        if isinstance(value, torch.fx.Node):
            index = _captured_index(body, value)
            if index is not None:
                return index
            raise CannotPlanAccess(
                "access_address", "address must be captured through get_index"
            )
        return sympy.sympify(value)

    @functools.cache
    def rewrite_address(expr):
        return analyzer.analyze_expression(expr, body.var_ranges, opaque_symbols=opaque).rewritten

    def dependencies(expr, available):
        symbols = expr.free_symbols
        used = collect_indirect_dependencies(symbols.intersection(opaque), available, opaque)
        coords = symbols.intersection(coordinates)
        for symbol in used:
            binding = available[symbol]
            coords.update(binding.source.coordinates)
            # Negative wrapping and checked bounds can depend on coordinates.
            coords.update(binding.size.free_symbols.intersection(coordinates))
        return coords, used

    def walk(block, inherited, scopes, active):
        if block in active:
            raise CannotPlanAccess("masked_scope", "cyclic masked subblock")
        available = dict(inherited)
        values = {}

        def value_ref(value):
            if not isinstance(value, torch.fx.Node):
                if isinstance(value, sympy.Basic) and value.free_symbols:
                    coords, indirect = dependencies(value, available)
                    return AccessValue(
                        "index",
                        value,
                        None,
                        tuple(v for v in coordinates if v in coords),
                        tuple(v for v in opaque if v in indirect),
                    )
                return _literal(value)
            if value in values:
                return values[value]
            if value not in sites:
                raise CannotPlanAccess(
                    "access_value", "value producer belongs to a different body"
                )
            fn = (
                body.submodules.get(value.target) if value.op == "call_module" else None
            )
            if getattr(fn, "__func__", None) is LoopBody.get_index:
                return value_ref(expression(value))
            if value.op == "call_method" and value.target == "constant":
                return _literal(value.args[1], str(value.args[2]))
            # Traverse value dependencies only to locate coordinate/indirect
            # provenance. The resulting record keeps a producer identity, not
            # a fingerprint/serialization of the value graph.
            refs = []

            def visit(arg):
                if isinstance(arg, torch.fx.Node):
                    if arg.op != "placeholder":
                        refs.append(value_ref(arg))
                elif isinstance(arg, (tuple, list)):
                    for item in arg:
                        visit(item)
                elif isinstance(arg, dict):
                    for item in arg.values():
                        visit(item)
                elif isinstance(arg, sympy.Basic):
                    refs.append(value_ref(arg))

            visit((value.args, value.kwargs))
            coords = {v for ref in refs for v in ref.coordinates}
            indirect = {v for ref in refs for v in ref.indirect_symbols}
            if value.op == "call_method" and value.target == "reduction":
                coords.difference_update(body.reduce_vars)
            result = AccessValue(
                "producer",
                sites[value],
                None,
                tuple(v for v in coordinates if v in coords),
                tuple(v for v in opaque if v in indirect),
            )
            values[value] = result
            return result

        for op in graphs[block].nodes:
            if op.op == "call_method" and op.target == "bucketize":
                raise CannotPlanAccess(
                    "access_capture",
                    "bucketize boundary-table accesses require a dedicated plan",
                )
            if op.op == "call_module":
                fn = body.submodules.get(op.target)
                if (
                    getattr(fn, "__self__", None) is body
                    and getattr(fn, "__func__", None) is LoopBody.get_index
                ):
                    continue
                clone = getattr(fn, "clone", None)
                if not isinstance(clone, functools.partial):
                    raise CannotPlanAccess(
                        "access_capture", f"unknown capture binding: {op.target}"
                    )
                metadata = clone.keywords
                if clone.func is LoopBody.bind_set_indirect_shim:
                    size = expression(metadata["size"])
                    dependencies(size, available)
                    available[metadata["var"]] = IndirectAccess(
                        metadata["var"],
                        value_ref(op.args[0]),
                        size,
                        metadata["check"],
                        metadata["wrap_neg"],
                    )
                elif clone.func is LoopBody.bind_masked_shim:
                    scope = MaskScope(value_ref(op.args[0]), value_ref(op.args[1]))
                    child = metadata["name"]
                    returned = walk(
                        child, available, (*scopes, scope), active | {block}
                    )
                    coords = set(scope.predicate.coordinates) | set(
                        scope.other.coordinates
                    )
                    indirect = set(scope.predicate.indirect_symbols) | set(
                        scope.other.indirect_symbols
                    )
                    for ref in returned:
                        coords.update(ref.coordinates)
                        indirect.update(ref.indirect_symbols)
                    # Data can flow out, but a child indirect symbol cannot.
                    indirect.intersection_update(available)
                    values[op] = AccessValue(
                        "producer",
                        sites[op],
                        None,
                        tuple(v for v in coordinates if v in coords),
                        tuple(v for v in opaque if v in indirect),
                    )
                elif clone.func is LoopBody.bind_scan_shim:
                    if not reductions_only:
                        continue
                    dtypes, scan_values = op.args
                    facts.append(
                        ReductionFact(
                            node_name,
                            region_id,
                            sites[op],
                            "scan",
                            tuple(map(str, dtypes)),
                            tuple(map(str, dtypes)),
                            tuple(value_ref(v) for v in scan_values),
                            scopes,
                            ranges,
                            tuple(body.reduce_vars),
                        )
                    )
                else:
                    raise CannotPlanAccess(
                        "access_capture", f"unsupported binder: {op.target}"
                    )
            if reductions_only and op.op == "call_method" and op.target == "reduction":
                dtype, source_dtype, kind, input_values = op.args[1:]
                if not isinstance(input_values, (tuple, list)):
                    input_values = (input_values,)
                facts.append(
                    ReductionFact(
                        node_name,
                        region_id,
                        sites[op],
                        kind,
                        (str(dtype),),
                        (str(source_dtype),),
                        tuple(value_ref(v) for v in input_values),
                        scopes,
                        ranges,
                        tuple(body.reduce_vars),
                    )
                )
            if reductions_only or op.op != "call_method" or op.target not in (
                "load",
                "load_seed",
                "store",
                "store_reduction",
            ):
                continue
            name, raw = op.args[1:3]
            address = rewrite_address(expression(raw))
            used = address.free_symbols.intersection(opaque)
            value = (
                value_ref(op.args[3])
                if op.target in ("store", "store_reduction")
                else None
            )
            for scope in scopes:
                used.update(scope.predicate.indirect_symbols)
                used.update(scope.other.indirect_symbols)
            if value is not None:
                # Keep stored-value provenance; it is not necessarily a
                # dependency of the destination address or its mask.
                used.update(value.indirect_symbols)
            mode = (
                op.kwargs.get("mode", op.args[4] if len(op.args) > 4 else None)
                if op.target == "store"
                else None
            )
            used = collect_indirect_dependencies(used, available, opaque)
            key = AccessKey(
                node_name,
                region_id,
                op.target,
                name,
                address,
                scopes,
                str(get_dtype(name)),
                mode,
                tuple(binding for symbol, binding in available.items() if symbol in used),
            )
            facts.append(AccessFact(key, sites[op]))
        returned = []
        for op in graphs[block].nodes:
            if op.op == "output":

                def collect(arg):
                    if isinstance(arg, (list, tuple)):
                        for item in arg:
                            collect(item)
                    elif arg is not None:
                        returned.append(value_ref(arg))

                collect(op.args)
        return returned

    walk(None, {}, (), set())
    return tuple(facts)
