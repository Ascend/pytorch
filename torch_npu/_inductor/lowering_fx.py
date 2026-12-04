import collections
import functools
import itertools
import operator
import atexit
import os
import math
import sys
import textwrap
from torch_npu.utils._path_manager import PathManager
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)
import sympy
import torch._ops
from sympy.core import Expr, Integer, Symbol  # noqa: F401
from torch._inductor import ir
from torch._inductor import lowering
from torch._inductor import scheduler
from torch._inductor.fx_passes.post_grad import view_to_reshape
from torch._inductor.ir import (  # noqa: F401
    ExpandView,
    is_triton,
    ops_wrapper,
    PermuteView,
    Pointwise,
    Reduction,
    SqueezeView,
    TensorBox,
    IRNode,
    validate_ir,
    View,
)
from torch._inductor.lowering import mul, new_empty
from torch._inductor.scheduler import (  # noqa: F401
    Dep,
    WeakDep,
    Scheduler,
    SchedulerNode,
    SchedulerBuffer,
    FusedSchedulerNode,
    BaseSchedulerNode,
    ExternKernelSchedulerNode,
    NopKernelSchedulerNode,
)
from torch._inductor.utils import (
    decode_device,
    sympy_product,
)
from torch._inductor.virtualized import ops, V
from torch._prims_common import (
    canonicalize_dims,
    dtype_to_type,
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    is_boolean_dtype,
    is_float_dtype,
    is_integer_dtype,
    Number,
)
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    FloorDiv,
    Identity,
    ModularIndexing,
)
from .config import log
from . import config as npu_config
from .lowering_common import (
    TracedGraph,
    TRITON_OPERATOR_MAPPING,
    create_fake_input,
    create_sym_inputs as _create_sym_inputs,
    fetch_graphs as _fetch_graphs,
    get_reduction_type_to_aten_fn,
    map_operators_to_strings as _map_operators_to_strings,
    map_strings_to_operators as _map_strings_to_operators,
    merge_fx_graphs,
    merge_traced_graphs as _merge_traced_graphs,
    process_ir_constant as _process_ir_constant,
    register_fn_to_aten_fn as _register_fn_to_aten_fn,
    register_to_aten as _register_to_aten,
)

aten = torch.ops.aten
tr_c10d = torch.ops.tr_c10d
prims = torch.ops.prims
npu = torch.ops.npu

_acc_skip_stats = collections.Counter()


def _record_acc_skip(reason):
    _acc_skip_stats[reason] += 1


def _log_acc_skip_summary():
    if _acc_skip_stats:
        log.warning("accuracy tool skipped kernels: %s", dict(_acc_skip_stats))


atexit.register(_log_acc_skip_summary)

fn_to_aten_fn = {}
node_id = itertools.count(0)
snodes_to_fx = {}

DUMP_FX_GRAPH_LOWERING_OPS = [
    prims.convert_element_type,
    aten.where,
    aten.broadcast_tensors,
    aten.squeeze,
    aten.squeeze_,
    aten.isinf,
    aten.isnan,
    aten.ceil,
    aten.floor,
    aten.round,
    aten.trunc,
    aten.expand,
    aten.expand_as,
    prims.device_put,
    aten.repeat,
    aten._unsafe_view,
    aten.view,
    aten.reshape,
    aten.permute,
    aten.slice,
    aten.select,
    aten.unbind,
    aten.unsqueeze,
    aten.unsqueeze_,
    aten.copy,
    prims.iota,
    aten.select_scatter,
    aten.slice_scatter,
    aten.scalar_tensor,
    aten.empty_strided,
    aten.empty,
    aten.full,
    aten.clone,
    aten.lift_fresh_copy,
    aten.constant_pad_nd,
    aten.pow,
    aten.empty_like,
    aten.full_like,
    aten.fill_,
    aten.copy_,
    aten.div,
    aten.true_divide,
    aten.mul,
    aten.reciprocal,
    prims.div,
    aten.rsqrt,
    aten.prod,
    aten.any,
    prims.xor_sum,
    aten.add,
    aten.exp,
    aten.exp2,
    aten.expm1,
    aten.relu,
    aten.sigmoid,
    aten.split,
    aten.split_with_sizes,
    aten.sqrt,
    aten.square,
    aten.sub,
    aten.cos,
    aten.sin,
    aten.abs,
    aten.bitwise_and,
    aten.bitwise_left_shift,
    aten.bitwise_not,
    aten.bitwise_or,
    aten.bitwise_right_shift,
    aten.bitwise_xor,
    aten.lgamma,
    aten.erf,
    aten.special_erf,
    aten.log1p,
    aten.tan,
    aten.tanh,
    aten.log,
    aten.logical_and,
    aten.logical_not,
    aten.logical_or,
    aten.logical_xor,
    aten.maximum,
    aten.minimum,
    aten.clamp_min,
    aten.clamp_max,
    aten.neg,
    aten._neg_view,
    aten.remainder,
    aten.sign,
    aten.signbit,
    aten.le,
    aten.lt,
    aten.ge,
    aten.gt,
    aten.eq,
    aten.ne,
    aten.cosh,
    aten.sinh,
    aten.acos,
    aten.acosh,
    aten.asin,
    aten.asinh,
    aten.atan2,
    aten.atan,
    aten.atanh,
    aten.copysign,
    aten.erfc,
    aten.erfinv,
    aten.hypot,
    aten.log10,
    aten.log2,
    aten.nextafter,
    aten.add_,
    aten.bitwise_and_,
    aten.bitwise_left_shift_,
    aten.bitwise_not_,
    aten.bitwise_or_,
    aten.bitwise_right_shift_,
    aten.bitwise_xor_,
    aten.mul_,
    aten.logical_and_,
    aten.logical_not_,
    aten.logical_or_,
    aten.logical_xor_,
    aten.sub_,
    aten.relu_,
    aten.sigmoid_,
    aten.__and__,
    aten.__lshift__,
    aten.__or__,
    aten.__rshift__,
    aten.__xor__,
    aten.__iand__,
    aten.__ilshift__,
    aten.__ior__,
    aten.__irshift__,
    aten.__ixor__,
    aten.sum,
    prims.sum,
    aten.cumsum,
    torch.ops._inductor_test.realize,
    torch.ops._inductor_test.realize.default,
    aten.embedding,
    aten.gather,
    aten.avg_pool2d,
    aten._adaptive_avg_pool2d,
    aten.max_pool2d_with_indices,
    prims._low_memory_max_pool_with_offsets,
]

def register_fn_to_aten_fn(fn, aten_fn=None):
    return _register_fn_to_aten_fn(fn_to_aten_fn, fn, aten_fn)

def register_to_aten(aten_fn=None):
    return _register_to_aten(fn_to_aten_fn, aten_fn)

reduction_type_to_aten_fn = get_reduction_type_to_aten_fn()

def npu_compute_ancestors(self) -> None:
    """
    Populate each node.ancestors
    """
    # note self.nodes is topologically sorted
    name_to_ancestors: Dict[str, OrderedSet[str]] = {}
    for node in self.nodes:
        ancestors: OrderedSet[str] = OrderedSet()
        for dep in node.unmet_dependencies:
            if dep.name not in self.name_to_buf:
                continue
            dep_node_name = self.name_to_buf[dep.name].defining_op.get_name()
            ancestors.add(dep_node_name)
            ancestors |= name_to_ancestors[dep_node_name]
        name_to_ancestors[node.get_name()] = ancestors
        node.ancestors = ancestors

    for order, node in enumerate(self.nodes):
        node.min_order = order
        node.max_order = order

def _npu_prune_redundant_deps(
    node: BaseSchedulerNode,
    name_to_fused_node: Dict[str, BaseSchedulerNode],
    name_to_buf: Dict[str, SchedulerBuffer],
) -> None:
    """
    Prunes weakdeps intended for mutation ordering
    on an upstream fused node if after fusion there is another dependency
    on the fused upstream node, making the weakdep redundant

    In essence this enforces an ordering on fusions. As fusions occur, weakdeps will
    be incrementally removed, enabling other fusions, ensuring they are fused in order.
    """
    name_to_dep_count: collections.Counter[str] = collections.Counter()

    for dep in node.unmet_dependencies:
        if not isinstance(dep, WeakDep) and dep.name in name_to_buf:
            op = name_to_buf[dep.name].defining_op
            name_to_dep_count[name_to_fused_node[op.get_name()].get_name()] += 1

    def should_prune(dep: Dep) -> bool:
        if isinstance(dep, WeakDep) and dep.name in name_to_buf:
            op_name = name_to_buf[dep.name].defining_op.get_name()
            is_redundant = name_to_dep_count[name_to_fused_node[op_name].get_name()] > 0
            # These can occur because fused nodes always gather deps from their snodes
            # If B has a weakdep on A
            # B gets fused with C, then any time BC is fused, the weakdep will reappear
            is_self_dep = name_to_fused_node[op_name] == node
            return is_redundant or is_self_dep
        else:
            return False

    deps_to_prune = OrderedSet(
        dep for dep in node.unmet_dependencies if should_prune(dep)
    )

    if deps_to_prune:
        node.unmet_dependencies = node.unmet_dependencies - deps_to_prune
        node.set_read_writes(node.read_writes.remove_reads(deps_to_prune))

def _npu_get_unmet_dep_nodes(self, snode: BaseSchedulerNode) -> List[BaseSchedulerNode]:
    unmet_deps = set()
    if isinstance(
        snode,
        (
            SchedulerNode,
            ExternKernelSchedulerNode,
            NopKernelSchedulerNode,
            FusedSchedulerNode,
        ),
    ):
        for dep in snode.unmet_dependencies:
            unmet_deps.add(dep.name)
    else:
        raise RuntimeError(
            f"get_unmet_dep_nodes is not implemented for {type(snode)}."
        )
    unmet_dep_ops = (self.name_to_buf[dep].defining_op for dep in unmet_deps if dep in self.name_to_buf)
    return list({self.name_to_fused_node[n.get_name()] for n in unmet_dep_ops})

operator_to_string = TRITON_OPERATOR_MAPPING.operator_to_string
string_to_operator = TRITON_OPERATOR_MAPPING.string_to_operator

def map_operators_to_strings(expr_str: str):
    return _map_operators_to_strings(expr_str, TRITON_OPERATOR_MAPPING)

def map_strings_to_operators(expr_str: str):
    return _map_strings_to_operators(expr_str, TRITON_OPERATOR_MAPPING)

def create_sym_inputs(traced_graph: TracedGraph, size: List[Expr]):
    return _create_sym_inputs(traced_graph, size, TRITON_OPERATOR_MAPPING)

def process_ir_constant(inp: ExpandView) -> Union[TracedGraph, int, float]:
    return _process_ir_constant(inp, TRITON_OPERATOR_MAPPING)

def _reinterpret_view_storage_offset(inp):
    obj = inp
    for _ in range(4):
        if obj is None:
            return None
        if isinstance(obj, ir.ReinterpretView):
            try:
                off = getattr(obj.get_layout(), "offset", None)
                off = int(off) if off is not None else None
            except Exception:
                return None
            return off if off is not None and off >= 0 else None
        if isinstance(obj, ir.BaseView):
            return None
        obj = getattr(obj, "data", None)
    return None


def _record_boundary_view_offsets(graphs, inputs):
    """Record the view storage offset on freshly built placeholder graphs."""
    if isinstance(inputs, (TensorBox, ir.StorageBox, ir.View, ir.ExpandView,
                           ir.PermuteView, ir.SliceView, sympy.Symbol,
                           ir.Constant, ir.ReinterpretView)):
        inputs = [inputs]
    if not isinstance(graphs, list):
        return
    for inp, graph in zip(inputs, graphs):
        if isinstance(graph, list):
            _record_boundary_view_offsets(graph, inp)
            continue
        if not isinstance(graph, TracedGraph):
            continue
        nodes = list(graph.graph.nodes)
        if len(nodes) != 1 or nodes[0].op != "placeholder":
            continue
        off = _reinterpret_view_storage_offset(inp)
        if off is not None:
            nodes[0].meta["acc_storage_offset"] = off


def _graph_kind(graph):
    if not isinstance(graph, TracedGraph):
        return type(graph).__name__
    try:
        nodes = list(graph.graph.nodes)
    except Exception:
        return "invalid"
    if len(nodes) == 1 and nodes[0].op == "placeholder":
        return "placeholder-only"
    return "nodes=%d" % len(nodes)


def _view_boundary_desc(inp, caller, used_graph):
    irv = inp
    if isinstance(irv, (TensorBox, ir.StorageBox)):
        irv = getattr(irv, "data", None)
    if not isinstance(irv, ir.View):
        return None
    own = getattr(irv, "traced_graph", None)
    own_kind = "none" if own is None else _graph_kind(own)
    if own is not None and own_kind != "placeholder-only":
        return None
    try:
        size = list(irv.get_size())
    except Exception:
        size = "?"
    try:
        stride = list(irv.get_stride())
    except Exception:
        stride = "?"
    try:
        name = irv.get_name()
    except Exception:
        name = "?"
    base = getattr(irv, "data", None)
    node = getattr(V.graph, "current_node", None)
    target = getattr(node, "target", None)
    return ("view boundary graph: caller=%s target=%s class=%s name=%s "
            "base=%s own_graph=%s used_graph=%s size=%s stride=%s") % (
        caller, target, type(irv).__name__, name, type(base).__name__,
        own_kind, _graph_kind(used_graph), size, stride)


def _log_boundary_view_graphs(graphs, inputs, caller):
    if isinstance(inputs, (TensorBox, ir.StorageBox, ir.View, ir.ExpandView,
                           ir.PermuteView, ir.SliceView, sympy.Symbol,
                           ir.Constant, ir.ReinterpretView)):
        inputs = [inputs]
    if not isinstance(graphs, list):
        return
    for inp, graph in zip(inputs, graphs):
        if isinstance(graph, list):
            _log_boundary_view_graphs(graph, inp, caller)
            continue
        desc = _view_boundary_desc(inp, caller, graph)
        if desc is not None:
            log.warning("%s", desc)


def fetch_graphs(inputs: Optional[List[TensorBox]]):
    graphs = _fetch_graphs(inputs, TRITON_OPERATOR_MAPPING, use_npu_meta=True)
    if npu_config.dump_fx_graph:
        _record_boundary_view_offsets(graphs, inputs)
        if os.environ.get("INDUCTOR_ASCEND_DEBUG_VIEW_GRAPH") == "1":
            _caller = "?"
            try:
                _caller = sys._getframe(1).f_code.co_name
            except Exception:
                pass
            _log_boundary_view_graphs(graphs, inputs, _caller)
    return graphs

def merge_traced_graphs(input_graphs: List[TracedGraph], origin_fn, node_name, **kwargs):
    return _merge_traced_graphs(
        input_graphs, origin_fn, node_name, TRITON_OPERATOR_MAPPING, **kwargs
    )

def get_last_node(gm: torch.fx.GraphModule):
    last_node = None
    for node in gm.graph.nodes:
        last_node = node
    return last_node


def _iter_input_fx_nodes(node):
    """Yield the fx Nodes consumed by `node` (recursively flattening the
    tuple/list/dict structure fx uses for node.args)."""
    stack = [node.args]
    while stack:
        cur = stack.pop()
        if isinstance(cur, torch.fx.Node):
            yield cur
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.values())

def tensor_info(tensor):
    if isinstance(tensor, (list, tuple)):
        infos = ", ".join(tensor_info(t) for t in tensor)
        return f"[{infos}]"
    if not isinstance(tensor, torch.Tensor):
        return str(tensor)
    info = str(tensor)
    info = info[:-1]
    info += f", strides={tensor.stride()})"
    return info


# ---------------------------------------------------------------------------
# Materialized-view entry normalization: retarget a boundary placeholder
# recorded under a pre-materialization view name at the buffer the group only
# reads, when a unary pure-view chain and a strict layout match prove it.
# Any uncertainty (branching, non-view op, symbolic shape, ambiguous match,
# output chain) leaves the graph untouched.
# ---------------------------------------------------------------------------
_VIEW_CHAIN_PACKETS = (
    torch.ops.aten.view,
    torch.ops.aten.reshape,
    torch.ops.aten._unsafe_view,
    torch.ops.aten.permute,
    torch.ops.aten.transpose,
    torch.ops.aten.slice,
    torch.ops.aten.expand,
    torch.ops.aten.unsqueeze,
    torch.ops.aten.squeeze,
    torch.ops.aten.select,
    torch.ops.aten.clone,
    torch.ops.aten.alias,
    torch.ops.aten.detach,
)
_VIEW_CHAIN_TARGETS = set()
for _pkt in _VIEW_CHAIN_PACKETS:
    _VIEW_CHAIN_TARGETS.add(_pkt)
    try:
        for _ol in _pkt.overloads():
            _VIEW_CHAIN_TARGETS.add(getattr(_pkt, _ol))
    except Exception:
        pass


def _apply_view_layouts(node, fake):
    """Plausible layouts after a view-op chain (empty = abstain).

    A traced clone drops memory_format, so both preserve-format and
    contiguous layouts are candidates; the caller requires a unique strict
    match before rewriting.
    """
    name = str(node.target)
    args = node.args
    try:
        if name.startswith(("aten.view", "aten.reshape", "aten._unsafe_view")):
            shape = [int(s) if not hasattr(s, "node") else s for s in args[1]]
            return [fake.reshape(shape)]
        if name.startswith("aten.permute"):
            return [fake.permute([int(d) for d in args[1]])]
        if name.startswith("aten.transpose"):
            return [fake.transpose(int(args[1]), int(args[2]))]
        if name.startswith("aten.slice"):
            dim = int(args[1])
            size = fake.shape[dim]
            start = 0 if args[2] is None else int(args[2])
            end = int(size) if args[3] is None else int(args[3])
            step = 1 if len(args) < 5 or args[4] is None else int(args[4])
            index = [slice(None)] * fake.dim()
            index[dim] = slice(start, end, step)
            return [fake[tuple(index)]]
        if name.startswith("aten.expand"):
            return [fake.expand([int(s) for s in args[1]])]
        if name.startswith("aten.unsqueeze"):
            return [fake.unsqueeze(int(args[1]))]
        if name.startswith("aten.squeeze"):
            if len(args) < 2 or args[1] is None:
                return [fake.squeeze()]
            return [fake.squeeze(int(args[1]))]
        if name.startswith("aten.select"):
            return [fake.select(int(args[1]), int(args[2]))]
        if name.startswith("aten.clone"):
            out = [fake.clone(memory_format=torch.preserve_format)]
            if not fake.is_contiguous():
                try:
                    out.append(fake.contiguous())
                except Exception:
                    pass
            return out
        if name.startswith(("aten.alias", "aten.detach")):
            return [fake]
    except Exception:
        return []
    return []


def _strict_layout_matches(fake, buffer):
    """True only for identical concrete sizes and strides."""
    try:
        fake_size = [int(s) for s in fake.shape]
        fake_stride = [int(s) for s in fake.stride()]
        buf_size = [int(s) for s in buffer.get_size()]
        buf_stride = [int(s) for s in buffer.get_stride()]
    except Exception:
        return False
    return fake_size == buf_size and fake_stride == buf_stride


def _normalize_realized_view_entries(traced_graph, snodes):
    graph = traced_graph.graph
    read_names = set()
    written_names = set()
    for snode in snodes:
        try:
            for dep in snode.read_writes.reads:
                read_names.add(dep.name)
        except Exception:
            pass
        try:
            for dep in snode.read_writes.writes:
                written_names.add(dep.name)
        except Exception:
            pass
        try:
            for buf in snode.get_outputs():
                written_names.add(buf.get_name())
                for _m in buf.get_mutations():
                    written_names.add(_m)
                for _a in buf.get_aliases():
                    written_names.add(_a)
        except Exception:
            pass
    if not read_names:
        return
    # Targets must be buffers the group only READS: never writes/outputs/
    # aliases (an in-place kernel "reads" its output buffer).
    arg_buffers = {}
    for name in read_names - written_names:
        try:
            buf = V.graph.try_get_buffer(name)
        except Exception:
            buf = None
        if buf is not None:
            arg_buffers[name] = buf
    if not arg_buffers:
        return

    existing_names = {nd.name for nd in graph.nodes}
    last_node = getattr(traced_graph, "last_node", None)
    rewrites = []
    used_targets = set()
    for ph in list(graph.nodes):
        if ph.op != "placeholder":
            continue
        ph_name = str(ph.target)
        if ph_name in read_names:
            continue
        try:
            if V.graph.try_get_buffer(ph_name) is None:
                continue
        except Exception:
            continue
        if not torch.is_tensor(ph.meta.get("val")):
            continue
        chain = [ph]
        cur = ph
        try:
            _start = (tuple(int(s) for s in ph.meta["val"].shape),
                      tuple(int(s) for s in ph.meta["val"].stride()))
        except Exception:
            continue
        fake_states = {_start: ph.meta["val"]}
        match_name = None
        while True:
            users = list(cur.users)
            if len(users) != 1:
                break
            nxt = users[0]
            if nxt.op != "call_function" or nxt.target not in _VIEW_CHAIN_TARGETS:
                break
            next_states = {}
            for _state in fake_states.values():
                for _out in _apply_view_layouts(nxt, _state):
                    try:
                        _key = (tuple(int(s) for s in _out.shape),
                                tuple(int(s) for s in _out.stride()))
                    except Exception:
                        continue
                    next_states[_key] = _out
            if not next_states or len(next_states) > 8:
                break
            fake_states = next_states
            chain.append(nxt)
            cur = nxt
            matches = [
                nm
                for nm, buf in arg_buffers.items()
                if nm not in existing_names
                and nm not in used_targets
                and any(_strict_layout_matches(st, buf)
                        for st in fake_states.values())
            ]
            if len(matches) > 1:
                match_name = None
                break
            if len(matches) == 1:
                match_name = matches[0]
                break
        if match_name is None or len(chain) < 2:
            continue
        if any(nd is last_node for nd in chain):
            continue
        rewrites.append((ph, chain, match_name))
        used_targets.add(match_name)

    for ph, chain, name in rewrites:
        old_name = str(ph.target)
        try:
            buf = arg_buffers[name]
            ph.target = name
            ph.name = name
            ph.meta["val"] = create_fake_input(
                buf.get_size(), buf.get_stride(), buf.get_device(), buf.get_dtype()
            )
            ph.meta.pop("acc_storage_offset", None)
            chain[-1].replace_all_uses_with(ph)
            for nd in reversed(chain[1:]):
                graph.erase_node(nd)
            try:
                graph.lint()
            except Exception:
                pass
            log.debug(
                "materialized-view entry re-rooted: %s -> %s (%d view nodes dropped)",
                old_name,
                name,
                len(chain) - 1,
            )
        except Exception:
            continue


def _group_read_only_buffers(snodes):
    """Materialized IR buffers the fused group only reads."""
    read_names = set()
    written_names = set()
    for snode in snodes:
        try:
            for dep in snode.read_writes.reads:
                read_names.add(dep.name)
        except Exception:
            pass
        try:
            for dep in snode.read_writes.writes:
                written_names.add(dep.name)
        except Exception:
            pass
        try:
            for buf in snode.get_outputs():
                written_names.add(buf.get_name())
                for _m in buf.get_mutations():
                    written_names.add(_m)
                for _a in buf.get_aliases():
                    written_names.add(_a)
        except Exception:
            pass
    arg_buffers = {}
    for name in read_names - written_names:
        try:
            buf = V.graph.try_get_buffer(name)
        except Exception:
            buf = None
        if buf is not None:
            arg_buffers[name] = buf
    return arg_buffers


def _fx_has_matching_descendant(node, candidates):
    seen = set()
    stack = list(node.users)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur in candidates:
            return True
        stack.extend(cur.users)
    return False


_SLICE_ANCHOR_TARGETS = set()
for _pkt in (torch.ops.aten.slice, torch.ops.aten.select, torch.ops.aten.as_strided):
    _SLICE_ANCHOR_TARGETS.add(_pkt)
    try:
        for _ol in _pkt.overloads():
            _SLICE_ANCHOR_TARGETS.add(getattr(_pkt, _ol))
    except Exception:
        pass


def _reroot_materialized_producer_entries(
        gm, arg_buffers, fx_call_inputs, fx_inputs, view_offsets):
    """Anchor the reference graph at the buffer the kernel really reads.

    Replace a producer-subgraph root with the same concrete size+stride as a
    read-only kernel argument by a placeholder named after that buffer and
    drop the dead chain.  Placeholder bookkeeping stays positional.  Any
    doubt (ambiguity, symbolic layout, computed result, output chain)
    abstains; only the fx comparison graph changes.
    """
    graph = gm.graph
    orig_phs = [n for n in graph.nodes if n.op == "placeholder"]
    if len(orig_phs) != len(fx_call_inputs) or len(fx_inputs) != len(fx_call_inputs):
        return fx_call_inputs, fx_inputs, view_offsets
    ph_name = {node: str(nm) for node, nm in zip(orig_phs, fx_call_inputs)}
    ph_val = dict(zip(orig_phs, fx_inputs))
    traced_names = set(ph_name.values())
    # A graph-output value with the same layout is a computed result, not
    # a materialized boundary; never anchor there.
    out_nodes = set()
    for _n in graph.nodes:
        if _n.op == "output" and _n.args:
            _o = _n.args[0]
            if isinstance(_o, (tuple, list)):
                out_nodes.update(x for x in _o if isinstance(x, torch.fx.Node))
            elif isinstance(_o, torch.fx.Node):
                out_nodes.add(_o)
    hits = {}
    for node in list(graph.nodes):
        if node.op != "call_function" or node in out_nodes:
            continue
        val = node.meta.get("val")
        if not torch.is_tensor(val):
            continue
        matched = [
            name
            for name, buf in arg_buffers.items()
            if name not in traced_names
            and _strict_layout_matches(val, buf)
        ]
        if len(matched) > 1:
            return fx_call_inputs, fx_inputs, view_offsets
        if not matched:
            continue
        ancestors = set()
        seen = set()
        stack = list(node.all_input_nodes)
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur.op == "placeholder":
                ancestors.add(ph_name.get(cur))
            stack.extend(cur.all_input_nodes)
        if None in ancestors:
            continue
        if not (ancestors - set(arg_buffers)):
            continue
        hits.setdefault(matched[0], []).append(node)
    plans = []
    for name, cands in hits.items():
        cand_set = set(cands)
        maximal = [
            n for n in cands if not _fx_has_matching_descendant(n, cand_set)
        ]
        if len(maximal) != 1:
            continue
        node = maximal[0]
        # Anchor only when the graph slices/selects the recomputed base
        # toward the kernel's read view; a same-layout computed result
        # must not be replaced.
        if not any(getattr(u, "target", None) in _SLICE_ANCHOR_TARGETS
                   for u in node.users):
            continue
        plans.append((name, node, arg_buffers[name]))
    if not plans:
        return fx_call_inputs, fx_inputs, view_offsets
    claims = {}
    for name, node, _buf in plans:
        claims.setdefault(node, []).append(name)
    plans = [p for p in plans if len(claims[p[1]]) == 1]
    if not plans:
        return fx_call_inputs, fx_inputs, view_offsets

    graph = gm.graph
    first = next(iter(graph.nodes))
    new_phs = {}
    # The re-rooted placeholder stands for the IR buffer the kernel reads.
    # Record its IR FixedLayout offset (through view_offsets) so the runtime
    # rebuild can as_strided the argument to the IR layout.  Other
    # placeholders keep the wrapper metadata unchanged.
    ir_offsets = {}
    for name, node, buf in plans:
        with graph.inserting_before(first):
            ph = graph.placeholder(name)
        ph.meta["val"] = create_fake_input(
            buf.get_size(), buf.get_stride(), buf.get_device(), buf.get_dtype()
        ).npu()
        node.replace_all_uses_with(ph)
        graph.erase_node(node)
        new_phs[ph] = name
        try:
            _ir_off = int(buf.get_layout().offset)
        except Exception:
            _ir_off = None
        if _ir_off is not None and _ir_off >= 0:
            ir_offsets[name] = _ir_off
        log.debug("materialized producer re-rooted at %s", name)
    changed = True
    while changed:
        changed = False
        for n in reversed(list(graph.nodes)):
            if n.op == "output":
                continue
            if len(n.users) == 0:
                graph.erase_node(n)
                changed = True
    try:
        graph.lint()
    except Exception:
        pass
    gm.recompile()
    new_names = []
    new_vals = []
    for n in graph.nodes:
        if n.op != "placeholder":
            continue
        if n in new_phs:
            new_names.append(new_phs[n])
            new_vals.append(n.meta.get("val"))
        elif n in ph_name:
            new_names.append(ph_name[n])
            new_vals.append(ph_val[n])
        else:
            raise RuntimeError("unexpected placeholder after producer re-root")
    if any(v is None for v in new_vals):
        raise RuntimeError("re-rooted placeholder lost its meta['val']")
    name2off = {}
    for i, nm in enumerate(fx_call_inputs):
        if view_offsets and i in view_offsets:
            name2off[str(nm)] = view_offsets[i]
    new_offsets = {}
    for i, nm in enumerate(new_names):
        _nm = str(nm)
        if _nm in name2off:
            new_offsets[i] = name2off[_nm]
        elif _nm in ir_offsets:
            new_offsets[i] = ir_offsets[_nm]
    return list(new_names), new_vals, new_offsets

def create_fx_from_snodes_by_traced_graph(snodes: List[scheduler.SchedulerNode]):
    fx_call_inputs = []
    try:
        for snode in snodes:
            data = snode.node.data
            traced_graph = getattr(data, "traced_graph", None)
            if traced_graph is None:
                _record_acc_skip("no_traced_graph")
                origin = None
                try:
                    origin = data.get_origin_node()
                except Exception:
                    pass
                log.warning(
                    "dump skipped for %s: node %s (%s, origin=%s) has no traced_graph; "
                    "kernel not compared",
                    snodes, snode.node.get_name(), type(data).__name__,
                    getattr(origin, "target", None))
                return None, None, None, None
            traced_graph.last_node.name = snode.node.get_name()
    except Exception as e:
        _record_acc_skip("rebuild_error")
        log.warning("Could not rebuild fx graph for %s, reason: %s", snodes, e)  # noqa: G200
        return None, None, None, None

    if len(snodes) == 1:
        traced_graph = snodes[0].node.data.traced_graph
    else:
        traced_graph = merge_fx_graphs([snode.node.data.traced_graph for snode in snodes])
    # Re-root pre-materialization view entries at the buffer the kernel reads.
    _normalize_realized_view_entries(traced_graph, snodes)
    fx_inputs = []
    view_offsets = {}
    for node in traced_graph.graph.nodes:
        if node.op == 'placeholder':
            fx_call_inputs.append(node.target)
            fx_inputs.append(node.meta['val'])
            # View offset recorded by fetch_graphs for the runtime rebuild.
            _off = node.meta.get("acc_storage_offset")
            if isinstance(_off, int) and not isinstance(_off, bool) and _off >= 0:
                view_offsets[len(fx_inputs) - 1] = _off
            # Placeholder produced by a deterministic constant factory
            # (aten.full/ones/zeros): record its compile-time-determined value
            # for create_compile_kwargs to embed (see the section comment).
            _maybe_capture_boundary_constant_factory(node.target, node.meta['val'])
    non_contiguous_indices = {}
    non_contiguous_indices["inputs"] = [
        i
        for i, inp in enumerate(fx_inputs)
        if torch.is_tensor(inp) and not inp.is_contiguous()
    ]
    num_inputs = len(fx_call_inputs)
    fx_call_outputs = []
    for snode in snodes:
        if snode.has_aliasing_or_mutation():
            for buf in snode.get_outputs():
                if len(buf.get_mutations()):
                    fx_call_outputs.extend(buf.get_mutations())
                elif len(buf.get_aliases()):
                    fx_call_outputs.append(buf.get_name())
        elif snode.node.get_name() not in (V.graph.removed_buffers | V.graph.inplaced_to_remove):
            fx_call_outputs.append(snode.node.get_name())
    num_outputs = len(fx_call_outputs)
    outputs = traced_graph.last_node if isinstance(traced_graph.last_node, List) \
        else [traced_graph.last_node]
    # In-place/mutation outputs: write the result into the mutated input
    # buffer's graph output instead of dropping it (the naive filter would
    # compare against the pre-kernel value).  Keep genuine tails only; an
    # exempted ancestor would break the fx_args/mapping length.
    _inplaced = V.graph.inplaced_to_remove
    _kept_outputs = [
        output
        for output in outputs
        if output.name not in (V.graph.removed_buffers | V.graph.inplaced_to_remove)
        or (output.name in _inplaced)
    ]
    _kept_roots = [o for o in _kept_outputs if o.name not in _inplaced]
    if _kept_roots:
        _kept_ancestors = set()
        _anc_stack = list(_kept_roots)
        while _anc_stack:
            _n = _anc_stack.pop()
            if _n.name in _kept_ancestors:
                continue
            _kept_ancestors.add(_n.name)
            for _a in _iter_input_fx_nodes(_n):
                _anc_stack.append(_a)
        _kept_outputs = [
            o for o in _kept_outputs
            if o.name not in _inplaced or o.name not in _kept_ancestors
        ]
    outputs = _kept_outputs
    _filtered_outputs = False
    if len(fx_call_outputs) != len(outputs):
        # The ancestor filter above may drop an in-place output that the
        # kernel call outputs still list; the two sides must stay position-
        # aligned (fx_call_args vs fx_outputs).  Keep only the outputs the
        # graph really returns; if that still does not line up, disable the
        # dump for this kernel instead of misaligning.
        _graph_out_names = {o.name for o in outputs}
        fx_call_outputs = [nm for nm in fx_call_outputs if str(nm) in _graph_out_names]
        num_outputs = len(fx_call_outputs)
        _filtered_outputs = True
    if _filtered_outputs and [str(nm) for nm in fx_call_outputs] != [o.name for o in outputs]:
        log.warning(
            "fx output mapping mismatch after in-place filtering "
            "(graph=%s, kernel=%s); comparison disabled for this kernel",
            [o.name for o in outputs], fx_call_outputs)
        return None, None, None, None
    fx_call_args = fx_call_inputs + fx_call_outputs
    traced_graph.graph.output(tuple(outputs))
    traced_graph.graph.lint()
    orig_module = torch.nn.Module()
    gm = torch.fx.GraphModule(orig_module, traced_graph.graph)
    gm.recompile()

    def runnable_gm(*args):
        return torch.fx.Interpreter(gm).run(*args)

    with V.graph.fake_mode:
        gm = make_fx(runnable_gm)(*fx_inputs)
    view_to_reshape(gm)
    _read_only_buffers = _group_read_only_buffers(snodes)
    if _read_only_buffers:
        fx_call_inputs, fx_inputs, view_offsets = (
            _reroot_materialized_producer_entries(
                gm, _read_only_buffers, fx_call_inputs, fx_inputs, view_offsets
            )
        )
    non_contiguous_indices["inputs"] = [
        i
        for i, inp in enumerate(fx_inputs)
        if torch.is_tensor(inp) and not inp.is_contiguous()
    ]
    num_inputs = len(fx_call_inputs)
    # fx_call_args was built before make_fx; rebuild it after a re-root.
    fx_call_args = fx_call_inputs + fx_call_outputs
    last_node = get_last_node(gm)
    fx_output_nodes = last_node.args[0]
    fx_outputs = [node.meta['val'] for node in fx_output_nodes]
    non_contiguous_indices["outputs"] = [
        i + num_inputs
        for i, call_output in enumerate(fx_call_outputs)
        if not V.graph.try_get_buffer(call_output).layout.is_contiguous()
    ]
    fx_args = fx_inputs + fx_outputs
    snodes_to_fx[str(snodes)] = f"{gm}\n inputs: {tensor_info(fx_inputs)}\n outputs: {tensor_info(fx_outputs)}\n"

    return gm, fx_call_args, fx_args, {
        "num_inputs": num_inputs,
        "num_outputs": num_outputs,
        "non_contiguous_indices": non_contiguous_indices,
        "view_offsets": view_offsets,
    }


def _get_module_tensor_constant(name):
    # Dynamo-lifted constants are attached to the GraphModule as get_attr
    # attributes (torch/fx/_symbolic_trace.py Tracer.create_arg setattrs the
    # constant under the fx node name, e.g. _tensor_constant0). At dump time
    # constant folding has moved them out of V.graph.constants/graph_inputs;
    # only the module attribute holds the real tensor (its value is baked as a
    # literal into the kernel source, so the kernel has no runtime argument for
    # it). Look it up by name; None (caller falls back to the existing honest
    # skip) when absent or not a tensor — never affects compilation.
    try:
        val = getattr(V.graph.module, name, None)
    except Exception:
        return None
    return val if isinstance(val, torch.Tensor) else None


# ---------------------------------------------------------------------------
# Boundary constant-factory support.
#
# Buffers produced directly by aten.full/ones/zeros (incl. *_like/new_*
# variants) have two properties: (1) their producing node is not in the
# tool's lowering whitelist and has no traced_graph, so downstream kernels
# see them boundary-fied into placeholders; (2) they are ordinary inductor
# buffers, not dynamo-lifted constants, so V.graph.module has no attribute
# holding their value. create_compile_kwargs' fx_only check therefore treats
# them as a "buffer mismatch" and bails out — the comparison is honestly
# skipped (coverage gap).
#
# Their value is nonetheless fully determined at compile time (factory op +
# constant fill value): graph.py's assign_origin_node also applies to stock
# lowering outputs, so the buffer's origin_node points at the full/ones/zeros
# fx node in the inductor graph and the constant value can be rebuilt from
# the node's arguments. Evaluate the value at dump time and persist it
# through the existing -2 embedding mechanism so the reference can recompute;
# when unavailable or unqualified, keep the honest skip. Compilation is
# never affected.
#
# Explicitly excluded: empty/empty_like (undefined values), randn/rand
# (non-deterministic), arange/scalar_tensor (non-constant factories —
# evaluate separately if ever needed). Anything outside the whitelist takes
# the original path.
# Copy-type factories: the buffer's value is a copy of a compile-time
# constant (the consumer bakes it in, so no runtime argument exists).  The
# value is recovered through a bounded whitelisted walk; unresolved => skip.
# ---------------------------------------------------------------------------
_CONSTANT_FACTORY_FILL = {
    # target(str) -> (fill-value source, position): "arg" = take the
    # positional argument at that index, "const" = fixed constant.
    # full-family schema: full(size, fill_value), full_like(self, fill_value)
    "aten.full.default": ("arg", 1),
    "aten.full_like.default": ("arg", 1),
    "aten.new_full.default": ("arg", 1),
    "aten.ones.default": ("const", 1),
    "aten.ones_like.default": ("const", 1),
    "aten.new_ones.default": ("const", 1),
    "aten.zeros.default": ("const", 0),
    "aten.zeros_like.default": ("const", 0),
    "aten.new_zeros.default": ("const", 0),
}
# Embedded values are written into the dump file as tolist literals; cap the
# constant size to keep dumps from blowing up (e.g. a 372x16 int constant is
# ~30KB of text, well under this limit).
_BOUNDARY_CONSTANT_MAX_NUMEL = 65536

# Copy-type factories: pass-through hops to the constant source.
_CONSTANT_COPY_PASSTHROUGH = {
    str(aten.lift_fresh.default),
    str(aten.lift_fresh_copy.default),
    str(aten.clone.default),
}
# Selection/shape ops replayed on the resolved tensor; python scalars only.
_CONSTANT_VIEW_OPS = {
    str(aten.slice.Tensor),
    str(aten.select.int),
    str(aten.view.default),
    str(aten.reshape.default),
    str(aten.t.default),
    str(aten.transpose.int),
    str(aten.unsqueeze.default),
    str(aten.squeeze.dim),
    str(aten._unsafe_view.default),
}
_CONSTANT_SOURCE_WALK_MAX_DEPTH = 5


def _resolve_constant_source_value(node, depth=0):
    """Resolve the constant value behind an fx source node, or None.

    Walks copy-type pass-throughs and replayed view/getitem ops; anything
    else (computed ops, symbolic args, depth) fails the walk.
    """
    if depth > _CONSTANT_SOURCE_WALK_MAX_DEPTH or not isinstance(node, torch.fx.Node):
        return None
    if node.op == "placeholder":
        graph_inputs = getattr(V.graph, "graph_inputs", None) or {}
        if str(node.name) in graph_inputs:
            return None  # runtime input, not a compile-time constant
        val = getattr(V.graph.module, str(node.name), None)
        return val if isinstance(val, (torch.Tensor, tuple, list)) else None
    if node.op != "call_function":
        return None
    target_str = str(node.target)
    args = list(node.args)
    if target_str in _CONSTANT_COPY_PASSTHROUGH:
        return _resolve_constant_source_value(args[0], depth + 1)
    is_getitem = (node.target is operator.getitem
                  or target_str.startswith("aten.__getitem__."))
    if not is_getitem and target_str not in _CONSTANT_VIEW_OPS:
        return None
    resolved = _resolve_constant_source_value(args[0], depth + 1)
    if resolved is None:
        return None

    def _resolve_arg(value):
        if isinstance(value, torch.fx.Node):
            return _resolve_constant_source_value(value, depth + 1)
        if isinstance(value, (int, bool, float)):
            return value
        return None

    call_args = [resolved]
    for arg in args[1:]:
        sub = _resolve_arg(arg)
        if sub is None:
            return None
        call_args.append(sub)
    call_kwargs = {}
    for key, value in node.kwargs.items():
        sub = _resolve_arg(value)
        if sub is None:
            return None
        call_kwargs[key] = sub
    try:
        if is_getitem:
            out = operator.getitem(*call_args)
        else:
            out = node.target(*call_args, **call_kwargs)
    except Exception:
        return None
    return out if isinstance(out, torch.Tensor) else None


def _boundary_constant_factory_store():
    # Captured values hang off V.graph: every compile gets a fresh Graph
    # object, so values are naturally isolated per compile unit (same-named
    # buffers in different compile units mean different things). When the
    # tool is off this function is never called (only the dump path reaches
    # it).
    store = getattr(V.graph, "_acc_boundary_constant_factories", None)
    if store is None:
        store = {}
        try:
            V.graph._acc_boundary_constant_factories = store
        except Exception:
            return {}
    return store


def _maybe_capture_boundary_constant_factory(buf_name, fake_val):
    # Check whether the placeholder's producing buffer is a deterministic
    # constant factory and, if so, record its value in the side table for
    # create_compile_kwargs to consume; bail out silently (honest skip
    # preserved) whenever any step does not qualify.
    try:
        if not (isinstance(fake_val, torch.Tensor) and fake_val.dim() > 0):
            return
        rule = None
        buf = V.graph.try_get_buffer(str(buf_name))
        origin = None
        if buf is not None:
            # TensorBox(.data=StorageBox) / Buffer(.data=Loops): unwrap to
            # the innermost IRNode for origin_node (assign_origin_node sets
            # it on both levels)
            data = getattr(buf, "data", buf)
            data = getattr(data, "data", data)
            origin = getattr(data, "origin_node", None)
            if isinstance(origin, torch.fx.Node):
                rule = _CONSTANT_FACTORY_FILL.get(str(origin.target))
        if rule is not None:
            kind, value_pos = rule
            if kind == "arg":
                fill_value = origin.args[value_pos] if len(origin.args) > value_pos \
                    else origin.kwargs.get("fill_value")
            else:
                fill_value = value_pos
            if not isinstance(fill_value, (int, float, bool)):
                return
            sizes = list(fake_val.shape)
            if not all(isinstance(s, (int, sympy.Integer)) for s in sizes):
                return
            shape = [int(s) for s in sizes]
            numel = 1
            for s in shape:
                numel *= s
            if numel == 0 or numel > _BOUNDARY_CONSTANT_MAX_NUMEL:
                return
            dtype = fake_val.dtype
            value = torch.full(shape, fill_value, dtype=dtype).tolist()
            _boundary_constant_factory_store()[str(buf_name)] = {
                "dtype": str(dtype).replace("torch.", ""),
                "value": value,
            }
            return
        # Copy-type factory: resolve the constant source through the bounded
        # walk; anything unresolved keeps the honest skip.
        if not isinstance(origin, torch.fx.Node):
            return
        src = _resolve_constant_source_value(origin)
        if not isinstance(src, torch.Tensor):
            return
        sizes = list(fake_val.shape)
        if not all(isinstance(s, (int, sympy.Integer)) for s in sizes):
            return
        shape = [int(s) for s in sizes]
        if src.dtype != fake_val.dtype or list(src.shape) != shape:
            return
        numel = 1
        for s in shape:
            numel *= s
        if numel == 0 or numel > _BOUNDARY_CONSTANT_MAX_NUMEL:
            return
        _boundary_constant_factory_store()[str(buf_name)] = {
            "dtype": str(src.dtype).replace("torch.", ""),
            "value": src.tolist(),
        }
    except Exception:
        return


def _get_boundary_constant_factory(name):
    # Fetch the captured constant-factory value; None when not captured
    # (not a factory / evaluation failed)
    return _boundary_constant_factory_store().get(str(name))


def create_compile_kwargs(final_kernel, fx_call_args, fx_args, view_offsets=None):
    _, kernel_call_args, _, arg_types = final_kernel.args.python_argdefs()
    # The alias/rename passes below rewrite fx_call_args in place; keep the
    # traced buffer names so the base-buffer layout lookup still works for
    # placeholders that were renamed to kernel argument names.
    _traced_arg_names = list(fx_call_args)

    # Placeholder view storage offsets, captured before the alias/rename
    # passes mutate fx_call_args: a view's graph cannot be rebuilt from the
    # base by shape/stride alone when the numel matches (row-major reshape
    # permutes the data).
    def _nonowning_view_offset(name):
        try:
            buf = V.graph.try_get_buffer(str(name))
        except Exception:
            return None
        if buf is None:
            return None
        try:
            lay = buf.get_layout()
        except Exception:
            lay = getattr(buf, "layout", None)
        view = getattr(lay, "view", None)
        if view is None:
            return None
        try:
            off = int(view.get_layout().offset)
        except Exception:
            return None
        return off if off >= 0 else None

    _placeholder_offsets = {}
    if view_offsets:
        for _i, _off in view_offsets.items():
            if isinstance(_off, int) and not isinstance(_off, bool) and _off >= 0:
                _placeholder_offsets[_i] = _off
    for _i, _call_arg in enumerate(fx_call_args):
        _off = _nonowning_view_offset(_call_arg)
        if _off is not None:
            _placeholder_offsets[_i] = _off
    # The scheduler renames mutated/aliased buffers after lowering; resolve a
    # traced name through the rename maps, but only to a real kernel argument.
    _kernel_arg_names = {str(a) for a in kernel_call_args}
    for idx, call_arg in enumerate(fx_call_args):
        if call_arg in final_kernel.args.inplace_buffers:
            fx_call_args[idx] = final_kernel.args.inplace_buffers[call_arg].other_names[-1]
            continue
        try:
            _sched = getattr(V.graph, "scheduler", None)
            _ren = (getattr(_sched, "mutation_renames", None) or {}) if _sched is not None else {}
        except Exception:
            _sched, _ren = None, {}
        resolved = _ren.get(call_arg) if _ren else None
        if resolved is None and _sched is not None:
            try:
                _real = getattr(_sched, "mutation_real_name", None) or {}
            except Exception:
                _real = {}
            for _cur, _orig in _real.items():
                if _orig == call_arg and str(_cur) in _kernel_arg_names:
                    resolved = _cur
                    break
        if resolved is not None and str(resolved) in _kernel_arg_names:
            fx_call_args[idx] = resolved
    fx_arg_shapes = [fx_arg.shape if isinstance(fx_arg, torch.Tensor) else ['ushape'] for fx_arg in fx_args]

    # add_numel 前移: 让 numel 表达式参与后续匹配, SymInt 标量输入有机会匹配到 kernel numel arg
    final_kernel.add_numel_to_call_args(final_kernel.kernel_name, kernel_call_args, arg_types)
    # add_numel 后 kernel_call_args 可能含 SymbolicCallArg (unhashable), 统一用 str 比较
    kernel_call_args_str = [str(arg) for arg in kernel_call_args]

    fx_call_args_no_dy = [arg for arg in fx_call_args if not (arg.startswith(("_", "u")))]

    if set(kernel_call_args_str) != set(fx_call_args_no_dy):
        # Handle NonOwningLayout alias
        kernel_call_args_set = set(kernel_call_args_str)
        for idx, call_arg in enumerate(fx_call_args):
            if call_arg in kernel_call_args_set:
                continue
            buf = V.graph.try_get_buffer(call_arg)
            if buf is None:
                continue
            for alias_target in buf.get_inputs_that_alias_output():
                if alias_target in kernel_call_args_set:
                    fx_call_args[idx] = alias_target
                    break

    fx_call_args_no_dy = [arg for arg in fx_call_args if not (arg.startswith(("_", "u")))]
    kernel_call_args_str_set = set(kernel_call_args_str)
    if kernel_call_args_str_set != set(fx_call_args_no_dy):
        # 区分: 不匹配的是 "标量输入" (可恢复) 还是 "buffer" (应放弃)
        fx_only = set(fx_call_args_no_dy) - kernel_call_args_str_set
        scalar_only_mismatch = True
        for buf_name in fx_only:
            if buf_name in _boundary_constant_factory_store():
                # A deterministic constant-factory buffer (e.g. ones-filled)
                # has an embeddable compile-time value — not a fatal mismatch;
                # let the mapping below handle it via -2 embedding
                continue
            buf = V.graph.try_get_buffer(buf_name)
            if buf is not None:
                scalar_only_mismatch = False
                break
        if not scalar_only_mismatch:
            _record_acc_skip("mapping_skip")
            log.warning("kernel=%s skipped: buffer mismatch (fx_only=%s)",
                        final_kernel.kernel_name, fx_only)
            return None
        # scalar_only_mismatch: SymInt 标量输入没有对应 kernel arg, 用 -1 哨兵保留位置,
        # 运行期从输出 tensor shape 反推其值 (见 npu_compare.check_accuracy_triton)

    kernel_call_args = [
        map_operators_to_strings(str(item.inner_expr)) if isinstance(item, torch._inductor.codegen.wrapper.SymbolicCallArg)
        else item
        for item in kernel_call_args
    ]
    index_map = {str(element): idx for idx, element in enumerate(kernel_call_args)}
    # Prefer the runtime kernel argument for every exact match, including
    # symbolic scalar arguments such as a numel expression.
    call_args_mapping = []
    embedded_constants = {}
    pending_tensor_inputs = []  # fx Tensor inputs with no same-named kernel arg, recovered below
    for i, element in enumerate(fx_call_args):
        element_str = str(element)
        if element_str in index_map:
            call_args_mapping.append(index_map[element_str])
        elif i < len(fx_args) and not isinstance(fx_args[i], torch.Tensor):
            # Only scalars absent from the kernel signature need a shape recipe.
            call_args_mapping.append(-1)
        else:
            # fx input is a Tensor with no kernel argument of the same name —
            # two common forms:
            # 1) the constant is passed as a real kernel argument, but the
            #    device copy renamed its buffer (prims.device_put produces e.g.
            #    `_tensor_constant0_npu0_3`), so the name match failed — mark
            #    it pending and let the 1-1 pairing below recover it;
            # 2) the constant is baked as a literal into the kernel source and
            #    the kernel genuinely has no argument for it — handled by the
            #    pending-input post-pass via the -2 embedded-constant sentinel
            #    (see below and npu_compare).
            call_args_mapping.append(None)
            pending_tensor_inputs.append(i)

    # Form-1 recovery: pair pending Tensor inputs with kernel Tensor arguments
    # not claimed by any other input (arg_types entries are torch.dtype;
    # scalar parameters are sympy type objects) so the comparison runs against
    # the real runtime buffer. Generalized from strict 1-1: the same runtime
    # data may reach the kernel as several view arguments pointing at one
    # buffer while the fx graph has a single input placeholder — pairing is
    # safe as long as all unclaimed arguments share the same call-argument
    # value (strict 1-1 is the special case). A shape-consistency guard runs
    # before pairing: do not pair when both the fx placeholder and the
    # argument buffer have concrete shapes that disagree (symbolic/unavailable
    # shapes always pass, keeping the existing 1-1 behavior), so distinct
    # tensors are never mispaired.
    matched_kernel_idx = {v for v in call_args_mapping if isinstance(v, int) and v >= 0}
    unmatched_kernel_tensors = [
        j for j, t in enumerate(arg_types)
        if isinstance(t, torch.dtype) and j not in matched_kernel_idx
    ]
    if len(pending_tensor_inputs) == 1 and unmatched_kernel_tensors:
        unmatched_values = {str(kernel_call_args[j]) for j in unmatched_kernel_tensors}
        if len(unmatched_values) == 1:
            def _pairing_shape_compatible(j):
                # Only reject when both sides have concrete int shapes that
                # disagree; symbolic or unavailable shapes always pass.
                try:
                    buf = V.graph.try_get_buffer(str(kernel_call_args[j]))
                    if buf is None:
                        return True
                    runtime_shape = [int(s) for s in buf.layout.size]
                    fx_shape = [int(s) for s in fx_args[pending_tensor_inputs[0]].shape]
                    return runtime_shape == fx_shape
                except Exception:
                    return True
            if all(_pairing_shape_compatible(j) for j in unmatched_kernel_tensors):
                call_args_mapping[pending_tensor_inputs[0]] = unmatched_kernel_tensors[0]
                pending_tensor_inputs = []
                log.debug("kernel=%s constant input paired to kernel arg %s "
                          "(same-value multi-arg fallback, unmatched=%s)",
                          final_kernel.kernel_name, unmatched_kernel_tensors[0],
                          unmatched_kernel_tensors)

    if pending_tensor_inputs and unmatched_kernel_tensors:
        # -2 embedding gate: when the kernel still has unclaimed Tensor
        # arguments it reads runtime data, so the fx input cannot be a pure
        # baked-in constant — embedding one would feed the reference a wrong
        # constant (expected = diff of the embedded constant, actual = diff of
        # per-batch varying runtime data). Without a trustworthy pairing or
        # embedding, skip honestly (pristine behavior: no dump, no
        # comparison) — never an incorrect comparison.
        unclaimed = [str(kernel_call_args[j]) for j in unmatched_kernel_tensors]
        pending = [str(fx_call_args[i]) for i in pending_tensor_inputs]
        _record_acc_skip("mapping_skip")
        log.warning("kernel=%s skipped: unclaimed kernel tensor args %s (%s) "
                    "with pending fx inputs %s",
                    final_kernel.kernel_name, unmatched_kernel_tensors, unclaimed, pending)
        return None

    for i in pending_tensor_inputs:
        # Form 2: fx input is a Tensor but the kernel has no matching
        # argument, two forms:
        # 1) a dynamo-lifted constant (torch.tensor(python_list, device=...))
        #    baked as a literal into the kernel source — fetch the real
        #    tensor from V.graph.module by name;
        # 2) a constant-factory-produced buffer (aten.full/ones/zeros, see
        #    _CONSTANT_FACTORY_FILL) — take the compile-time value captured
        #    at dump time.
        # Either source records the -2 sentinel so the comparison builds this
        # input from the embedded value (see generate_fx_graph_code /
        # npu_compare); when neither source works, keep the original skip
        # behavior (honest warning), compilation unaffected.
        entry = None
        if i < len(fx_args) and isinstance(fx_args[i], torch.Tensor):
            const_val = _get_module_tensor_constant(str(fx_call_args[i]))
            if const_val is not None:
                # Same cap as the constant-factory path: embedded values go
                # into the dump file as tolist literals, and a huge lifted
                # constant would blow the dump up to tens of MB~GB, dragging
                # down compile-time writes and compare-time imports. Over the
                # cap, entry stays None and the honest skip below applies.
                if const_val.numel() <= _BOUNDARY_CONSTANT_MAX_NUMEL:
                    entry = {
                        "dtype": str(const_val.dtype).replace("torch.", ""),
                        "value": const_val.tolist(),
                    }
            else:
                entry = _get_boundary_constant_factory(str(fx_call_args[i]))
        if entry is None:
            return None
        embedded_constants[i] = entry
        call_args_mapping[i] = -2

    # 精确配方: 对每个 -1 标量输入, 编译期求解它等于哪个 kernel arg tensor 的第几维。
    # 序列化为具体 int (kernel_arg_idx, dim), 运行期 args[kidx].shape[dim] 精确反推,
    # 不依赖 "FX 标量位置 == 输出维度序号" 的假设 (比 shape[pos] 猜测更普适)。
    def _to_sympy_expr(val):
        if val is None:
            return None
        if isinstance(val, (int, sympy.Integer)):
            return sympy.sympify(val)
        if hasattr(val, "_sympy_"):
            try:
                return val._sympy_()
            except Exception:
                return None
        try:
            return sympy.sympify(val)
        except Exception:
            return None

    scalar_resolved_from = {}
    for i, idx in enumerate(call_args_mapping):
        if idx != -1:
            continue
        scalar_expr = _to_sympy_expr(fx_args[i])
        if scalar_expr is None:
            return None
        found = None
        for j, fa in enumerate(fx_args):
            if not isinstance(fa, torch.Tensor):
                continue
            kidx = call_args_mapping[j]
            if kidx < 0:
                continue
            _shape_syms = []
            for d, dim_val in enumerate(fa.shape):
                dim_expr = _to_sympy_expr(dim_val)
                if dim_expr is None:
                    continue
                _shape_syms.append((d, dim_expr))
                if scalar_expr == dim_expr or sympy.simplify(scalar_expr - dim_expr) == 0:
                    found = (kidx, d)
                    break
            if found is None:
                # Dim-pair product: a spatial numel (H*W) matches no single
                # dim; serialize as factors and multiply at runtime.
                for _a in range(len(_shape_syms)):
                    if found is not None:
                        break
                    for _b in range(_a + 1, len(_shape_syms)):
                        _prod = _shape_syms[_a][1] * _shape_syms[_b][1]
                        if scalar_expr == _prod or sympy.simplify(scalar_expr - _prod) == 0:
                            found = [
                                (kidx, _shape_syms[_a][0]),
                                (kidx, _shape_syms[_b][0]),
                            ]
                            break
            if found is not None:
                break
        if found is None:
            # 无法从任何 tensor 的 shape 反推该 SymInt 标量 → 跳过该 kernel 精度检查 (安全, 不猜)
            _record_acc_skip("mapping_skip")
            log.warning("kernel=%s skipped: cannot resolve scalar at pos=%s from any tensor shape",
                        final_kernel.kernel_name, i)
            return None
        scalar_resolved_from[i] = found
    mismatch_indices_shapes = {}

    def is_dynamic_shape_dim(d):
        type_str = str(type(d))
        if type_str.find("torch.fx.experimental.symbolic_shapes") != -1:
            return True
        if type_str.find("torch.SymInt") != -1:
            return True
        if type_str.find("sympy") != -1:
            return True
        s = str(d).strip()
        if s.startswith("u") or s.startswith("i") or s in ("-1", "?"):
            return True
        try:
            return int(d) < 0
        except Exception:
            return True

    for i in range(len(fx_call_args)):
        if not isinstance(fx_args[i], torch.Tensor):
            continue
        reshape_shape = []
        dynamic_dim_count = 0
        for dim in fx_arg_shapes[i]:
            if is_dynamic_shape_dim(dim):
                dynamic_dim_count += 1
                reshape_shape.append(-1)
            else:
                reshape_shape.append(int(dim))
        # torch.reshape can infer one dynamic dimension from the runtime numel.
        if dynamic_dim_count > 1:
            continue
        mismatch_indices_shapes[i] = torch.Size(reshape_shape)

    # Layout recipe: the fx placeholder may be a view of the runtime buffer;
    # record its compile-time stride so the rebuild uses as_strided instead
    # of a row-major reshape.  Dynamic shapes are not recorded.
    mismatch_indices_strides = {}
    mismatch_indices_offsets = {}
    for i, shape in mismatch_indices_shapes.items():
        if i >= len(fx_args) or not isinstance(fx_args[i], torch.Tensor):
            continue
        if any(dim == -1 for dim in shape):
            continue
        try:
            strides = fx_args[i].stride()
        except Exception:
            continue
        if len(strides) != len(shape):
            continue
        if not all(isinstance(s, int) for s in strides):
            continue
        mismatch_indices_strides[i] = [int(s) for s in strides]
        if i in _placeholder_offsets:
            mismatch_indices_offsets[i] = int(_placeholder_offsets[i])

    # Symbolic layout recipes: dynamic shapes put SymInt expressions into a
    # view placeholder's size/stride, which reshape(-1) cannot express (more
    # than one unknown dim) and symbolic strides have no concrete as_strided
    # form.  Serialize each element as an int or an expression over the
    # graph's scalar inputs; the runtime resolves it and rebuilds the view
    # from the base buffer.  Concrete layouts keep the existing recipe.
    _sym_pos = {}
    for _pos in range(len(fx_call_args)):
        if _pos >= len(fx_args) or isinstance(fx_args[_pos], torch.Tensor):
            continue
        _expr = _to_sympy_expr(fx_args[_pos])
        if isinstance(_expr, sympy.Symbol) and str(_expr).isidentifier():
            _sym_pos[str(_expr)] = _pos

    def _base_dim_map(*names):
        # A symbol, or a whole dim expression, of the buffer the kernel
        # actually receives can be resolved from that runtime tensor's shape,
        # even when the graph carries no same-symbol scalar input.  Try the
        # traced name first (renames below may point at kernel argument names
        # that V.graph does not know), then the resolved one.
        _size = None
        for name in names:
            if name is None:
                continue
            try:
                _buf = V.graph.try_get_buffer(str(name))
                _size = _buf.get_size() if _buf is not None else None
            except Exception:
                _size = None
            if _size:
                break
        if not _size:
            return {}, []
        _syms = {}
        _exprs = []
        for _d, _dim in enumerate(_size):
            _expr = _to_sympy_expr(_dim)
            if _expr is None:
                continue
            if isinstance(_expr, sympy.Symbol):
                if str(_expr).isidentifier():
                    _syms.setdefault(str(_expr), _d)
            elif isinstance(_expr, sympy.Expr) and not isinstance(_expr, sympy.Integer):
                # Keep the concrete dim expression: view shapes/strides often
                # use it verbatim (e.g. H' = (H - 1)//2 + 1) instead of a
                # scalar input symbol, and the runtime base dim is exact.
                _exprs.append((_expr, _d))
        return _syms, _exprs

    def _layout_recipe(expr, base_syms, base_exprs):
        if isinstance(expr, sympy.Integer):
            return int(expr)
        for _bexpr, _d in base_exprs:
            if expr == _bexpr:
                return ["bdim", _d]
        if isinstance(expr, sympy.Symbol):
            name = str(expr)
            if name in base_syms:
                return ["bdim", base_syms[name]]
            pos = _sym_pos.get(name)
            if pos is None or not name.isidentifier():
                return None
            return ["sym", pos]
        if isinstance(expr, sympy.Add):
            args = [_layout_recipe(arg, base_syms, base_exprs) for arg in expr.args]
            return ["add"] + args if all(a is not None for a in args) else None
        if isinstance(expr, sympy.Mul):
            args = [_layout_recipe(arg, base_syms, base_exprs) for arg in expr.args]
            return ["mul"] + args if all(a is not None for a in args) else None
        if isinstance(expr, sympy.Pow):
            base, exp = expr.args
            if not isinstance(exp, sympy.Integer) or int(exp) < 0:
                return None
            base_recipe = _layout_recipe(base, base_syms, base_exprs)
            return ["pow", base_recipe, int(exp)] if base_recipe is not None else None
        return None

    def _serialize_layout_elem(value, base_syms, base_exprs):
        expr = _to_sympy_expr(value)
        if expr is None:
            return None
        recipe = _layout_recipe(expr, base_syms, base_exprs)
        if recipe is None:
            # sympy may distribute a constant over a base-dim expression
            # (e.g. 24*H' becomes 24*floor(...) + 24, possibly inside a
            # larger product); factor it back so the base dim can still be
            # recognized.
            try:
                factored = sympy.factor(expr)
            except Exception:
                factored = expr
            if factored != expr:
                recipe = _layout_recipe(factored, base_syms, base_exprs)
        return recipe

    symbolic_layouts = {}
    for i in range(len(fx_call_args)):
        if i >= len(fx_args) or not isinstance(fx_args[i], torch.Tensor):
            continue
        if i in mismatch_indices_strides:
            continue
        _base_syms, _base_exprs = _base_dim_map(
            _traced_arg_names[i] if i < len(_traced_arg_names) else None,
            fx_call_args[i])
        _size = []
        _stride = []
        _ok = True
        for _dim in fx_args[i].shape:
            _e = _serialize_layout_elem(_dim, _base_syms, _base_exprs)
            if _e is None:
                _emit = (log.warning
                         if os.environ.get("INDUCTOR_ASCEND_DEBUG_VIEW_GRAPH") == "1"
                         else log.debug)
                _emit(
                    "kernel=%s symbolic layout unsupported at pos=%s "
                    "shape=%s stride=%s syms=%s base_syms=%s base_exprs=%s",
                    final_kernel.kernel_name, i, tuple(fx_args[i].shape),
                    tuple(fx_args[i].stride()), sorted(_sym_pos), sorted(_base_syms),
                    [str(e) for e, _ in _base_exprs])
                _ok = False
                break
            _size.append(_e)
        if _ok:
            for _st in fx_args[i].stride():
                _e = _serialize_layout_elem(_st, _base_syms, _base_exprs)
                if _e is None:
                    _ok = False
                    break
                _stride.append(_e)
        if not _ok or not any(isinstance(e, (list, tuple)) for e in _size + _stride):
            continue
        try:
            _off = int(fx_args[i].storage_offset())
        except Exception:
            continue
        if _off < 0:
            continue
        symbolic_layouts[i] = {"size": _size, "stride": _stride, "offset": _off}

    return {
        "call_args_mapping": call_args_mapping,
        "mismatch_indices_shapes": mismatch_indices_shapes,
        "mismatch_indices_strides": mismatch_indices_strides,
        "mismatch_indices_offsets": mismatch_indices_offsets,
        "scalar_resolved_from": scalar_resolved_from,
        "embedded_constants": embedded_constants,
        "symbolic_layouts": symbolic_layouts,
    }


def generate_fx_graph_code(code, kernel_code, kernel_name, compile_kwargs):
    code = textwrap.indent(code, '    ')
    code_template = f"""
import os
import torch
from torch._inductor.compile_fx import clone_preserve_strides
from torch._dynamo.testing import rand_strided
from torch import device

import math
import random
import os
import tempfile
from math import inf, nan
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.npu_compare import _rebuild_symbolic_layouts

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool

file_path = os.path.abspath(__file__)
dir_path = os.path.dirname(file_path)

class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
{code}
model = GraphModule().npu()
call_args_mapping = {compile_kwargs['call_args_mapping']}
num_inputs = {compile_kwargs['num_inputs']}
num_outputs = {compile_kwargs['num_outputs']}
non_contiguous_indices = {compile_kwargs['non_contiguous_indices']}
mismatch_indices_shapes = {compile_kwargs['mismatch_indices_shapes']}
mismatch_indices_strides = {compile_kwargs.get('mismatch_indices_strides', {})}
mismatch_indices_offsets = {compile_kwargs.get('mismatch_indices_offsets', {})}
symbolic_layouts = {compile_kwargs.get('symbolic_layouts', {})}
scalar_resolved_from = {compile_kwargs.get('scalar_resolved_from', {})}
embedded_constants = {compile_kwargs.get('embedded_constants', {})}
template_input_layouts = {compile_kwargs.get('template_input_layouts', [])}
# Snapshot of the compile-time matmul precision switch (allow_hf32 →
# CANN ALLOW_MATMUL_HF32): the template bakes tf32 dot accordingly, and
# the replay run() reproduces the compile-time precision environment from
# it; None = not recorded (switch untouched).
allow_hf32 = {compile_kwargs.get('allow_hf32')!r}

async_compile = AsyncCompile()
{kernel_name} = async_compile.triton('{kernel_name}', '''
{kernel_code}
    ''', device_str='npu')

async_compile.wait(globals())
del async_compile

def run():

    stream0 = get_raw_stream(0)

    args = torch.load(os.path.join(dir_path, "data.pth"))

    call_inputs_indices = call_args_mapping[:num_inputs]
    call_outputs_indices = call_args_mapping[num_inputs:]

    args = [arg.npu() if isinstance(arg, torch.Tensor) else arg for arg in args]

    fx_args = []
    for pos, idx in enumerate(call_args_mapping):
        if idx == -1:
            # SymInt 标量输入: 单维 (kidx, d) 或维度乘积 [(kidx, d), ...]
            _recipe = scalar_resolved_from[pos]
            if isinstance(_recipe, (list, tuple)) and _recipe and isinstance(_recipe[0], (list, tuple)):
                _resolved = 1
                for _kidx, _d in _recipe:
                    _resolved *= int(args[_kidx].shape[_d])
                fx_args.append(_resolved)
            else:
                kidx, d = _recipe
                fx_args.append(int(args[kidx].shape[d]))
            continue
        if idx == -2:
            # Embedded-constant input: the value was embedded at compile time
            # (see embedded_constants); build the input from that value. It has
            # no runtime kernel argument (baked into the source), so it cannot
            # come from data.pth.
            meta = embedded_constants[pos]
            const = torch.tensor(meta["value"], dtype=getattr(torch, meta["dtype"])).npu()
            fx_args.append(const.float() if const.dtype == torch.bfloat16 else const)
            continue
        arg = args[idx]
        if isinstance(arg, int):
            fx_args.append(arg)
            continue

        if not isinstance(arg, torch.Tensor):
            arg = torch.tensor(arg).npu()
        fx_arg = clone_preserve_strides(arg).float() if arg.dtype == torch.bfloat16 else clone_preserve_strides(arg)
        if template_input_layouts and pos < len(template_input_layouts) and template_input_layouts[pos]:
            # Template input layout recipe: the kernel argument is the base
            # storage of a view/expand (e.g. the broadcast bmm's 2D weight
            # mat2); rebuild the view the kernel actually reads via as_strided
            # from the IR-recorded (size, stride) before the FX recompute.
            # When the argument already carries the recorded shape (a
            # wrapper-materialized view buffer), its clone holds the view's
            # data from offset 0 — keep the offset-free as_strided. Only the
            # shape-mismatch (base-storage) case honors the recorded offset.
            lay = template_input_layouts[pos]
            if tuple(arg.shape) == tuple(lay["size"]):
                fx_arg = torch.as_strided(fx_arg, lay["size"], lay["stride"])
            else:
                fx_arg = torch.as_strided(fx_arg, lay["size"], lay["stride"],
                                          lay.get("offset", 0))
        fx_args.append(fx_arg)

    fx_inputs = [
        fx_args[idx].contiguous() if idx in non_contiguous_indices['inputs']
        else fx_args[idx]
        for idx in range(num_inputs)
    ]
    if symbolic_layouts:
        _rebuild_symbolic_layouts(fx_args, fx_inputs, symbolic_layouts, num_inputs)
    if len(mismatch_indices_shapes):
        for ind, shape in mismatch_indices_shapes.items():
            if ind >= num_inputs:
                break
            if symbolic_layouts and ind in symbolic_layouts:
                continue
            # Rebuild from the pre-contiguous clone (runtime strides kept).
            _pre = fx_args[ind]
            _strides = mismatch_indices_strides.get(ind)
            _offset = mismatch_indices_offsets.get(ind) if mismatch_indices_offsets else None
            _rebuilt = None
            if _strides is not None and len(_strides) == len(shape):
                try:
                    _shape_numel = 1
                    for _d in shape:
                        _shape_numel *= int(_d)
                    _max_offset = 0
                    for _d, _s in zip(shape, _strides):
                        _max_offset += (int(_d) - 1) * int(_s)
                    _dims_ok = (all(int(_d) >= 0 for _d in shape)
                                and all(int(_s) >= 0 for _s in _strides))
                    # Already the recorded view (the runtime argument itself
                    # carries the placeholder layout): the historical
                    # contiguous()/reshape path is exact.
                    _is_view = (tuple(_pre.shape) == tuple(int(_d) for _d in shape)
                                and tuple(_pre.stride()) == tuple(int(_s) for _s in _strides))
                    if _dims_ok and not _is_view:
                        if _offset is not None and _offset >= 0:
                            # Base storage: rebuild the view at its
                            # compile-time storage offset.
                            if _offset + _max_offset < _pre.numel():
                                _rebuilt = torch.as_strided(_pre, shape, _strides, _offset)
                        elif (ind not in non_contiguous_indices['inputs']
                                and _shape_numel == _pre.numel()
                                and _max_offset < _pre.numel()):
                            # No offset recipe (old dump): keep the
                            # exact historical shape-only rule.
                            _rebuilt = torch.as_strided(_pre, shape, _strides)
                except Exception:
                    _rebuilt = None
            if _rebuilt is None:
                _rebuilt = fx_inputs[ind].reshape(shape)
            fx_inputs[ind] = _rebuilt
    # Replay-environment consistency: the template kernel had the
    # compile-time matmul precision switch (allow_hf32) baked into it, while
    # the eager reference follows the switch of the current process. If the
    # replay process disagrees with compile time, reference and kernel run in
    # mismatched precision modes (a tf32 kernel vs a full-fp32 reference
    # differs by ~1e-4 — a guaranteed false FAIL under fp32 tolerances, the
    # opposite of the online verdict). Set the switch to the dumped
    # compile-time state and keep it until the comparison finishes (restored
    # at the end of run()), so offline comparison runs in the same
    # environment as online.
    if allow_hf32 is not None:
        _allow_hf32_prev = torch.npu.matmul.allow_hf32
        torch.npu.matmul.allow_hf32 = allow_hf32
    model_outputs = model.forward(*fx_inputs)
    for idx, (out1, out2) in enumerate(zip(model_outputs, fx_args[num_inputs:(num_inputs + num_outputs)])):
        out1 = out1.reshape(out2.shape)
        if idx in non_contiguous_indices['outputs']:
            out2.copy_(out1)
        else:
            out2.data = out1.data

    {kernel_name}.run(*args, stream=stream0)

    for actual, expected in zip([args[i] for i in call_outputs_indices], fx_args[num_inputs:]):
        if actual.dtype != expected.dtype:
            expected = expected.to(actual.dtype)
        acc_comp_tol = npu_config.acc_comp_tol.get(actual.dtype, npu_config.acc_comp_tol['default'])
        rtol = acc_comp_tol['rtol']
        atol = acc_comp_tol['atol']
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        except Exception as e:
            print(e)

    # Restore at the end of run(), not before kernel.run(): in the replay
    # process kernel.run() re-enters maybe_run_debug → check_accuracy_triton
    # (the same path as online computes a reference and compares once more),
    # and that reference must also run in the compile-time precision mode —
    # restoring earlier would demote the re-entered comparison to a full-fp32
    # reference and re-fail the tf32-baked template kernel. The kernel itself
    # has its precision baked in and never reads this switch at execution
    # time.
    if allow_hf32 is not None:
        torch.npu.matmul.allow_hf32 = _allow_hf32_prev

if __name__ == "__main__":
    run()
"""
    return code_template

def dump_fx_graph_code(code, dump_path, traced_graph_hash):
    py_path = os.path.join(dump_path, traced_graph_hash + '.py')
    with open(py_path, 'w') as f:
        f.write(code)

def clone(x, *, memory_format=None):
    # TODO(jansel): memory format
    input_graphs = fetch_graphs(x)
    node_name = f'clone_{next(node_id)}'
    new_graph = merge_traced_graphs(input_graphs, aten.clone, node_name)
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=x.make_loader(),
        ranges=list(x.get_size()),
        traced_graph=new_graph,
        node_name=node_name
    )

def _traced_mul_scalar(x, scalar):
    # make_pointwise's alpha fast path used the stock torch mul, which creates
    # an untraced Pointwise; fetch_graphs then reads its flexible-layout stride
    # and raises NotImplementedError. Route through the tool's registered
    # aten.mul lowering so the intermediate carries a traced_graph.
    mul_lowering = lowering.lowerings.get(aten.mul.Tensor)
    return mul_lowering(x, scalar) if mul_lowering is not None else mul(x, scalar)


def make_pointwise(
        fn,
        override_return_dtype=None,
        override_device=None,
        override_fn_when_input_bool=None,
        override_fn_when_gpu_float64=None,
        allow_alpha=False,
        triton_fallback=None,
        **kwargs
):
    def inner(*inputs: TensorBox, alpha=None):
        if triton_fallback is not None and any(
                isinstance(inp, IRNode) and is_triton(inp) for inp in inputs
        ):
            # not implemented
            if allow_alpha:
                raise RuntimeError("assert allow_alpha is not allowed")
            return triton_fallback(*inputs)

        inputs = lowering.promote_constants(inputs, override_return_dtype)
        if allow_alpha:
            if alpha is not None and alpha != 1:
                inputs = list(inputs)
                inputs[-1] = _traced_mul_scalar(inputs[-1], alpha)
        else:
            if alpha is not None:
                raise RuntimeError("assert alpha is not None")
        loaders = [x.make_loader() for x in inputs]
        ranges = inputs[0].get_size()
        dtype = override_return_dtype or inputs[0].get_dtype()
        is_gpu_device = lowering.is_gpu(decode_device(inputs[0].get_device()).type)

        for other in inputs[1:]:
            if not (isinstance(other, ir.BaseConstant) or len(ranges) == len(other.get_size())):
                raise RuntimeError(f"assert ndim mismatch {fn} {ranges} {other.get_size()}")

        # in tracing, we will annotate pointwise nodes that correspond to the output of
        # a pointwise node that would have been run in eager. intermediary pointwise nodes
        # during decompositions are not annotated.
        emulate_precision_casts = (
            V.graph is not None
            and getattr(V.graph, "current_node", None) is not None
            and V.graph.current_node.meta is not None
            and V.graph.current_node.meta.get("low_precision_pointwise_barrier", False)
            and dtype in (torch.bfloat16, torch.float16)
        )

        def inner_fn(index):
            if len(index) != len(ranges):
                raise RuntimeError(f"assert wrong ndim {index} {ranges}")
            if dtype == torch.bool and override_fn_when_input_bool is not None:
                return override_fn_when_input_bool(*[load(index) for load in loaders])
            elif (
                    override_fn_when_gpu_float64
                    and is_gpu_device
                    and dtype == torch.float64
            ):
                return override_fn_when_gpu_float64(*[load(index) for load in loaders])
            else:
                inputs_loaded = []
                for load in loaders:
                    out = load(index)
                    if emulate_precision_casts:
                        downcast = ops.to_dtype(out, dtype, use_compute_types=False)
                        out = ops.to_dtype(downcast, dtype)
                    inputs_loaded.append(out)

                out = fn(*inputs_loaded)
                if emulate_precision_casts:
                    # fp16/bf16 kernels are computed in fp32. Casting down to fp16/bf16 here,
                    # then upcasting again, to emulate casts that eager would do.
                    downcast = ops.to_dtype(out, dtype, use_compute_types=False)
                    return ops.to_dtype(downcast, dtype)
                return out

        if not override_device:
            device = None
            for i in inputs:
                if lowering.is_gpu(i.get_device().type):
                    device = i.get_device()
                    break
            if not device:
                device = inputs[0].get_device()

        device = override_device or device

        input_graphs = fetch_graphs(inputs)
        node_name = f'pointwise_{next(node_id)}'
        origin_fn = fn_to_aten_fn[fn]
        new_graph = merge_traced_graphs(input_graphs, origin_fn, node_name, **kwargs)

        return Pointwise.create(
            device=device,
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            node_name=node_name,
            traced_graph=new_graph,
        )

    return inner

def to_dtype(x: TensorBox, dtype: torch.dtype, copy=False):
    src_dtype = x.get_dtype()
    if src_dtype == dtype:
        return clone(x) if copy else x

    def _to_dtype(x):
        return ops.to_dtype(x, dtype, src_dtype=src_dtype)

    register_fn_to_aten_fn(_to_dtype, aten.to.dtype)
    return make_pointwise(_to_dtype, override_return_dtype=dtype, dtype=dtype)(x)

def _make_reduction_inner(
    x, *, axis, keepdims, dtype, override_return_dtype, reduction_type=None
):
    # reduction_type kept for signature parity with upstream; the fx codegen
    # derives argmax/argmin indices itself (see codegen/ir_fx.py) and does not
    # use the logical-index tuple loader.
    if dtype is not None:
        x = to_dtype(x, dtype)
    size = x.get_size()
    axis = set(lowering._validate_reduction_axis(x, axis))

    kept_sizes = []
    kept_idx = []
    reduced_sizes = []
    reduced_idx = []
    for i in range(len(size)):
        if i in axis:
            reduced_idx.append(i)
            reduced_sizes.append(size[i])
        else:
            kept_idx.append(i)
            kept_sizes.append(size[i])

    def loader(index, reduction_index):
        if len(reduction_index) != len(reduced_idx):
            raise RuntimeError("assert reduction index length mismatch")
        if keepdims:
            if len(index) != len(size):
                raise RuntimeError("assert index size length mismatch")
            index = [index[i] for i in kept_idx]
        if len(index) != len(kept_idx):
            raise RuntimeError("assert index kept_idx length mismatch")
        new_index = [None] * (len(index) + len(reduction_index))
        for idx, var in itertools.chain(
                zip(kept_idx, index), zip(reduced_idx, reduction_index)
        ):
            new_index[idx] = var
        return inner_loader(new_index)

    if keepdims:
        new_size = list(size)
        for i in reduced_idx:
            new_size[i] = sympy.S.One
    else:
        new_size = kept_sizes

    inner_loader = x.make_loader()
    return dict(
        device=x.get_device(),
        dst_dtype=override_return_dtype or x.get_dtype(),
        src_dtype=x.get_dtype(),
        inner_fn=loader,
        ranges=new_size,
        reduction_ranges=reduced_sizes,
    )

def dump_fx_graph_code(code, dump_path, traced_graph_hash):  # noqa: F811
    py_path = os.path.join(dump_path, traced_graph_hash + '.py')
    PathManager.check_input_file_path(py_path)
    fd = os.open(py_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PathManager.DATA_DIR_AUTHORITY)
    with os.fdopen(fd, 'w') as f:
        f.write(code)

def clone(x, *, memory_format=None):  # noqa: F811
    # TODO(jansel): memory format
    try:
        input_graphs = fetch_graphs(x)
    except Exception:
        # Same boundary problem as copy_input: a view of an unrealized
        # Pointwise has no fixed stride, so fetch_graphs cannot build its
        # graph. Rebuild the view from its base instead of dropping the
        # traced graph for the clone.
        name = f"acc_boundary_clone_{next(node_id)}"
        traced_graph = _boundary_graph_for_view(x, name)
        if traced_graph is None:
            traced_graph = _boundary_graph_for_input(x, name)
        input_graphs = [traced_graph]
    node_name = f'clone_{next(node_id)}'
    new_graph = merge_traced_graphs(input_graphs, aten.clone, node_name)
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=x.make_loader(),
        ranges=list(x.get_size()),
        traced_graph=new_graph,
        node_name=node_name
    )


def _boundary_graph_for_input(irv, name):
    # Build a minimal boundary placeholder graph for an input that has no
    # traced_graph of its own. Typical case: a dynamo-lifted CPU constant
    # (torch.tensor(python_list, device='npu')) whose value is inlined into
    # the kernel source; its IR node has no name, no stride and no graph
    # (get_stride() itself raises). Matches lowering_common.fetch_graphs'
    # fallback for graph-less inputs.
    tg_i = TracedGraph()
    nd = tg_i.graph.placeholder(name)
    try:
        stride = list(irv.get_stride())
    except Exception:
        stride = ir.FlexibleLayout.contiguous_strides(list(irv.get_size()))
    nd.meta["val"] = create_fake_input(
        list(irv.get_size()), stride, irv.get_device(), irv.get_dtype()
    )
    tg_i.last_node = nd
    return tg_i


_acc_view_skip_reasons = set()


def _record_view_skip(reason):
    if reason not in _acc_view_skip_reasons:
        _acc_view_skip_reasons.add(reason)
        log.warning("boundary view rebuild skipped: %s", reason)


def _unwrap_acc_box(irv):
    # copy_input may receive TensorBox/StorageBox wrappers; the view check and
    # base lookup must see the underlying IR node.
    depth = 0
    while isinstance(irv, ir.MutableBox) and depth < 4:
        irv = irv.data
        depth += 1
    return irv


def _boundary_graph_for_view(irv, name, _depth=0):
    # Rebuild a view as a base placeholder plus the equivalent aten view op.
    # A copy_input boundary whose base is an unrealized Pointwise has no fixed
    # stride, so the old view-shaped placeholder could not be mapped to the
    # kernel's real base buffer and the whole kernel was skipped. Only
    # well-defined view kinds are handled; anything else still falls back to
    # the honest skip.
    orig_type = type(irv).__name__
    irv = _unwrap_acc_box(irv)
    if _depth > 4 or not isinstance(irv, ir.BaseView):
        _record_view_skip(
            f"not_view x={orig_type}->{type(irv).__name__}")
        return None
    base = _unwrap_acc_box(getattr(irv, "data", None))
    if base is None:
        _record_view_skip(f"no_data view={type(irv).__name__}")
        return None
    base_name = None
    try:
        base_name = base.get_name()
    except Exception:
        base_name = None
    if not base_name:
        base_name = f"acc_boundary_base_{next(node_id)}"
    try:
        base_graph = base.get_traced_graph()
    except Exception:
        base_graph = None
    if base_graph is None:
        if isinstance(base, ir.BaseView):
            base_graph = _boundary_graph_for_view(base, base_name, _depth + 1)
        if base_graph is None:
            base_graph = _boundary_graph_for_input(base, base_name)
    if base_graph is None:
        _record_view_skip(
            f"no_base_graph view={type(irv).__name__} "
            f"base={type(base).__name__} name={base_name!r}")
        return None
    try:
        if isinstance(irv, ir.PermuteView):
            return merge_traced_graphs(
                [base_graph, list(irv.dims)], aten.permute, name)
        if isinstance(irv, ir.ReinterpretView):
            layout = irv.layout
            if not isinstance(layout, ir.FixedLayout):
                _record_view_skip(
                    f"flexible_reinterpret view={type(irv).__name__} "
                    f"layout={type(layout).__name__}")
                return None
            offset = layout.offset
            if isinstance(offset, Integer):
                offset = int(offset)
            return merge_traced_graphs(
                [base_graph, list(layout.size), list(layout.stride), offset],
                aten.as_strided, name)
        if isinstance(irv, ir.View) and not isinstance(
                irv, (ir.SliceView, ir.ExpandView, ir.PermuteView)):
            return merge_traced_graphs(
                [base_graph, list(irv.get_size())], aten.reshape, name)
        _record_view_skip(f"unsupported_view view={type(irv).__name__}")
    except Exception as e:
        _record_view_skip(
            f"merge_error view={type(irv).__name__} "
            f"base={type(base).__name__} "
            f"exc={type(e).__name__}: {e}")
        return None
    return None


def lift_fresh_copy(x):
    # Stock inductor registers aten.lift_fresh_copy as a plain clone, whose
    # Pointwise carries no traced_graph; when dynamo lifts a CPU constant to
    # a graph input, prims.device_put consuming that Pointwise would crash
    # in fetch_graphs (NotImplementedError: Pointwise). Attach a traced_graph
    # so the constant path stays comparable by the accuracy tool.
    try:
        input_graphs = fetch_graphs([x])
    except Exception as e:
        # Input has no graph (typical for a lifted constant): fall back to a
        # boundary placeholder graph named after the fx input node — matching
        # the module attribute that holds the constant's real value.
        name = None
        current_node = getattr(V.graph, "current_node", None)
        if current_node is not None and current_node.args and \
                isinstance(current_node.args[0], torch.fx.Node):
            name = current_node.args[0].name
        log.debug("lift_fresh_copy: input has no traced graph (%s), "
                  "use boundary graph placeholder '%s'",
                  type(e).__name__, name or "_tensor_constant")
        input_graphs = [_boundary_graph_for_input(x, name or "_tensor_constant")]
    node_name = f'lift_fresh_copy_{next(node_id)}'
    new_graph = merge_traced_graphs(input_graphs, aten.lift_fresh_copy.default, node_name)
    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=x.make_loader(),
        ranges=list(x.get_size()),
        traced_graph=new_graph,
        node_name=node_name
    )


def pointwise_cat(inputs, dim=0):
    inputs_ranges: list[tuple[sympy.Expr, sympy.Expr]] = []
    prev_end = 0
    for inp in inputs:
        inputs_ranges.append((prev_end, prev_end + inp.get_size()[dim]))
        prev_end = inputs_ranges[-1][-1]

    inputs_loaders = [inp.make_loader() for inp in inputs]

    def inner_fn(idx):
        idx_dim = ops.index_expr(idx[dim], torch.int64)

        masks = []
        masked_loads = []
        for i in range(len(inputs)):
            start = (
                ops.constant(0, torch.int64)
                if i == 0
                else ops.index_expr(inputs_ranges[i][0], torch.int64)
            )
            end = ops.index_expr(inputs_ranges[i][1], torch.int64)

            start_cond = ops.ge(idx_dim, start)
            end_cond = ops.lt(idx_dim, end)
            if i == 0:
                mask = end_cond
            elif i == len(inputs) - 1:
                mask = start_cond
            else:
                mask = ops.and_(start_cond, end_cond)

            masks.append(mask)
            idx_load = list(idx)

            idx_load[dim] = Identity(idx_load[dim] - inputs_ranges[i][0])

            masked_loads.append(
                ops.masked(
                    mask,
                    lambda: inputs_loaders[i](idx_load),
                    0.0,
                ),
            )

        next_val = masked_loads[-1]
        for i in range((len(inputs)) - 2, -1, -1):
            next_val = ops.where(
                masks[i],
                masked_loads[i],
                next_val,
            )
        return next_val

    new_size = list(inputs[0].get_size())
    new_size[dim] = inputs_ranges[-1][-1]

    input_graphs = fetch_graphs(inputs)
    node_name = f'cat_{next(node_id)}'
    new_graph = merge_traced_graphs([input_graphs], aten.cat, node_name, dim=dim)

    return Pointwise.create(
        device=inputs[0].get_device(),
        dtype=inputs[0].get_dtype(),
        inner_fn=inner_fn,
        ranges=new_size,
        traced_graph=new_graph,
        node_name=node_name,
    )

def _register_npu_inductor_fallbacks_fx(make_reduction):

    def transform_args(
            args: List[Any],
            kwargs: Dict[str, Any],
            broadcast: bool,
            type_promotion_kind: Optional[ELEMENTWISE_TYPE_PROMOTION_KIND],
            convert_input_to_bool: bool,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        args_indices = [i for i, x in enumerate(args) if isinstance(x, TensorBox)]
        kwargs_indices = [k for k, v in kwargs.items() if isinstance(v, TensorBox)]
        # check that there's something to transform
        if not args_indices and not kwargs_indices:
            return args, kwargs

        if type_promotion_kind or convert_input_to_bool:
            if convert_input_to_bool:
                dtype = torch.bool
            else:
                # this is a crude approximation for promoting args
                promoting_args = [
                    a
                    for a in args
                    if isinstance(a, (Number, sympy.Basic)) or hasattr(a, "dtype")
                ]
                # only consider tensor kwargs for promotion, for now
                promoting_args.extend(a for a in kwargs.values() if hasattr(a, "dtype"))
                dtype = lowering.get_promoted_dtype(
                    *promoting_args, type_promotion_kind=type_promotion_kind  # type: ignore[arg-type]
                )

            device = (
                args[args_indices[0]] if args_indices else kwargs[kwargs_indices[0]]
            ).get_device()

            # sometimes args are an immutable list so we can't mutate them
            def promote(arg):
                if isinstance(arg, TensorBox):
                    return to_dtype(arg, dtype)
                elif isinstance(arg, ir.Constant):
                    return ir.Constant(value=arg.value, dtype=dtype, device=device)
                else:
                    return arg

            args = [promote(a) for a in args]
            kwargs = {k: promote(v) for k, v in kwargs.items()}

        if broadcast:
            broadcasted = broadcast_tensors(
                *list(
                    itertools.chain(
                        (args[i] for i in args_indices),
                        (kwargs[k] for k in kwargs_indices),
                    )
                )
            )
            size = list(broadcasted[0].get_size())

            for i, x in zip(args_indices, broadcasted[: len(args_indices)]):
                args[i] = x
            for k, x in zip(kwargs_indices, broadcasted[len(args_indices):]):
                kwargs[k] = x

            for i in range(len(args)):
                if isinstance(args[i], ir.Constant):
                    args[i] = ExpandView.create(args[i], size)
            for k in kwargs:
                if isinstance(kwargs[k], ir.Constant):
                    kwargs[k] = ExpandView.create(kwargs[k], size)

        return args, kwargs

    def _register_lowering(
            aten_fn, decomp_fn, broadcast, type_promotion_kind, convert_input_to_bool
    ):

        """
        Add a lowering to lowerings dict

        Arguments:
            aten_fn: torch.ops.aten.* fn we are lowering
            decomp_fn: alternate implementation on our IR
            broadcast: True to apply broadcasting to tensor inputs
            type_promotion_kind: kind of type promotion applied to tensor inputs, `None` means no type promotion
            convert_input_to_bool: some logical ops require inputs are converted to bool
        """

        @functools.wraps(decomp_fn)
        def wrapped(*args, **kwargs):
            args: List[Any] = list(args)
            kwargs: Dict[str, Any] = dict(kwargs)
            unpacked = False
            #  maybe we need to use pytrees here
            if len(args) == 1 and isinstance(args[0], (list, tuple)):
                unpacked = True
                args = list(args[0])

            if not all(
                    (fn in lowering.fallbacks or lowering.in_namespace(fn, "_c10d_functional")) for fn in aten_fn
            ):
                # explicitly assert for "out=" ops for better error messages
                if any(x == "out" for x in kwargs.keys()):
                    raise RuntimeError("assert out= ops aren't yet supported")

            args, kwargs = transform_args(
                args, kwargs, broadcast, type_promotion_kind, convert_input_to_bool
            )

            if unpacked:
                args = [args]

            out = decomp_fn(*args, **kwargs)
            validate_ir(out)

            return out

        aten_fn = lowering.get_overloads(aten_fn)

        lowering.lowerings.update(dict.fromkeys(aten_fn, wrapped))
        return wrapped

    def register_lowering(
            aten_fn,
            broadcast=False,
            type_promotion_kind=lowering.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            convert_input_to_bool=False,
    ):

        """
        Shim to support decorator syntax.
        """
        return functools.partial(
            _register_lowering,
            aten_fn,
            broadcast=broadcast,
            type_promotion_kind=type_promotion_kind,
            convert_input_to_bool=convert_input_to_bool,
        )

    @register_lowering(prims.convert_element_type, type_promotion_kind=None)
    def _convert_element_type(x: TensorBox, dtype: torch.dtype):
        if dtype.is_complex or x.get_dtype().is_complex:
            if x.get_size():
                # Decompose since aa aten fallback is more friendly for c++ codegen.
                # This decomposition doesn't work for empty tensor, which needs more investigation.
                dst = empty_like(x, dtype=dtype)
                ir.InplaceCopyFallback.create(dst, x)
                return dst
            else:
                return lowering.fallback_handler(
                    prims.convert_element_type.default, add_to_fallback_set=False
                )(x, dtype)
        return to_dtype(x, dtype, copy=True)

    def register_pointwise(
            aten_fn,
            name=None,
            broadcast=True,
            type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            convert_input_to_bool=False,
            override_return_dtype=None,
            override_fn_when_input_bool=None,
            allow_alpha=False,
            use_libdevice_for_f64=False,
            triton_fallback=None,
    ):
        """A pointwise function that maps ops.{name} to inputs"""
        name = name or aten_fn.__name__
        fn = ops_wrapper(name)
        if use_libdevice_for_f64:
            fn_libdevice = ops_wrapper("libdevice_" + name)
            lowering.register_op_dtype_propagation_rules(
                "libdevice_" + name, type_promotion_kind, override_return_dtype
            )

        lowering.register_op_dtype_propagation_rules(
            name, type_promotion_kind, override_return_dtype
        )

        if override_fn_when_input_bool is not None:
            override_fn_when_input_bool = ops_wrapper(override_fn_when_input_bool)

        fn = register_fn_to_aten_fn(fn, aten_fn)

        fn = make_pointwise(
            fn,
            override_return_dtype=override_return_dtype,
            override_fn_when_input_bool=override_fn_when_input_bool,
            override_fn_when_gpu_float64=fn_libdevice if use_libdevice_for_f64 else None,
            # type: ignore[possibly-undefined]
            allow_alpha=allow_alpha,
            triton_fallback=triton_fallback,
        )
        fn = register_lowering(
            aten_fn,
            broadcast=broadcast,
            type_promotion_kind=type_promotion_kind,
            convert_input_to_bool=convert_input_to_bool,
        )(fn)

        if hasattr(prims, name):
            register_lowering(
                getattr(prims, name),
                type_promotion_kind=None,
                convert_input_to_bool=convert_input_to_bool,
            )(fn)
        return fn

    @register_lowering(aten.where, broadcast=False, type_promotion_kind=None)
    def where(cond, a, b):
        def fn(*args):
            return ops.where(*args)

        if isinstance(a, (float, int)):
            a = lowering.constant_like(a)(b)
        if isinstance(b, (float, int)):
            b = lowering.constant_like(b)(a)

        args = [cond, a, b]
        dtype = lowering.get_promoted_dtype(
            args[1], args[2], type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
        indices = [i for i, x in enumerate(args) if isinstance(x, TensorBox)]
        for i, x in zip(indices, broadcast_tensors(*[args[i] for i in indices])):
            args[i] = x
        for i in range(len(args)):
            if isinstance(args[i], ir.Constant):
                args[i] = ExpandView.create(args[i], list(args[indices[0]].get_size()))
        register_fn_to_aten_fn(fn, aten.where)
        return make_pointwise(fn, override_return_dtype=dtype)(
            args[0], to_dtype(args[1], dtype), to_dtype(args[2], dtype)
        )

    @register_lowering(aten.broadcast_tensors, broadcast=False, type_promotion_kind=None)
    def broadcast_tensors(*inputs):
        if len(inputs) == 1 and isinstance(inputs[0], (list, tuple)):
            return broadcast_tensors(*inputs[0])
        target: List[sympy.Expr] = functools.reduce(
            lowering.broadcast_symbolic_shapes, [x.get_size() for x in inputs], []
        )
        outputs = []
        for x in inputs:
            sizes = x.get_size()
            if len(sizes) != len(target) or any(
                    (
                        (
                            V.graph.sizevars.shape_env.evaluate_expr(
                                sympy.Eq(a, 1), size_oblivious=True
                            )
                            and not V.graph.sizevars.shape_env.evaluate_expr(
                                sympy.Eq(b, 1), size_oblivious=True
                            )
                        )
                        or (
                            not V.graph.sizevars.shape_env.evaluate_expr(
                                sympy.Eq(a, 1), size_oblivious=True
                            )
                            and V.graph.sizevars.shape_env.evaluate_expr(
                                sympy.Eq(b, 1), size_oblivious=True
                            )
                        )
                    )
                    for a, b in zip(sizes, target)
            ):
                x = expand(x, target)
            outputs.append(x)
        return outputs

    @register_lowering(aten.squeeze, type_promotion_kind=None)
    def squeeze(x, dim=None):
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be instance of TensorBox")

        if dim is None:
            return TensorBox(SqueezeView.create(x.data))

        dim = (
            V.graph.sizevars.guard_int(dim)
            if isinstance(dim, (int, sympy.Expr))
            else tuple(V.graph.sizevars.guard_int(d) for d in dim)
        )
        dim = canonicalize_dims(len(x.get_size()), dim)  # type: ignore[call-overload]
        dims = set((dim,) if not isinstance(dim, tuple) else dim)

        new_shape = []
        for d, s in enumerate(x.get_size()):
            if not (
                    d in dims
                    and V.graph.sizevars.evaluate_expr(sympy.Eq(s, 1), size_oblivious=True)
            ):
                new_shape.append(s)

        # squeeze does nothing if the size isn't 1
        return view(x, new_shape) if new_shape != x.get_size() else x

    @register_lowering([aten.squeeze_])
    def squeeze_(x, dim=None):
        val = squeeze(x, dim)
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        if not isinstance(val, TensorBox):
            raise RuntimeError("assert val should be  instance of TensorBox")
        x.data = val.data
        return x

    @register_lowering(aten.isinf)
    def isinf(x):
        if lowering.is_integer_type(x):
            return full_like(x, False, dtype=torch.bool)
        fn = ops_wrapper("isinf")
        register_fn_to_aten_fn(fn, aten.isinf)
        return make_pointwise(fn, override_return_dtype=torch.bool)(x)

    @register_lowering(aten.isnan)
    def isnan(x):
        if lowering.is_integer_type(x):
            return full_like(x, False, dtype=torch.bool)
        fn = ops_wrapper("isnan")
        register_fn_to_aten_fn(fn, aten.isnan)
        return make_pointwise(fn, override_return_dtype=torch.bool)(x)

    @register_lowering(aten.ceil)
    def ceil(x):
        if lowering.is_integer_type(x):
            return clone(x)
        fn = ops_wrapper("ceil")
        register_fn_to_aten_fn(fn, aten.ceil)
        return make_pointwise(fn)(x)

    @register_lowering(aten.floor)
    def floor(x):
        if lowering.is_integer_type(x):
            return clone(x)
        fn = ops_wrapper("floor")
        register_fn_to_aten_fn(fn, aten.floor)
        return make_pointwise(fn)(x)

    @register_lowering(aten.round.default)
    def round(x):
        if lowering.is_integer_type(x):
            return clone(x)
        else:
            fn = ops_wrapper("round")
            register_fn_to_aten_fn(fn, aten.round)
            return make_pointwise(fn)(x)

    @register_lowering(aten.trunc)
    def trunc(x):
        if lowering.is_integer_type(x):
            return clone(x)
        fn = ops_wrapper("trunc")
        register_fn_to_aten_fn(fn, aten.trunc)
        return make_pointwise(fn)(x)

    @register_lowering(aten.expand, type_promotion_kind=None)
    def expand(x, sizes):
        from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

        (x,) = lowering.promote_constants([x])
        if isinstance(x, ir.BaseConstant):
            return ExpandView.create(x, tuple(sizes))
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        if not isinstance(sizes, (list, tuple)):
            raise RuntimeError("assert x should be  instance of (list, tuple)")
        if tuple(x.get_size()) == tuple(sizes):
            return x

        if not free_unbacked_symbols(x.get_size()):
            x_size_product = V.graph.sizevars.optimization_hint(sympy_product(x.get_size()))
            # It would be better to realize the input if any of its sizes
            # are unbacked, because typically the size will be non-zero.  However,
            # this cannot be done directly as below as we'll choke on the size_hint
            # here
            if x_size_product > 0 and not free_unbacked_symbols(sizes):
                # maybe realize input before broadcasting it
                x.mark_reuse(
                    V.graph.sizevars.optimization_hint(sympy_product(sizes)) // x_size_product
                )
        input_graphs = fetch_graphs([x.data, tuple(sizes)])
        node_name = f'expand_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.expand, node_name)
        return TensorBox(ExpandView.create(x.data, tuple(sizes), traced_graph=new_graph, node_name=node_name))

    @register_lowering(aten.expand_as, type_promotion_kind=None)
    def expand_as(x, y):
        return expand(x, y.get_size())

    def to_device(x: TensorBox, device: torch.device, *, copy=False, non_blocking=False):
        device = decode_device(device)
        if x.get_device() == device:
            return clone(x) if copy else x
        input_graphs = fetch_graphs([x, device])
        node_name = f'device_put_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, prims.device_put, node_name, non_blocking=non_blocking)
        out_data = ir.DeviceCopy.create(x, device, non_blocking)
        out_data._post_init_setattr("traced_graph", new_graph)
        out_data._post_init_setattr("node_name", node_name)
        out = TensorBox.create(out_data)
        return out

    @register_lowering(prims.device_put, type_promotion_kind=None)
    def _device_put(x: TensorBox, device: torch.device, non_blocking=False):
        return to_device(x, device, copy=True, non_blocking=non_blocking)

    @register_lowering(aten.repeat)
    def repeat(x, repeats):
        input_graphs = fetch_graphs([x, repeats])
        node_name = f'repeat_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.repeat, node_name)
        old_size = list(x.get_size())
        if len(repeats) > len(old_size):
            old_size = [sympy.S.One] * (len(repeats) - len(old_size)) + old_size
            x = view(x, list(old_size))
        if len(repeats) != len(x.get_size()):
            raise RuntimeError("assert repeat should have same size as x.size")

        new_size = list(x.get_size())

        zero_tensor = False
        for i in range(len(repeats)):
            if repeats[i] == 0:
                zero_tensor = True
            new_size[i] = new_size[i] * repeats[i]

        if zero_tensor:
            return empty(new_size, dtype=x.get_dtype(), device=x.get_device())
        if all((a == 1 or b == 1) for a, b in zip(repeats, old_size)):
            return clone(expand(x, new_size))

        x_loader: Callable[[Any], Any]

        def inner_fn(index):
            if len(index) != len(repeats):
                raise RuntimeError("assert repeat should have same length as repeats")
            index = list(index)
            for i in range(len(repeats)):
                if repeats[i] != 1:
                    if old_size[i] == 1:
                        index[i] = sympy.S.Zero
                    else:
                        index[i] = ModularIndexing(index[i], 1, old_size[i])
            return x_loader(index)

        old_size_product = V.graph.sizevars.optimization_hint(sympy_product(old_size))
        if old_size_product > 0:
            # maybe realize the input
            x.mark_reuse(
                V.graph.sizevars.optimization_hint(sympy_product(new_size)) // old_size_product
            )

        x_loader = x.make_loader()
        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=list(new_size),
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering(aten._unsafe_view, type_promotion_kind=None)
    @register_lowering(aten.view, type_promotion_kind=None)
    @register_lowering(aten.reshape, type_promotion_kind=None)
    def view(x, sizes):
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        if not isinstance(sizes, (list, tuple)):
            raise RuntimeError("assert sizes should be  instance of (list, tuple)")
        input_graphs = fetch_graphs([x.data, sizes])
        node_name = f'view_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.reshape, node_name)
        return TensorBox(View.create(x.data, sizes, traced_graph=new_graph, node_name=node_name))

    @register_lowering(aten.permute, type_promotion_kind=None)
    def permute(x, dims):
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        if not isinstance(dims, (list, tuple)):
            raise RuntimeError("assert dims should be  instance of (list, tuple)")
        input_graphs = fetch_graphs([x.data, dims])
        node_name = f'permute_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.permute, node_name)
        return TensorBox(PermuteView.create(x.data, tuple(dims), traced_graph=new_graph, node_name=node_name))

    @register_lowering(aten.slice, type_promotion_kind=None)
    def slice_(x, dim=0, start=0, end=2 ** 63, step=1, clamp=True):
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        dim = _validate_dim(x, dim, 0)
        input_graphs = fetch_graphs([x.data])
        node_name = f'slice_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.slice, node_name, dim=dim, start=start, end=end, step=step)

        return TensorBox(
            ir.SliceView.create(x.data, dim, start, end, step, traced_graph=new_graph, node_name=node_name))

    @register_lowering(aten.select, type_promotion_kind=None)
    def select(x, dim, idx):
        idx = View.handle_negative_index(idx, x.get_size()[dim])
        return squeeze(slice_(x, dim, idx, idx + 1), dim)

    @register_lowering(aten.unbind, type_promotion_kind=None)
    def unbind(x, dim=0):
        dim = _validate_dim(x, dim, 0)
        x_size = V.graph.sizevars.guard_int(x.get_size()[dim])
        result = [select(x, dim, i) for i in range(x_size)]
        return result

    @register_lowering(aten.unsqueeze, type_promotion_kind=None)
    def unsqueeze(x, dim):
        dim = _validate_dim(x, dim, 1)
        new_shape = list(x.get_size())
        new_shape.insert(dim, sympy.S.One)
        return view(x, new_shape)

    @register_lowering(aten.unsqueeze_, type_promotion_kind=None)
    def unsqueeze_(x, dim):
        val = unsqueeze(x, dim)
        if not isinstance(x, TensorBox):
            raise RuntimeError("assert x should be  instance of TensorBox")
        if not isinstance(val, TensorBox):
            raise RuntimeError("assert val should be  instance of TensorBox")
        x.data = val.data
        return x

    def _validate_dim(x, dim, offset=0):
        dim = V.graph.sizevars.shape_env.evaluate_expr(sympy.sympify(dim))
        ndim = len(x.get_size())
        if dim < 0:
            dim += ndim + offset
        if not (0 <= dim < ndim + offset):
            raise RuntimeError(f"assert  dim {dim} is out of bounds. Expected: 0 <= dim < {ndim + offset}")
        return dim

    @register_lowering(aten.copy, type_promotion_kind=None)
    def copy(self, src, non_blocking=False):
        x = src
        if self.get_device() != src.get_device():
            x = lowering.to_device(x, self.get_device())
        if self.get_dtype() != src.get_dtype():
            x = to_dtype(x, self.get_dtype())

        if self.get_size() != src.get_size():
            out = expand(x, self.get_size())
            return clone(out)
        return clone(x)

    @register_lowering(prims.iota)
    def iota(
            length,
            *,
            start,
            step,
            dtype,
            device,
            requires_grad,
    ):
        def fn(index):
            return ops.index_expr(step * index[0] + start, dtype=dtype)

        node_name = f'iota_{next(node_id)}'
        new_graph = merge_traced_graphs([length], prims.iota, node_name,
                                        start=start, step=step,
                                        dtype=dtype, device=device,
                                        requires_grad=requires_grad)
        return Pointwise.create(
            device=decode_device(device),
            dtype=dtype,
            inner_fn=fn,
            ranges=[length],
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering(aten.select_scatter, type_promotion_kind=None)
    def select_scatter(x, src, dim: int, index: int):
        if x.get_dtype() != src.get_dtype():
            raise RuntimeError(f"assert Expected dtype {src.get_dtype()}, but got {x.get_dtype()}")
        input_graphs = fetch_graphs([x, src, dim, index])
        node_name = f'select_scatter_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.select_scatter, node_name)
        x_loader = x.make_loader()
        dim = _validate_dim(x, dim, 0)
        if V.graph.sizevars.evaluate_expr(sympy.Lt(index, 0)):
            index = index + x.get_size()[dim]
        V.graph.sizevars.check_leq(0, index)  # type: ignore[arg-type]
        V.graph.sizevars.check_lt(index, x.get_size()[dim])  # type: ignore[arg-type]
        src = expand(unsqueeze(src, dim), x.get_size())
        src_loader = src.make_loader()

        def inner_fn(idx):
            return ops.where(
                ops.eq(
                    ops.index_expr(idx[dim], torch.int32),
                    ops.index_expr(index, torch.int32),
                ),
                src_loader(idx),
                x_loader(idx),
            )

        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=list(x.get_size()),
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering(aten.slice_scatter, type_promotion_kind=None)
    def slice_scatter(x, src, dim=0, start=None, end=None, step=1):
        if x.get_dtype() != src.get_dtype():
            raise RuntimeError(f"assert Expected dtype {src.get_dtype()}, but got {x.get_dtype()}")
        input_graphs = fetch_graphs([x, src])
        node_name = f'slice_scatter_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.slice_scatter, node_name,
                                        dim=dim,
                                        start=start,
                                        end=end,
                                        step=step)
        x_loader = x.make_loader()
        dim = _validate_dim(x, dim, 0)
        dim_size = x.get_size()[dim]

        start, end = ir.SliceView.normalize_start_end(x, dim, start, end)

        src_size = list(x.get_size())
        src_size[dim] = FloorDiv(end - start + (step - 1), step)
        src = expand(src, src_size)
        src_loader = src.make_loader()

        def inner_fn(idx):
            if start == 0 and end == dim_size and step == 1:
                # selecting every element is the same as just src.clone()
                return src_loader(idx)

            idx_dim = ops.index_expr(idx[dim], torch.int64)
            src_idx = list(idx)
            src_idx[dim] = FloorDiv(idx[dim] - start, step)

            mask = []
            if start != 0:
                mask.append(
                    ops.ge(
                        idx_dim,
                        ops.index_expr(sympy.expand(start), torch.int64),
                    )
                )
            if end != dim_size:
                mask.append(
                    ops.lt(
                        idx_dim,
                        ops.index_expr(sympy.expand(end), torch.int64),
                    )
                )
            if step != 1:
                mask.append(
                    ops.eq(
                        ops.index_expr(
                            ModularIndexing(idx[dim] - start, 1, step), torch.int64
                        ),
                        ops.constant(0, torch.int64),
                    )
                )
            if not mask:
                raise RuntimeError("assert mask cannot be empty")
            mask = functools.reduce(ops.and_, mask)
            src_val = ops.masked(
                mask,
                lambda: src_loader(src_idx),
                0 if lowering.is_integer_type(x) else 0.0,
            )
            return ops.where(
                mask,
                src_val,
                x_loader(idx),
            )

        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=list(x.get_size()),
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering([torch.tensor, aten.scalar_tensor])
    def tensor(data, *, dtype=None, device=None, layout=None, pin_memory=False):
        lowering.assert_nyi(layout in (None, torch.strided), f"layout={layout}")
        lowering.assert_nyi(not pin_memory, "pin_memory")
        input_graphs = fetch_graphs([data])
        node_name = f'tensor_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.scalar_tensor, node_name,
                                        dtype=dtype,
                                        device='npu',
                                        layout=layout,
                                        pin_memory=False)
        if isinstance(lowering._unwrap(data), int):
            dtype = dtype or torch.int64
        else:
            dtype = dtype or torch.get_default_dtype()

        ranges: List[sympy.Expr] = []

        if isinstance(data, sympy.Basic):

            def inner_fn(index):
                return ops.index_expr(data, dtype)

        elif isinstance(data, (float, int)):

            def inner_fn(index):
                return ops.constant(data, dtype)

        elif len(data) == 0 or isinstance(data[0], (float, int)) and len(data) <= 8:
            # inline small tensors
            ranges.append(sympy.Integer(len(data)))

            def inner_fn(index):
                def binary_search(start, end):
                    if start >= end:
                        raise RuntimeError(f"assert start ({start}) must be less than end ({end})")
                    if end - start == 1:
                        return ops.constant(data[start], dtype)
                    mid = (end - start) // 2 + start
                    return ops.where(
                        ops.lt(
                            ops.index_expr(index[0], torch.int64),
                            ops.constant(mid, torch.int64),
                        ),
                        binary_search(start, mid),
                        binary_search(mid, end),
                    )

                if len(data) == 0:
                    return ops.constant(0, dtype)
                return binary_search(0, len(data))

        else:
            return V.graph.add_tensor_constant(
                torch.tensor(data, dtype=dtype, device=device)
            )

        return Pointwise.create(
            device=decode_device(device),
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            traced_graph=new_graph,
            node_name=node_name
        )

    def tensor_constructor(fill_value):
        # torch.zeros, torch.ones, etc
        def inner(
                *size,
                names=None,
                dtype=None,
                device=None,
                layout=None,
                pin_memory=False,
                memory_format=None,
        ):
            lowering.assert_nyi(names is None, "named tensors")
            lowering.assert_nyi(layout in (None, torch.strided), f"layout={layout}")
            lowering.assert_nyi(not pin_memory, "pin_memory")
            device = decode_device(device)
            dtype = dtype or torch.get_default_dtype()
            if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)):
                size = tuple(size[0])
            # See pytorch issues 118102
            # All sizes at lowering time should be sympy.Symbol, not SymInt!
            for s in size:
                if isinstance(s, torch.SymInt):
                    raise RuntimeError("assert s must not be of type torch.SymInt")
            size = [sympy.expand(s) for s in size]
            return _full(fill_value, device, dtype, size)

        return inner

    def _full(fill_value, device, dtype, size):
        value = fill_value
        if not isinstance(fill_value, (int, float)) and hasattr(value, "value"):
            value = value.value

        if isinstance(value, (int, float)):

            def inner_fn(index):
                return ops.constant(value, dtype)

        elif isinstance(value, sympy.Basic):

            def inner_fn(index):
                return ops.index_expr(value, dtype)

        else:
            if len(value.get_size()) != 0:
                raise RuntimeError("assert value should be equal to 0")
            value_loader = value.make_loader()

            def inner_fn(index):
                return value_loader([])

        node_name = f'full_{next(node_id)}'
        new_graph = merge_traced_graphs([size, fill_value], aten.full.default, node_name,
                                        device='npu', dtype=dtype, layout=torch.strided, pin_memory=False)

        return Pointwise.create(
            device=device,
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=list(size),
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering(aten.empty_strided)
    def empty_strided(
            size, stride, *, dtype=None, layout=None, device=None, pin_memory=None
    ):
        if not isinstance(size, (list, tuple)):
            raise RuntimeError("assert Expected list or tuple")
        if stride is not None and not isinstance(stride, (list, tuple)):
            raise RuntimeError("assert Expected list or tuple or None")
        lowering.assert_nyi(not pin_memory, "pin_memory")
        lowering.assert_nyi(layout in (None, torch.strided), f"layout={layout}")
        dtype = lowering.decode_dtype(dtype) or torch.get_default_dtype()
        device = device or torch.tensor(0.0).device
        device = decode_device(device)
        pointwise = _full(fill_value=0, device=device, dtype=dtype, size=size)
        pointwise.realize()
        buffer = pointwise.data.data
        # explicitly set ranges to zeros in order to make a NopKernelSchedulerNode
        buffer.data = lowering.dataclasses.replace(buffer.data, ranges=[0] * len(size))
        if not isinstance(buffer, ir.ComputedBuffer):
            raise RuntimeError("assert Expected ir.ComputedBuffer")
        size = [sympy.expand(s) for s in size]
        stride = (
            [sympy.expand(s) for s in stride]
            if stride
            else ir.FlexibleLayout.contiguous_strides(size)
        )
        buffer.layout = ir.FixedLayout(
            device=device,
            dtype=dtype,
            size=size,
            stride=stride,
        )
        return pointwise

    @register_lowering([torch.empty, aten.empty])
    def empty(
            *size,
            names=None,
            dtype=None,
            layout=None,
            device=None,
            pin_memory=None,
            memory_format=None,
    ):
        lowering.assert_nyi(names is None, "named tensors")
        device = decode_device(device)
        if len(size) == 1 and isinstance(size[0], (list, tuple, torch.Size)):
            size = tuple(size[0])
        return empty_strided(
            size, None, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
        )

    @register_lowering([torch.full, aten.full])
    def full(size, fill_value, **kwargs):
        if kwargs.get("dtype") is None:
            raise RuntimeError("assert kwargs dtype should be handled by decomposition")
        return tensor_constructor(fill_value)(size, **kwargs)

    register_lowering(aten.clone)(clone)
    register_lowering(aten.lift_fresh_copy)(lift_fresh_copy)

    @register_lowering(aten.constant_pad_nd, type_promotion_kind=None)
    def constant_pad_nd(x, padding, fill_value=0):
        if (len(padding) % 2) != 0:
            raise RuntimeError("assert len(padding) must % 2=0")

        input_graphs = fetch_graphs([x, padding])
        node_name = f'constand_pad_nd_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.constant_pad_nd, node_name, value=fill_value)

        if all(p == 0 for p in padding):
            return clone(x)

        sizes = x.get_size()

        bounds = list(reversed(list(zip(padding[::2], padding[1::2]))))
        n = len(sizes) - len(bounds)

        # if padding is a complicated expression, hoist it
        bounds_precomp: List[Tuple[sympy.Symbol, Any]] = []
        for low, high in bounds:
            bounds_precomp.append((V.graph.sizevars.lookup_precomputed_size(low), high))  # type: ignore[arg-type]

        output_size = list(sizes[:n])
        mask_sizes = []
        for (low, high), size in zip(bounds, sizes[n:]):
            mask_sizes.append(size)
            output_size.append(sympy.expand(size + low + high))
        if len(output_size) != len(sizes):
            raise RuntimeError("assert len(output_size) must equal to len(sizes)")
        fill_value = dtype_to_type(x.get_dtype())(fill_value)

        def mask(index):
            mask = []
            for idx, (low, high), length in zip(index[n:], bounds, mask_sizes):
                if low != 0:
                    mask.append(lowering.range_mask_low(idx, 0))
                if high != 0:
                    mask.append(lowering.range_mask_high(idx, length))
            mask = functools.reduce(ops.and_, mask)
            return ops.masked(mask, lambda: x_loader(index), fill_value)

        def offset_fn(index):
            new_index = list(index[:n])
            for idx, (low, high) in zip(index[n:], bounds_precomp):
                new_index.append(idx - low)
            if len(new_index) != len(index):
                raise RuntimeError("assert len(new_index) must equal len(index)")
            return mask(new_index)

        x_loader = x.make_loader()
        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=offset_fn,
            ranges=output_size,
            traced_graph=new_graph,
            node_name=node_name
        )

    @make_pointwise
    @register_to_aten(aten_fn=aten.pow)
    def pow_native(a, b):
        return ops.pow(a, b)

    @register_lowering(aten.pow, broadcast=True)
    def pow(a, b):
        if isinstance(b, float) and b == int(b):
            return pow(a, int(b))
        elif isinstance(b, float) and b == 0.5:
            return sqrt(a)
        elif isinstance(b, int) and b == 1:
            return clone(a)

        input_graphs = fetch_graphs([a, b])
        node_name = f'pointwise_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, aten.pow, node_name)

        # Type promotion ensures all tensor arguments have the same type
        dtype = next(x.get_dtype() for x in (a, b) if isinstance(x, ir.TensorBox))
        is_integer_pow = is_integer_dtype(dtype)

        # Optimize away small fixed powers, or for integers avoid falling back to ATen
        embed_exponent = isinstance(b, int) and (
            -32 < b < 32 or (is_integer_pow and b >= 0)
        )
        if embed_exponent:
            loader = a.make_loader()

            def fn(idx):
                return lowering.pow_recursive(loader(idx), b, a.get_dtype())

            return Pointwise.create(
                device=a.get_device(),
                dtype=a.get_dtype(),
                inner_fn=fn,
                ranges=a.get_size(),
                node_name=node_name,
                traced_graph=new_graph,
            )

        if isinstance(a, Number):
            if a == 1:
                return full_like(b, 1)
            if a == 2 and is_float_dtype(b.get_dtype()):
                return exp2(b)

        if is_integer_pow:
            # ops.pow doesn't work for integers
            if isinstance(a, Number):
                return lowering.fallback_pow_scalar(a, b)
            elif isinstance(b, Number):
                return lowering.fallback_pow_tensor_scalar(a, b)
            else:
                return lowering.fallback_pow_tensor_tensor(a, b)

        return pow_native(a, b)

    def mutate_to(changed, val, unsafe_alias=False):
        if isinstance(changed, TensorBox):
            changed_data = changed.data
        else:
            changed_data = changed
        if isinstance(val, TensorBox):
            val = val.data

        if not isinstance(val, ir.StorageBox):
            # introduce a copy to handle views
            input_graphs = fetch_graphs([changed, val])
            node_name = f'copy__{next(node_id)}'
            new_graph = merge_traced_graphs(input_graphs, aten.copy_, node_name)
            val = Pointwise.create(
                device=changed.get_device(),
                dtype=changed.get_dtype(),
                inner_fn=val.make_loader(),
                ranges=changed.get_size(),
                traced_graph=new_graph,
                node_name=node_name
            ).data
            if not isinstance(val, ir.StorageBox):
                raise RuntimeError("assert val should be instance of ir.StorageBox")

        if isinstance(changed_data, ir.StorageBox) and not (
                changed_data.is_input_buffer()
                # In AOTI, module parameters and buffers are not lifted as graph inputs
                or changed_data.is_module_buffer()
                or isinstance(changed_data.data, ir.NopKernel)
        ):
            # Fast path, just swing the data pointer
            val.realize()
            changed_data.data = val.data
            return changed

        ir.MutationLayoutSHOULDREMOVE.realize_into(
            val, changed_data, unsafe_alias=unsafe_alias
        )
        return changed

    empty_like = register_lowering(aten.empty_like)(lowering.create_tensor_like(empty))
    ones_like = lowering.create_tensor_like(tensor_constructor(1))
    zeros_like = lowering.create_tensor_like(tensor_constructor(0))

    @register_lowering(aten.full_like, type_promotion_kind=None)
    def full_like(x, fill_value, **kwargs):
        return lowering.create_tensor_like(tensor_constructor(fill_value))(x, **kwargs)

    @register_lowering(aten.fill_)
    def fill_(x, fill_value):
        return mutate_to(x, full_like(x, fill_value))

    @register_lowering(aten.copy_, type_promotion_kind=None)
    def copy_(dst, src, non_blocking=False):
        if dst is src:
            # dst.copy_(dst) can happen from the reinplacing pass
            return dst
        src = lowering.to_device(src, dst.get_device())
        src = to_dtype(src, dst.get_dtype())
        src = expand(src, dst.get_size())
        return mutate_to(dst, src)

    @make_pointwise
    def floordiv(a, b):
        return ops.floordiv(a, b)

    @make_pointwise
    def truncdiv(a, b):
        return ops.truncdiv(a, b)

    @register_lowering(aten.div, broadcast=True)
    def div_mode(a, b, rounding_mode=None):
        both_integer = lowering.is_integer_type(a) and lowering.is_integer_type(b)
        both_boolean = lowering.is_boolean_type(a) and lowering.is_boolean_type(b)

        # floordiv and truncdiv need special handling for integer tensors on Triton,
        # see the discussion at openai triton issues 605
        if rounding_mode == "floor":
            if both_boolean:
                raise RuntimeError("assert floordiv operands cannot be boolean at the same time")
            return floordiv(a, b) if both_integer else floor(div(a, b))
        if rounding_mode == "trunc":
            if both_boolean:
                raise RuntimeError("assert truncdiv operands can not be boolean at the same time")
            return truncdiv(a, b) if both_integer else trunc(div(a, b))
        return div(a, b)

    @register_lowering([aten.mul], broadcast=True)
    def mul(a, b):
        both_bool = lowering.is_boolean_type(a) and lowering.is_boolean_type(b)
        if both_bool:
            return logical_and(a, b)
        else:
            fn = ops_wrapper(aten.mul.__name__)
            fn = register_fn_to_aten_fn(fn, aten.mul)
            return make_pointwise(fn)(a, b)

    @register_lowering([prims.div], broadcast=True)
    def div_prim(a, b):
        is_integral = all(lowering.is_boolean_type(x) or lowering.is_integer_type(x) for x in [a, b])

        if is_integral:
            return truncdiv(a, b)

        if (divisor := lowering.get_constant_value(b)) is not None:
            # Replace divide by constant with multiply by reciprocal
            if divisor.value == 0:
                reciprocal = math.copysign(float("inf"), divisor.value)
            else:
                reciprocal = 1.0 / divisor.value
            return mul(a, reciprocal)

        def fn(*args):
            return ops.truediv(*args)

        fn = register_fn_to_aten_fn(fn, aten.div)
        return make_pointwise(fn)(a, b)

    @register_lowering(
        [aten.true_divide, aten.div.Tensor],
        broadcast=True,
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )
    def div(a, b):
        a, b = lowering.promote_constants(
            (a, b), type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
        )
        return div_prim(a, b)

    @register_lowering(aten.rsqrt)
    def rsqrt(x):
        dtype = x.get_dtype()
        if is_integer_dtype(dtype) or is_boolean_dtype(dtype):
            x = to_dtype(x, torch.get_default_dtype())

        def _rsqrt(x):
            return ops.rsqrt(x)

        register_fn_to_aten_fn(_rsqrt, aten.rsqrt)
        return make_pointwise(_rsqrt)(x)

    @register_lowering(aten.prod)
    def prod(x, axis=None, keepdims=False, *, dtype=None):
        if (
                is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
        ) and dtype is None:
            dtype = torch.int64

        fn = make_reduction("prod", override_return_dtype=dtype)
        return fn(x, axis, keepdims, dtype=dtype)

    @register_lowering(aten.any)
    def reduce_any(x, dim=None, keepdim=False):
        x = to_dtype(x, torch.bool)
        return make_reduction("any")(x, axis=dim, keepdims=keepdim)

    register_lowering(prims.xor_sum)(make_reduction("xor_sum"))
    add = register_pointwise(
        aten.add, allow_alpha=True, override_fn_when_input_bool="logical_or"
    )

    def register_pointwise_numeric(op, name=None, triton_fallback=None):
        return register_pointwise(
            op,
            name=name,
            type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
            triton_fallback=triton_fallback,
        )

    def register_pointwise_numeric_ldf64(op):
        return register_pointwise(
            op,
            type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
            use_libdevice_for_f64=True,
        )

    def register_inplace(aten_op, outplace_op):
        @register_lowering(aten_op, type_promotion_kind=None)
        def fn(*args, **kwargs):
            result = outplace_op(*args, **kwargs)
            result = to_dtype(result, args[0].get_dtype())
            return mutate_to(args[0], result)

        return fn

    rsqrt = register_pointwise_numeric(aten.rsqrt)  # noqa: F811
    exp = register_pointwise_numeric_ldf64(aten.exp)
    exp2 = register_pointwise_numeric(aten.exp2)
    expm1 = register_pointwise_numeric(aten.expm1)
    relu = register_pointwise(aten.relu)
    sigmoid = register_pointwise_numeric_ldf64(aten.sigmoid)
    sqrt = register_pointwise_numeric_ldf64(aten.sqrt)
    square = register_pointwise(aten.square)
    sub = register_pointwise(aten.sub, allow_alpha=True)
    register_pointwise_numeric_ldf64(aten.cos)
    register_pointwise_numeric_ldf64(aten.sin)
    abs_val = register_pointwise(aten.abs)
    bitwise_and = register_pointwise(aten.bitwise_and)
    bitwise_left_shift = register_pointwise(aten.bitwise_left_shift)
    bitwise_not = register_pointwise(
        aten.bitwise_not, override_fn_when_input_bool="logical_not"
    )
    bitwise_or = register_pointwise(aten.bitwise_or)
    bitwise_right_shift = register_pointwise(aten.bitwise_right_shift)
    bitwise_xor = register_pointwise(aten.bitwise_xor)
    register_pointwise_numeric(aten.lgamma)
    erf = register_pointwise_numeric(aten.erf)
    register_lowering(
        aten.special_erf, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT
    )(erf)

    register_pointwise_numeric(aten.log1p)
    register_pointwise_numeric(aten.tan)
    register_pointwise_numeric(aten.tanh)
    register_pointwise_numeric_ldf64(aten.log)
    logical_and = register_pointwise(
        aten.logical_and,
        type_promotion_kind=None,
        convert_input_to_bool=True,
        override_return_dtype=torch.bool,
    )
    logical_not = register_pointwise(
        aten.logical_not,
        type_promotion_kind=None,
        convert_input_to_bool=True,
        override_return_dtype=torch.bool,
    )
    logical_or = register_pointwise(
        aten.logical_or,
        type_promotion_kind=None,
        convert_input_to_bool=True,
        override_return_dtype=torch.bool,
    )
    logical_xor = register_pointwise(
        aten.logical_xor,
        type_promotion_kind=None,
        convert_input_to_bool=True,
        override_return_dtype=torch.bool,
    )
    maximum = register_pointwise(aten.maximum)
    minimum = register_pointwise(aten.minimum)
    clamp_min = register_pointwise(aten.clamp_min, name='maximum')
    clamp_max = register_pointwise(aten.clamp_max, name='minimum')
    neg = register_pointwise(aten.neg)
    abs_val1 = register_pointwise(aten.abs)
    register_pointwise(aten.remainder)
    sign = register_pointwise(aten.sign, override_fn_when_input_bool="identity")
    register_pointwise(aten.ceil)
    register_pointwise(aten.signbit, override_return_dtype=torch.bool)

    register_lowering(aten._neg_view)(neg)

    register_pointwise(aten.le, override_return_dtype=torch.bool)
    register_pointwise(aten.lt, override_return_dtype=torch.bool)
    register_pointwise(aten.ge, override_return_dtype=torch.bool)
    gt = register_pointwise(aten.gt, override_return_dtype=torch.bool)
    register_pointwise(aten.eq, override_return_dtype=torch.bool)
    register_pointwise(aten.ne, override_return_dtype=torch.bool)

    register_pointwise_numeric(aten.cosh)
    register_pointwise_numeric(aten.sinh)
    register_pointwise_numeric(aten.acos)
    register_pointwise_numeric(aten.acosh)
    register_pointwise_numeric(aten.asin)
    register_pointwise_numeric(aten.asinh)
    register_pointwise_numeric(aten.atan2)
    register_pointwise_numeric(aten.atan)
    register_pointwise_numeric(aten.atanh)
    register_pointwise_numeric(aten.copysign)
    register_pointwise_numeric(aten.erfc)
    register_pointwise_numeric(aten.erfinv)
    register_pointwise_numeric(aten.hypot)
    register_pointwise_numeric(aten.log10)
    register_pointwise_numeric(aten.log2)
    register_pointwise_numeric(aten.nextafter)
    register_pointwise_numeric(aten.reciprocal)

    register_inplace(aten.add_, add)
    register_inplace(aten.bitwise_and_, bitwise_and)
    register_inplace(aten.bitwise_left_shift_, bitwise_left_shift)
    register_inplace(aten.bitwise_not_, bitwise_not)
    register_inplace(aten.bitwise_or_, bitwise_or)
    register_inplace(aten.bitwise_right_shift_, bitwise_right_shift)
    register_inplace(aten.bitwise_xor_, bitwise_xor)
    register_inplace(aten.mul_, mul)
    register_inplace(aten.div_.Tensor, div)
    register_inplace(aten.div_.Tensor_mode, div_mode)
    register_inplace(aten.logical_and_, logical_and)
    register_inplace(aten.logical_not_, logical_not)
    register_inplace(aten.logical_or_, logical_or)
    register_inplace(aten.logical_xor_, logical_xor)
    register_inplace(aten.sub_, sub)
    register_inplace(aten.relu_, relu)
    register_inplace(aten.sigmoid_, sigmoid)

    register_lowering(aten.__and__)(bitwise_and)
    register_lowering(aten.__lshift__)(bitwise_left_shift)
    register_lowering(aten.__or__)(bitwise_or)
    register_lowering(aten.__rshift__)(bitwise_right_shift)
    register_lowering(aten.__xor__)(bitwise_xor)

    register_inplace(aten.__iand__, aten.__and__)
    register_inplace(aten.__ilshift__, aten.__lshift__)
    register_inplace(aten.__ior__, aten.__or__)
    register_inplace(aten.__irshift__, aten.__rshift__)
    register_inplace(aten.__ixor__, aten.__xor__)

    ##########################################################################
    @register_lowering([aten.sum, prims.sum])
    def sum_(x, axis=None, keepdims=False, *, dtype=None):
        if (
            is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
        ) and dtype is None:
            dtype = torch.int64

        fn = make_reduction("sum", override_return_dtype=dtype)
        return fn(x, axis, keepdims, dtype=dtype)

    @register_lowering(aten.cumsum)
    def cumsum(x, axis=None, dtype=None):
        if (
            is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())
        ) and dtype is None:
            dtype = torch.int64

        if len(x.get_size()) == 0:
            assert axis in [0, -1]
            dtype = dtype or x.get_dtype()
            return to_dtype(x, dtype, copy=True)

        # Scan has no traced_graph of its own (it is created by the stock
        # cumsum lowering, which bypasses the tool's Loops.create hook), so a
        # fused cumsum kernel would otherwise be skipped at dump time. Build
        # the reference graph on the scan's real input (the internal dtype
        # cast included, so a materialized cast buffer maps to its kernel
        # argument) and attach it to the Scan node.
        scan_x = to_dtype(x, dtype) if dtype is not None else x
        axis = lowering._validate_dim(scan_x, axis)
        node_name = f"scan_{next(node_id)}"
        new_graph = merge_traced_graphs(
            fetch_graphs([scan_x]), aten.cumsum, node_name, dim=axis)

        def combine_fn(a_tuple, b_tuple):
            (a,) = a_tuple
            (b,) = b_tuple
            return (ops.add(a, b),)

        kwargs = dict(
            device=scan_x.get_device(),
            dtypes=(scan_x.get_dtype(),),
            inner_fns=(scan_x.make_loader(),),
            size=scan_x.get_size(),
            axis=axis,
        )
        (result,) = ir.Scan.create(**kwargs, combine_fn=combine_fn)
        if result is None:
            return lowering.fallback_cumsum(x, dim=axis, dtype=dtype)
        # Scan.create realizes the node, so the TensorBox holds a ComputedBuffer
        # wrapping the Scan: downstream fetches read the buffer's graph, while
        # the dump path reads snode.node.data (the Scan) directly.
        scan_buffer = result.data.data
        for scan_node in (scan_buffer, getattr(scan_buffer, "data", None)):
            if scan_node is not None:
                scan_node._post_init_setattr("traced_graph", new_graph)
                scan_node._post_init_setattr("node_name", node_name)
        return result

    def inductor_embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
        if sparse:
            raise ValueError("Sparse tensors are not supported.")
        if not isinstance(weight, TensorBox):
            raise TypeError(f"Expected weight to be a TensorBox, got {type(weight)}.")
        if not isinstance(indices, TensorBox):
            raise TypeError(f"Expected indices to be a TensorBox, got {type(indices)}.")
        if "int" not in str(indices.get_dtype()):
            raise TypeError(f"indices must have integer dtype, got {indices.get_dtype()}.")

        weight_loader = weight.make_loader()
        indices_loader = indices.make_loader()
        indices_ndim = len(indices.get_size())
        weight_size = weight.get_size()
        new_size = [*indices.get_size(), *weight_size[1:]]

        def fn(idx):
            if len(idx) != len(new_size):
                raise ValueError(f"Length mismatch: len(idx)={len(idx)} != len(new_size)={len(new_size)} ({idx} != {new_size})")
            var_index = indices_loader(idx[:indices_ndim])
            weight_idx = [ops.indirect_indexing(var_index, weight_size[0])] + [
                *idx[indices_ndim:]
            ]
            return weight_loader(weight_idx)

        input_graphs = fetch_graphs([weight, indices])
        node_name = f'embedding_{next(node_id)}'
        new_graph = merge_traced_graphs(
            input_graphs, torch.ops.aten.embedding.default, node_name,
            padding_idx=padding_idx, scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )

        return Pointwise.create(
            device=weight.get_device(),
            dtype=weight.get_dtype(),
            inner_fn=fn,
            ranges=new_size,
            traced_graph=new_graph,
            node_name=node_name
        )

    def inductor_gather(x, dim, index, sparse_grad=False):
        # sparse_grad doesn't affect forward computation,
        # and backward tracing is taken care of by AOT Autograd
        if not isinstance(x, TensorBox):
            raise TypeError(f"Expected x to be a TensorBox, got {type(x)}.")
        if index.get_numel() == 0:
            # Empty index case. Return an empty array with the same shape
            return new_empty(x, index.get_size())

        input_graphs = fetch_graphs([x, dim, index])
        node_name = f'gather_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.gather.default, node_name, sparse_grad=sparse_grad)

        if not index.get_dtype() == torch.int64:
            raise TypeError(f"index must have integer dtype, got {index.get_dtype()}.")

        size = x.get_size()
        offset = len(size) == 0
        dim = _validate_dim(x, dim, offset)

        if offset:
            x = expand(x, [1])
            size = [1]

        x_loader = x.make_loader()
        index_loader = index.make_loader()

        def fn(idx):
            idx = list(idx)
            gather_idx = ops.indirect_indexing(index_loader(idx), size[dim])
            if len(idx) == 0:
                idx = [gather_idx]
            else:
                idx[dim] = gather_idx
            return x_loader(idx)

        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=fn,
            ranges=index.get_size(),
            traced_graph=new_graph,
            node_name=node_name
        )

    def inductor_index_impl(x, indices, check):
        input_graphs = fetch_graphs([x, indices])
        node_name = f'index_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.index.Tensor, node_name)
        output_size, inner_fn, _ = lowering.index_impl_helper(x, indices, check)

        return Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=inner_fn,
            ranges=output_size,
            traced_graph=new_graph,
            node_name=node_name
        )

    @register_lowering(aten.split, type_promotion_kind=None)
    def split(x, sizes, dim=0):
        dim = _validate_dim(x, dim, 0)
        sizes_ = sizes

        if not isinstance(sizes, (list, tuple)):
            x_size = x.get_size()[dim]
            chunks = V.graph.sizevars.guard_int(
                FloorDiv(x_size + sizes - 1, sizes)
            )
            sizes_ = [sizes] * chunks
            sizes_[-1] = x_size - (chunks - 1) * sizes

        result = []
        start = 0
        for size in sizes_:
            end = start + size
            result.append(slice_(x, dim, start, end, clamp=False))
            start = end
        return result

    @register_lowering(aten.split_with_sizes, type_promotion_kind=None)
    def split_with_sizes(x, sizes, dim=0):
        return split(x, sizes, dim)

    lowering.index_impl = inductor_index_impl
    lowering.embedding = inductor_embedding
    lowering.gather = inductor_gather

    @register_lowering(aten.avg_pool2d, type_promotion_kind=None)
    def avg_pool2d(x, kernel_size, stride=(), padding=0, ceil_mode=False,
                   count_include_pad=True, divisor_override=None):
        # Delegate to stock lowering._avg_poolnd: identical IR to tool-off.
        rv = lowering._avg_poolnd(
            x, kernel_size, stride, padding, ceil_mode,
            count_include_pad, divisor_override, dim=2)
        node = rv
        while isinstance(node, ir.MutableBox):
            node = node.data
        # An extern-kernel avg_pool fallback stays graph-less: attaching a
        # graph here would make a consumer absorb the pool and mismatch.
        if isinstance(node, ir.ExternKernelOut):
            return rv
        if getattr(node, 'traced_graph', None) is None:
            input_graphs = fetch_graphs([x])
            node_name = f'avg_pool2d_{next(node_id)}'
            new_graph = merge_traced_graphs(
                input_graphs, aten.avg_pool2d, node_name,
                kernel_size=kernel_size, stride=stride, padding=padding,
                ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                divisor_override=divisor_override)
            node._post_init_setattr('traced_graph', new_graph)
            node._post_init_setattr('node_name', node_name)
        return rv

    @register_lowering(aten._adaptive_avg_pool2d, type_promotion_kind=None)
    def _adaptive_avg_pool2d(x, output_size):
        # The equal-size fast path returns a bare Pointwise clone; delegate to
        # the stock lowering and attach the graph so it participates.
        rv = lowering._adaptive_avg_pool2d(x, output_size)
        node = rv
        while isinstance(node, ir.MutableBox):
            node = node.data
        if isinstance(node, ir.ExternKernelOut):
            return rv
        if getattr(node, 'traced_graph', None) is None:
            input_graphs = fetch_graphs([x])
            node_name = f'_adaptive_avg_pool2d_{next(node_id)}'
            new_graph = merge_traced_graphs(
                input_graphs, aten._adaptive_avg_pool2d, node_name,
                output_size=output_size)
            node._post_init_setattr('traced_graph', new_graph)
            node._post_init_setattr('node_name', node_name)
        return rv

    @register_lowering(aten.max_pool2d_with_indices, type_promotion_kind=None)
    def max_pool2d_with_indices(x, kernel_size, stride=None, padding=0,
                                dilation=1, ceil_mode=False):
        # Delegate to the stock lowering; attach the op graph to both outputs
        # so consumers can build boundary graphs without a realized layout.
        rv = lowering.max_pool2d_with_indices(
            x, kernel_size, stride, padding, dilation, ceil_mode)
        if not npu_config.dump_fx_graph:
            return rv
        if stride is None or (isinstance(stride, (list, tuple)) and not stride):
            stride = kernel_size

        def _attach(tb, out_idx):
            node = tb
            while isinstance(node, ir.MutableBox):
                node = node.data
            if getattr(node, "traced_graph", None) is not None:
                return
            if not hasattr(node, "_post_init_setattr"):
                return
            node_name = f"max_pool2d_with_indices_{next(node_id)}"
            graph = merge_traced_graphs(
                fetch_graphs([x]), aten.max_pool2d_with_indices, node_name,
                kernel_size=kernel_size, stride=stride, padding=padding,
                dilation=dilation, ceil_mode=ceil_mode)
            with graph.graph.inserting_after(graph.last_node):
                graph.last_node = graph.graph.call_function(
                    operator.getitem, args=(graph.last_node, out_idx))
            node._post_init_setattr("traced_graph", graph)
            node._post_init_setattr("node_name", node_name)
        _attach(rv[0], 0)
        _attach(rv[1], 1)
        return rv

    @register_lowering(prims._low_memory_max_pool_with_offsets, type_promotion_kind=None)
    def _low_memory_max_pool_with_offsets(x, kernel_size, stride, padding,
                                          dilation, ceil_mode=False):
        # The prim's value/offset reductions unroll to bare Pointwise nodes.
        # Delegate to the stock lowering and attach graphs to both outputs
        # (offsets: prim output 1 converted to int8).
        rv = lowering._low_memory_max_pool_with_offsets(
            x, kernel_size, stride, padding, dilation, ceil_mode)
        if not npu_config.dump_fx_graph:
            return rv
        _stride = stride
        if _stride is None or (isinstance(_stride, (list, tuple)) and not _stride):
            _stride = kernel_size

        def _attach(node_tb, origin_fn, out_idx=None, to_int8=False, tag="max_pool2d"):
            node = node_tb
            while isinstance(node, ir.MutableBox):
                node = node.data
            if getattr(node, "traced_graph", None) is not None:
                return
            if not hasattr(node, "_post_init_setattr"):
                return
            node_name = f"{tag}_{next(node_id)}"
            graph = merge_traced_graphs(
                fetch_graphs([x]), origin_fn, node_name,
                kernel_size=kernel_size, stride=_stride, padding=padding,
                dilation=dilation, ceil_mode=ceil_mode)
            if out_idx is not None:
                with graph.graph.inserting_after(graph.last_node):
                    graph.last_node = graph.graph.call_function(
                        operator.getitem, args=(graph.last_node, out_idx))
            if to_int8:
                with graph.graph.inserting_after(graph.last_node):
                    graph.last_node = graph.graph.call_function(
                        prims.convert_element_type.default,
                        args=(graph.last_node, torch.int8))
            node._post_init_setattr("traced_graph", graph)
            node._post_init_setattr("node_name", node_name)
        _attach(rv[0], aten.max_pool2d, tag="max_pool2d")
        # offsets: the prim's second output converted to int8.
        _attach(rv[1], prims._low_memory_max_pool_with_offsets, out_idx=1,
                to_int8=True, tag="max_pool2d_offsets")
        return rv

    return (squeeze, expand, view, unsqueeze, _validate_dim, full_like, mul, div, rsqrt, add, square, sub)
