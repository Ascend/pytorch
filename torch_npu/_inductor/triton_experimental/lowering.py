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

import logging
import math
import operator
import struct
import sympy
from ..config import Ascend950 as _SOC_VERSION_ASCEND_950
from . import config as ncfg
from . import device_props as _device_props
from . import rescue_rules
from .lowering_fallback_list import (
    EXPLICIT_FALLBACK_LIST,
    LOWERING_PRECISION_FALLBACK_DTYPES,
    is_lowering_fallback,
    is_precision_fallback,
)
import torch
from torch._decomp import get_decompositions
from torch._inductor.lowering import (
    avg_pool2d,
    lowerings,
    make_fallback,
    register_lowering,
    to_dtype,
    var_mean_sum_,
    fallback_handler,
    Pointwise,
    _convert_element_type,
)
from torch._inductor import ir
from torch._inductor.utils import (
    convert_symint_to_expr,
    get_dtype_size,
)

from torch._inductor.decomposition import decompositions
from torch._prims_common import get_computation_dtype, is_integer_dtype
from torch._inductor.virtualized import ops, V
from .. import _get_backend
from ..lowering_patch import (
    capture_lowering_baseline,
    install_device_lowering_dispatch,
)

import torch._ops
from torch.utils._pytree import tree_leaves

log = logging.getLogger("torch._inductor")

aten = torch.ops.aten
tr_c10d = torch.ops.tr_c10d
prims = torch.ops.prims
npu = torch.ops.npu

FALLBACK_LIST = []


def _is_integer_index_dtype(dtype):
    """True for integer indices; excludes uint8/bool (byte masks in x[idx])."""
    return is_integer_dtype(dtype) and dtype != torch.uint8


def _register_softmax_aclnn_fallback():
    """See config.log_softmax_aclnn_fallback.

    Routed to aclnn (aten fallback):
      * ``aten.log_softmax`` family — the loss-path log_softmax Triton kernel is
        slower than aclnnLogSoftmax and its fusion drags a gather decomposition
        along (TrOCR: Gather_AsStrided +2.9 ms/iter).

    ``aten._safe_softmax`` (mask-composite) and the plain-softmax width
    routing are handled at loader time in ``torch_npu/_inductor/
    decomposition.py`` — see ``_override_safe_softmax_decomp`` and
    ``_override_plain_softmax_width_decomp``."""
    def _fallback(op_packet):
        for ov in (
            (op_packet, op_packet.default)
            if hasattr(op_packet, "default")
            else (op_packet,)
        ):
            decompositions.pop(ov, None)
            lowerings.pop(ov, None)
            # This policy explicitly removed the active decomposition.
            _make_fallback_for_npu_policy(ov)

    if ncfg.log_softmax_aclnn_fallback:
        _fallback(aten.log_softmax)
        _fallback(aten._log_softmax)


def _register_npu_inductor_fallbacks():
    # Only explicitly blacklisted operators are replaced. In particular, a new
    # upstream lowering no longer needs a matching GENERATE_LIST entry.
    # A user-defined triton kernel reaches Inductor as the
    # triton_kernel_wrapper_mutation higher-order op; its upstream lowering builds
    # ir.UserDefinedTritonKernel, which is what emits the launch (and the kernel's
    # side effects). Replacing it with a generic aten fallback drops the launch
    # silently: the AOTI artifact then contains no kernel and the results are wrong
    # with no error. Keep the upstream lowering.
    import torch._higher_order_ops.triton_kernel_wrap as _tkw
    # Resolve defensively: this runs during backend activation, and a torch
    # build that does not expose one variant must not make registration fail.
    keep_upstream = {
        hop
        for hop in (
            getattr(_tkw, "triton_kernel_wrapper_mutation", None),
            getattr(_tkw, "triton_kernel_wrapper_functional", None),
        )
        if hop is not None
    }

    registered_overloads = set()
    for op in list(lowerings):
        if op in keep_upstream:
            continue
        if op in decompositions:
            continue
        if isinstance(op, torch._ops.OpOverloadPacket):
            # True selects every overload in the packet. False requires
            # each overload to match the blacklist on its own.
            packet_fallback = is_lowering_fallback(op)
            overloads = op.op_overloads()
        elif isinstance(op, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
            packet_fallback = False
            overloads = (op,)
        else:
            continue

        # A packet yields all its concrete overloads. A standalone key
        # yields one concrete overload or one higher-order operator.
        for overload in overloads:
            if overload in registered_overloads:
                continue
            has_active_decomposition = overload in decompositions
            # A whole-packet entry skips this filter. Otherwise, keep
            # active decompositions and skip unlisted operators.
            if not packet_fallback and (
                has_active_decomposition or not is_lowering_fallback(overload)
            ):
                continue

            if has_active_decomposition:
                # Only whole-packet entries reach here with an active
                # decomposition. Register the native fallback as the old
                # packet call did, leaving the decomposition in the table.
                make_fallback(overload, override_decomp=True)
            else:
                # With no active decomposition, bypass the CI check only
                # if the global registry has a decomposition for this op.
                _make_fallback_for_npu_policy(overload)
            FALLBACK_LIST.append(overload)
            registered_overloads.add(overload)

    for op in EXPLICIT_FALLBACK_LIST:
        _make_fallback_for_npu_policy(op)
        FALLBACK_LIST.append(op)

    # Bernoulli's NPU op-api still consumes host-side seed/offset values via
    # NPUGeneratorImpl::philox_engine_inputs().  CANN does not currently expose
    # a Bernoulli overload accepting the tensor seed/offset carried by
    # PhiloxNpuState, so recording the fallback in an NPUGraph must fail.
    #
    # Mark the whole compiled graph as non-capturable from the lowering rather
    # than putting only Bernoulli in a non-capturable partition.  Partitioning
    # just this RNG op executes it extra times during graph warmup/record and
    # advances the global generator, producing a different dropout mask from
    # eager.  Whole-graph fallback preserves the exact eager RNG sequence while
    # keeping Inductor/Triton compilation enabled.
    unsafe_rng_fallbacks = (
        aten.bernoulli.default,
        aten.bernoulli.out,
        aten.bernoulli.p,
        aten.bernoulli_.Tensor,
        aten.bernoulli_.float,
    )
    for op in unsafe_rng_fallbacks:
        original_lowering = lowerings.get(op)
        if original_lowering is None:
            continue

        def lowering_without_npugraph(
            *args, _original=original_lowering, _op=op, **kwargs
        ):
            if V.graph.disable_cudagraphs_reason is None:
                V.graph.disable_cudagraphs_reason = (
                    f"NPU fallback RNG op {_op} has no graph-safe seed/offset ABI"
                )
            return _original(*args, **kwargs)

        lowerings[op] = lowering_without_npugraph


def _make_fallback_for_npu_policy(op):
    # A global decomposition may exist without being enabled in Inductor.
    # Keep the NPU fallback in that case and retain the active-table check.
    if get_decompositions([op]):
        make_fallback(op, warn=False)
    else:
        make_fallback(op)


def overwrite_lowering(aten_fn, decomp_fn, *args, **kwargs):
    aten_fn = [aten_fn] if not isinstance(aten_fn, (list, tuple)) else list(aten_fn)

    for fn in list(aten_fn):
        register_lowering(fn, *args, **kwargs)(decomp_fn)
        if isinstance(fn, torch._ops.OpOverloadPacket):
            for overload in fn.overloads():
                other_fn = getattr(fn, overload)
                overwrite_lowering(other_fn, decomp_fn, *args, **kwargs)


overwrite_lowering(
    [
        prims.convert_element_type,
        npu.npu_dtype_cast,
        npu.npu_dtype_cast_backward,
        # #4932: register the private cast pair explicitly; neither upstream nor
        # native fallback supplies the required pointwise lowering.
        npu._npu_dtype_cast,
        npu._npu_dtype_cast_backward,
    ],
    _convert_element_type, type_promotion_kind=None)


def npu_var_mean_helper_(x, *, axis, correction, keepdim, return_mean):
    out_dtype = x.get_dtype()
    compute_dtype = get_computation_dtype(out_dtype)
    x = to_dtype(x, compute_dtype, copy=False)
    kwargs = dict(
        x=x,
        axis=axis,
        correction=correction,
        keepdim=keepdim,
        return_mean=return_mean,
    )
    # Match the upstream helper: two-step var only for small (unrolled)
    # reductions, welford otherwise. The unconditional two-step split here
    # forced an extra mean reduction plus a dependent sum((x-mean)^2) pass,
    # adding a third loop region and input re-read to fused layernorm kernels.
    from torch._inductor.lowering import use_two_step_variance, var_mean_welford_

    # Welford through the upstream multi-axis lowering is only validated for
    # single-axis reductions on NPU; multi-axis reductions (e.g. the
    # group_norm var_mean over (C/G, H, W)) are split into several reduction
    # trees by the linearized codegen and still need the two-step form.
    # aten.var_mean accepts dim=None (reduce all dims); normalize before
    # counting axes, otherwise len(None) raises.
    try:
        from torch._inductor.lowering import _validate_reduction_axis

        _axes = _validate_reduction_axis(x, axis)
    except ImportError:
        _axes = list(range(len(x.get_size()))) if axis is None else axis
    _axis_count = 1 if isinstance(_axes, int) else len(_axes)
    output = (
        var_mean_welford_(**kwargs)
        if _axis_count == 1
        and not use_two_step_variance(
            x, axis=axis, keepdim=keepdim, input_dtype=out_dtype
        )
        else var_mean_sum_(**kwargs)
    )
    output = tuple(to_dtype(x, out_dtype, copy=False) for x in output)
    return output[0] if not return_mean else output

torch._inductor.lowering.var_mean_helper_ = npu_var_mean_helper_


def npu_lowering_index_select(x, select_dim, indices, wrap_neg=True,
                              allow_register_gather=True):
    """Indirect-load lowering for index_select / embedding gathers.

    wrap_neg=True keeps the indirect index behind a tl.where, dodging the
    triton-ascend t1==1 offset-doubling bug. allow_register_gather=True
    additionally tries the A5 CANN register gather (embedding fast path).
    """
    assert isinstance(x, ir.TensorBox)
    assert isinstance(indices, ir.TensorBox)
    assert _is_integer_index_dtype(indices.get_dtype())
    weight_loader = x.make_loader()
    indices_loader = indices.make_loader()
    indices_ndim = len(indices.get_size())
    x_size = x.get_size()
    new_size = [*x_size[:select_dim], *indices.get_size(), *x_size[select_dim + 1:]]

    def inner_fn(idx):
        assert len(idx) == len(new_size), f"{idx} != {new_size}"
        nested_indirect = any("tmp" in str(v) or "indirect" in str(v) for v in idx)
        var_index = indices_loader(idx[select_dim:select_dim + indices_ndim])
        # wrap_neg=True: emits tl.where so the indirect index stays a computed
        # value, dodging the t1==1 offset-doubling on raw-load fallbacks.
        set_indirect = ops.indirect_indexing(var_index, x_size[select_dim], wrap_neg=wrap_neg)
        x_idx = [*idx[:select_dim]] + [set_indirect] + [*idx[select_dim + indices_ndim:]]
        if nested_indirect or not allow_register_gather:
            return weight_loader(x_idx)
        try:
            weight_indexer = x.data.make_indexer()
            weight_name = x.data.get_name()
            return ops.index_select(
                weight_name,
                weight_indexer(x_idx),
                var_index,
                str(set_indirect),
                int(x_size[select_dim]),
            )
        except Exception:
            return weight_loader(x_idx)

    return Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=inner_fn,
        ranges=new_size,
    )


_upstream_embedding = torch._inductor.lowering.lowerings.get(aten.embedding.default)


def npu_embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    """A5 CANN embedding via ops.index_select. Keeps the upstream indirect gather
    unless: A5 + cann_index_select on, weight a real 2-D [V,H] buffer, node not
    skip_lowering."""
    def _upstream():
        if _upstream_embedding is not None:
            return _upstream_embedding(weight, indices)
        return fallback_handler(aten.embedding.default)(
            weight, indices, padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq, sparse=sparse,
        )

    if not (_device_props.is_a5() and ncfg.cann_index_select):
        return _upstream()
    node = getattr(V, "current_node", None)
    if node is not None and node.meta.get("skip_lowering", False):
        return _upstream()
    wsize = weight.get_size()
    if len(wsize) != 2 or V.graph.sizevars.statically_known_equals(wsize[1], 1):
        return _upstream()
    if isinstance(weight, ir.TensorBox) and isinstance(weight.data, ir.BaseView):
        return _upstream()
    # wrap_neg=True: upstream embedding semantic + t1==1 shield (see docstring).
    return npu_lowering_index_select(weight, 0, indices, wrap_neg=True)


overwrite_lowering(aten.embedding, npu_embedding, type_promotion_kind=None)


def npu_index_select(x, select_dim, indices):
    """Lower aten.index_select as a wrap_neg indirect load on any dim.

    Precision-fallback dtypes and degenerate 0-d forms keep the aclnn
    extern; no register-gather path is used.
    """
    assert isinstance(x, ir.TensorBox)
    assert isinstance(indices, ir.TensorBox)
    assert _is_integer_index_dtype(indices.get_dtype())
    fallback = fallback_handler(aten.index_select.default)
    if (
        x.get_dtype() in LOWERING_PRECISION_FALLBACK_DTYPES
        or len(x.get_size()) == 0
        or len(indices.get_size()) == 0
    ):
        return fallback(x, select_dim, indices)
    select_dim = select_dim % len(x.get_size())
    # wrap_neg=True: upstream index_select semantic + t1==1 shield (see docstring).
    return npu_lowering_index_select(
        x, select_dim, indices, wrap_neg=True, allow_register_gather=False)


# Register only aten.index_select.default; .out keeps its upstream decomposition.
for _ov in (aten.index_select, aten.index_select.default):
    decompositions.pop(_ov, None)
    lowerings.pop(_ov, None)
if hasattr(aten.index_select, "out"):
    lowerings.pop(aten.index_select.out, None)
overwrite_lowering(aten.index_select.default, npu_index_select, type_promotion_kind=None)


_upstream_round = lowerings.get(aten.round.default)


def npu_round(x):
    if x.get_dtype() == torch.float64:
        return fallback_handler(aten.round.default)(x)
    if _upstream_round is not None:
        return _upstream_round(x)
    return fallback_handler(aten.round.default)(x)


overwrite_lowering(aten.round.default, npu_round, type_promotion_kind=None)


_NPU_CAT_RECOMBINE_MAX_HOPS = 8
_NPU_CAT_RECOMBINE_MAX_INPUTS = 16


def _npu_cat_reduction_ancestors(node, hops=0, visited=None):
    """Reduction IR nodes a pointwise chain transitively reads.

    Returns a set of ``(id(reduction_ir_node))`` identities.  Identity is
    stable because the buffers live in ``V.graph`` for the duration of the
    lowering call.  ``visited`` bounds diamond DAGs to one visit per node, so
    the walk is linear in the number of buffers instead of ``O(k ** hops)``.
    """
    if node is None:
        return set()
    if visited is None:
        visited = set()
    for _ in range(32):  # unwrap containers/views without spending the hop budget
        if isinstance(node, (ir.TensorBox, ir.StorageBox)):
            node = node.data
        elif isinstance(node, ir.BaseView):
            node = node.unwrap_view()
        elif isinstance(node, ir.ComputedBuffer):
            node = node.data
        else:
            break
    if isinstance(node, ir.Reduction):
        return {("reduction", id(node))}
    key = id(node)
    if key in visited or hops > _NPU_CAT_RECOMBINE_MAX_HOPS:
        return set()
    visited.add(key)
    if isinstance(node, ir.Pointwise):
        ancestors = set()
        for name in node.get_read_names():
            ancestors |= _npu_cat_reduction_ancestors(
                V.graph.get_buffer(name), hops + 1, visited
            )
        return ancestors
    return set()


def _npu_cat_should_recombine(inputs):
    """True when every cat input descends from one shared reduction.

    Routing *any* reduction-descended input to the upstream lowering is too
    wide: unrelated branches would also take it and upstream can then pick a
    multi-input ``ConcatKernel`` copy.  The epilogue recombination this exists
    for is the stack/pack of branches that all read the same reduction
    output, so require a non-empty common ancestor (and a sane input count).
    """
    if not inputs or len(inputs) > _NPU_CAT_RECOMBINE_MAX_INPUTS:
        return False
    common = None
    for tensor in inputs:
        ancestors = _npu_cat_reduction_ancestors(tensor)
        if not ancestors:
            return False
        common = ancestors if common is None else common & ancestors
        if not common:
            return False
    return bool(common)


# ---------------------------------------------------------------------------
# Prefix-chain shared storage for channel cats (shared_input_cat_fusion).
#
# A dense block keeps concatenating a growing list of features along the
# channel axis: cat([x, f1]), cat([x, f1, f2]), ...  Lowering every cat on
# its own costs O(L^2) traffic: cat k re-reads every earlier feature and
# re-writes it into a fresh full-size buffer, and peak memory holds all L
# outputs at once.  A run of cats that is a *strictly increasing prefix
# chain* -- inputs(c_k) is a proper prefix of inputs(c_{k+1}) -- can share
# one buffer B sized for the chain tail instead: the head allocates B,
# each member copies only its newly appearing inputs into their channel
# slice of B, intermediate members return zero-copy views of the B prefix,
# and the tail returns contiguous B.  The slice writes are in-place
# mutations of B (``copy_`` into ``slice_(B)``), which is what makes the
# schedule valid: a dense block reads c_k (through BN/ReLU/conv) to produce
# the next member's input and then writes it into B, so the writes to B and
# the reads of B interleave, and the scheduler orders interleaved reads and
# writes only for mutations.  Sparse sharing (any other overlap, including
# a single common input) does not form a chain and keeps the aclnn
# fallback, so it cannot regress.
# ---------------------------------------------------------------------------

_NPU_CAT_PREFIX_CHAIN_ATTR = "_npu_cat_prefix_chain_plan"
_NPU_CAT_MUTATION_HINTS = (
    "auto_functionalized",
    "with_effects",
    "triton_kernel_wrapper_mutation",
)


class _NpuCatCandidate:
    """Admission result for one ``aten.cat.default`` fx node."""

    __slots__ = ("inputs", "dim", "shape", "channels")

    def __init__(self, inputs, dim, shape, channels):
        self.inputs = tuple(inputs)
        self.dim = dim
        self.shape = shape  # (N, C, H, W) of the first input
        self.channels = tuple(channels)


class _NpuCatPrefixChain:
    """A strictly increasing prefix chain [c_1..c_L] sharing one buffer.

    ``nodes``/``cands`` hold the chain members in topological order.  The
    lowering-time state fills in as members are lowered: the head allocates
    the shared buffer B sized for the tail, each member copies only its
    newly appearing inputs into their channel slice of B (``written`` counts
    the inputs already in B), intermediate members return zero-copy views of
    the B prefix, and the tail returns B itself.
    """

    __slots__ = (
        "nodes",
        "cands",
        "dim",
        "input_counts",
        "offsets",
        "final_size",
        "buffer",
        "written",
    )

    def __init__(self, node, cand):
        self.nodes = [node]
        self.cands = [cand]
        self.dim = cand.dim
        self.input_counts = []
        self.offsets = []
        self.final_size = None
        self.buffer = None
        self.written = 0

    def extend(self, node, cand):
        self.nodes.append(node)
        self.cands.append(cand)

    def expected_written(self, index):
        """Inputs already in B when member ``index`` is lowered."""
        return 0 if index == 0 else self.input_counts[index - 1]

    def finalize(self):
        """Precompute one table of offsets shared by all member prefixes."""
        self.input_counts = [len(cand.inputs) for cand in self.cands]
        tail = self.cands[-1]
        start = 0
        for channels in tail.channels:
            self.offsets.append((start, start + channels))
            start += channels
        n, _, h, w = tail.shape
        self.final_size = (n, start, h, w)
        return self


def _npu_cat_node_storage(node):
    """Fake storage id behind an fx node's meta value, or None.

    Duck typed after ``torch._inductor.fx_utils.get_node_storage``: anything
    that answers ``untyped_storage()._cdata`` works, which keeps planning
    unit-testable with plain fake values.
    """
    meta = getattr(node, "meta", None)
    val = meta.get("val") if isinstance(meta, dict) else None
    if val is None:
        return None
    try:
        return val.untyped_storage()._cdata
    except Exception:  # noqa: BLE001
        return None


def _npu_cat_mutated_storages(nodes):
    """Storage ids written in place anywhere in the fx graph.

    A node counts as writing when its schema is mutable or it is one of the
    functionalization HOPs that replay an in-place op (``auto_functionalized``,
    ``with_effects``, ``triton_kernel_wrapper_mutation``).  Which exact
    argument is written is not resolved -- every tensor input of such a node
    is treated as written, which is conservative but sound.
    """
    mutated = set()
    for node in nodes:
        if getattr(node, "op", None) != "call_function":
            continue
        target = _npu_cat_resolved_target(getattr(node, "target", None))
        writes = False
        if target is not None:
            try:
                writes = bool(target._schema.is_mutable)
            except Exception:  # noqa: BLE001
                writes = False
        if not writes:
            writes = any(
                hint in str(getattr(node, "target", None))
                for hint in _NPU_CAT_MUTATION_HINTS
            )
        if writes:
            mutated.update(
                storage
                for storage in map(_npu_cat_node_storage, node.all_input_nodes)
                if storage is not None
            )
    return mutated


def _npu_cat_resolved_target(target):
    """``OpOverload`` behind an fx target, or None when it is not an aten op."""
    if isinstance(target, torch._ops.OpOverloadPacket):
        # Hand-built graphs may carry packets; the schema lives on the
        # concrete overload.
        target = getattr(target, "default", target)
    return target if isinstance(target, torch._ops.OpOverload) else None


def _npu_cat_is_view_op(target):
    """True for an op whose outputs alias its inputs."""
    try:
        return any(arg.alias_info is not None for arg in target._schema.arguments)
    except Exception:  # noqa: BLE001
        return False


def _npu_cat_lowering_reads_views(target):
    """Does Inductor lower ``target`` to a Triton kernel of its own?

    A Triton kernel indexes a strided (zero-copy) view of B directly.  An
    extern kernel cannot: its lowering first materializes a contiguous clone
    of the view, an extra full copy of that member's output.  Extern kernels
    come from three places, all excluded here: fallback handlers, template
    lowerings (``torch._inductor.kernel.*``: convolution, mm, bmm, ...) and
    backend-specific lowerings outside the core module.  Only the core
    Inductor lowerings -- pointwise, reduction and composite ops such as
    batch norm -- are accepted, plus anything tagged pointwise.
    """
    target = _npu_cat_resolved_target(target)
    if target is None:
        return False
    fn = lowerings.get(target)
    if fn is None or getattr(fn, "_is_fallback_handler", False):
        return False
    if target in getattr(torch._inductor.lowering, "fallbacks", ()):
        return False
    return (
        torch.Tag.pointwise in target.tags
        or getattr(fn, "__module__", None) == "torch._inductor.lowering"
    )


def _npu_cat_consumer_fusable(user, depth=0):
    """Can this consumer read a strided (zero-copy) view of B without a copy?

    Pure view ops are transparent -- what matters is the op that finally
    reads.  An in-place consumer would write into the shared buffer and never
    qualifies (the mutation guard rejects those chains anyway).
    """
    if depth > 8 or getattr(user, "op", None) != "call_function":
        return False
    target = getattr(user, "target", None)
    if target is operator.getitem:
        return all(_npu_cat_consumer_fusable(u, depth + 1) for u in user.users)
    if not isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return False
    target = _npu_cat_resolved_target(target)
    if target is None:
        return False
    try:
        if target._schema.is_mutable:
            return False
    except Exception:  # noqa: BLE001
        return False
    if _npu_cat_is_view_op(target):
        return all(_npu_cat_consumer_fusable(u, depth + 1) for u in user.users)
    return _npu_cat_lowering_reads_views(target)


def _npu_cat_chain_candidate(node):
    """Admission result for one cat node, or None when it does not qualify.

    Static (no SymInt) shapes, NPU device, FP16, 4-D, NCHW contiguous
    (``torch.contiguous_format`` only; channels_last is not admitted yet --
    it measured slower and silently re-laid the outputs), explicit list or
    tuple inputs, every input an fx node, and ``dim`` normalized as
    ``raw % 4`` so negative channel dims such as ``-3`` are matched.
    ``skip_lowering`` nodes never qualify.
    """
    if (
        not isinstance(node, torch.fx.Node)
        or getattr(node, "op", None) != "call_function"
        or node.target is not aten.cat.default
        or node.meta.get("skip_lowering", False)
    ):
        return None
    if not node.args:
        return None
    tensors = node.args[0]
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 2:
        return None
    if not all(isinstance(t, torch.fx.Node) for t in tensors):
        return None
    dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)
    if type(dim) is not int:
        return None
    shape = None
    channels = []
    for tensor in tensors:
        meta = tensor.meta if isinstance(tensor.meta, dict) else {}
        val = meta.get("val")
        if val is None:
            return None
        if getattr(getattr(val, "device", None), "type", None) != "npu":
            return None
        if getattr(val, "dtype", None) is not torch.float16:
            return None
        if getattr(val, "ndim", None) != 4:
            return None
        sizes = tuple(getattr(val, "shape", ()))
        if len(sizes) != 4 or any(type(size) is not int or size <= 0 for size in sizes):
            return None
        if not val.is_contiguous(memory_format=torch.contiguous_format):
            return None
        if shape is None:
            shape = sizes
        elif (sizes[0], sizes[2], sizes[3]) != (shape[0], shape[2], shape[3]):
            return None
        channels.append(sizes[1])
    if dim % 4 != 1:
        return None
    return _NpuCatCandidate(tensors, 1, shape, channels)


def _npu_cat_chain_guards_ok(chain, is_output, consumer_fusable, mutated):
    """Graph-level safety guards for one chain.

    (a) intermediate members must not be graph outputs, and every consumer
        must be able to read a strided view (an op Inductor lowers itself);
        otherwise the zero-copy view would force an extra contiguous copy;
    (b) no in-place write may touch storage the chain reads or produces:
        a later Cat could need to recopy a changed input, and an intermediate
        output mutation would affect other views of B.
    """
    for node in chain.nodes[:-1]:
        if is_output(node):
            return False
        if not all(consumer_fusable(user) for user in node.users):
            return False
    if mutated:
        guarded = set()
        for node, cand in zip(chain.nodes, chain.cands):
            for tensor in cand.inputs:
                storage = _npu_cat_node_storage(tensor)
                if storage is None:
                    return False  # cannot prove this input is never mutated
                guarded.add(storage)
            output = _npu_cat_node_storage(node)
            if output is not None:
                guarded.add(output)
        if guarded & mutated:
            return False
    return True


def _npu_cat_extract_prefix_chains(
    candidates, is_output, consumer_fusable, mutated
):
    """Strictly increasing prefix chains, grouped by (first input, dim).

    A node extends the chain whose current tail inputs are a proper prefix
    of the node's inputs (longest prefix wins); any other overlap --
    including a single shared input -- never forms a chain.  Chains shorter
    than two members are dropped, then the graph-level guards run.
    ``candidates`` must be in topological order.
    """
    tries = {}
    chains = []
    for node, cand in candidates:
        # Each trie level consumes one input. None marks the active chain
        # ending at that prefix and cannot collide with an FX input node.
        prefix = tries.setdefault((cand.inputs[0], cand.dim), {})
        longest_tail = None
        for tensor in cand.inputs[1:]:
            if None in prefix:
                longest_tail = prefix
            prefix = prefix.setdefault(tensor, {})
        if longest_tail is None:
            chain = _NpuCatPrefixChain(node, cand)
            chains.append(chain)
        else:
            chain = longest_tail.pop(None)
            chain.extend(node, cand)
        prefix[None] = chain
    return [
        chain.finalize()
        for chain in chains
        if len(chain.nodes) >= 2
        and _npu_cat_chain_guards_ok(
            chain, is_output, consumer_fusable, mutated
        )
    ]


def _npu_cat_build_prefix_chain_plan(graph):
    """Scan the graph once and match prefixes in linear time in Cat input entries."""
    try:
        nodes = list(graph.nodes)
    except Exception:  # noqa: BLE001
        return {}
    candidates = []
    for node in nodes:
        cand = _npu_cat_chain_candidate(node)
        if cand is not None:
            candidates.append((node, cand))
    if len(candidates) < 2:
        return {}
    outputs = set()
    for node in nodes:
        if getattr(node, "op", None) == "output":
            outputs.update(
                x for x in tree_leaves(node.args) if isinstance(x, torch.fx.Node)
            )
    mutated = _npu_cat_mutated_storages(nodes)
    chains = _npu_cat_extract_prefix_chains(
        candidates, outputs.__contains__, _npu_cat_consumer_fusable, mutated
    )
    plan = {}
    for chain in chains:
        for index, node in enumerate(chain.nodes):
            plan[node] = (chain, index)
    return plan


def _npu_cat_prefix_chain_plan():
    """Build (once per ``V.graph``) and return the prefix-chain plan.

    The plan is cached on ``V.graph`` so the whole graph is scanned once per
    compiled graph, not once per cat.  Anything that cannot be proven -- a
    non-fx current node, a training graph, an unusual graph object -- yields
    an empty plan and every cat takes its regular route.
    """
    graph_obj = getattr(V, "graph", None)
    current = getattr(V, "current_node", None)
    if graph_obj is None or not isinstance(current, torch.fx.Node):
        return {}
    if not getattr(graph_obj, "is_inference", False):
        return {}
    fx_graph = getattr(current, "graph", None)
    if fx_graph is None:
        return {}
    cached = getattr(graph_obj, _NPU_CAT_PREFIX_CHAIN_ATTR, None)
    if cached is not None and cached[0] is fx_graph:
        return cached[1]
    plan = _npu_cat_build_prefix_chain_plan(fx_graph)
    try:
        setattr(graph_obj, _NPU_CAT_PREFIX_CHAIN_ATTR, (fx_graph, plan))
    except Exception:  # noqa: BLE001
        # Unusual graph object: rebuild per cat, correctness unaffected.
        pass
    return plan


# Upstream IR builders, bound directly (like ``_upstream_slice_`` below) so
# a backend override of the aten lowering cannot change the chain writes.
_npu_cat_empty_strided = torch._inductor.lowering.empty_strided
_npu_cat_slice_ = torch._inductor.lowering.slice_
_npu_cat_copy_ = torch._inductor.lowering.copy_


def _npu_cat_chain_allocate(chain, inputs):
    """Allocate B, the single buffer shared by the whole chain.

    B is a plain contiguous buffer sized for the chain tail, owned by the
    allocation node registered here.  It must not be a ``ConcatKernel``
    owning all slice writers: such an op reads every writer of B, so it can
    only be scheduled after the chain tail, while the consumers of the
    intermediate prefix views read B and must be scheduled before the later
    writers that are computed from them.  Those two requirements form a
    cycle and the scheduler (which trusts the lowering order as
    topological) fails with ``KeyError`` on the op name.  An allocation node
    has no inputs, and the writes below are ordinary mutations of B, whose
    ordering the scheduler tracks by renaming.
    """
    return _npu_cat_empty_strided(
        list(chain.final_size),
        None,
        dtype=inputs[0].get_dtype(),
        device=inputs[0].get_device(),
    )


def _npu_cat_write_slice(buffer, dim, start, end, src):
    """Write ``src`` into the channel slice [start, end) of B.

    This is ``copy_(slice_(B, dim, start, end), src)`` with the upstream
    lowering: an in-place mutation of B.  The scheduler orders a mutation of
    B after the previous writer and after every earlier reader of B, and
    makes later readers of B depend on it, which is exactly the
    write -> read -> write pattern of a dense block.  The copy itself is a
    pointwise node, so it fuses into the epilogue of a Triton producer of
    ``src``.
    """
    dst = _npu_cat_slice_(buffer, dim, start, end, 1, False)
    if not isinstance(dst, ir.TensorBox) or dst.data is buffer.data:
        # A full-width slice comes back as B itself; writing it would
        # overwrite the other members' slices.  Cannot happen for a chain
        # (every member has at least two inputs), so bail out loudly.
        raise AssertionError("npu_cat: chain slice covers all of B")
    _npu_cat_copy_(dst, src)


def _npu_cat_prefix_chain_lower(inputs, dim):
    """Lower one chain member onto the shared buffer B, or None to fall back.

    Head: allocate B sized for the tail and copy every input into its
    channel slice.  Member k: copy only the inputs newly appearing in c_k
    -- everything earlier already lives in B -- and return a zero-copy view
    of B's prefix.  Tail: return contiguous B.
    """
    node = getattr(V, "current_node", None)
    if not isinstance(node, torch.fx.Node) or type(dim) is not int:
        return None
    try:
        plan = _npu_cat_prefix_chain_plan()
    except Exception:  # noqa: BLE001
        # Planning does not register IR operations, so a failed plan can fall back.
        log.debug("npu_cat: prefix-chain planning failed", exc_info=True)
        return None
    if not plan:
        return None
    entry = plan.get(node)
    if entry is None:
        return None
    chain, index = entry
    if len(inputs) != chain.input_counts[index] or dim % 4 != chain.dim:
        return None
    buffer = chain.buffer
    if buffer is None:
        if index != 0:
            # The head must lower first; topological order normally
            # guarantees it, anything else is an ordering anomaly.
            return None
        buffer = _npu_cat_chain_allocate(chain, inputs)
        chain.buffer = buffer
        chain.written = 0
    if chain.written != chain.expected_written(index):
        # An earlier member fell back; this one must too.
        return None
    for i in range(chain.written, len(inputs)):
        start, end = chain.offsets[i]
        _npu_cat_write_slice(buffer, chain.dim, start, end, inputs[i])
    chain.written = len(inputs)
    if index + 1 == len(chain.nodes):
        # Tail: hand out contiguous B itself.
        return buffer
    # Intermediate member: zero-copy prefix view of B.
    end = chain.offsets[len(inputs) - 1][1]
    return _npu_cat_slice_(buffer, chain.dim, 0, end, 1, False)


def npu_cat(inputs, dim=0):
    # Route 1, opt-in (shared_input_cat_fusion): prefix-chain shared storage
    # for dense-block channel cats, see the block comment above.  Planning is
    # cached on V.graph and misses fall through to the routes below.
    if ncfg.shared_input_cat_fusion:
        shared = _npu_cat_prefix_chain_lower(inputs, dim)
        if shared is not None:
            return shared
    # Route 2: a cat that reassembles reduction-epilogue branches (stack/pack
    # of epilogue outputs) must stay a pointwise kernel. As an eager extern it
    # breaks the epilogue fallback contract: every branch is materialized
    # before the recombination and the reader turns into wrapper-level aclnn
    # work, so the nested epilogue can no longer be scheduled as producer +
    # separate reader (test_*_rejects_*_output_fullres_reader, mxfp6 pack).
    # General cats keep the aclnn fallback, which is this backend's
    # profiled-fast path.
    try:
        recombine = _npu_cat_should_recombine(inputs)
    except Exception:  # noqa: BLE001
        # Deliberate defence, not a swallowed bug: the ancestor walk touches
        # arbitrary IR shapes, and a node we cannot introspect only means
        # "cannot prove recombination".  Failing the whole compile over a missed
        # optimization is worse than the aclnn fallback, so any exception falls
        # back; log it (with the traceback) so a probe regression stays visible.
        log.debug(
            "npu_cat: recombine probe failed, keeping the aclnn fallback",
            exc_info=True,
        )
        recombine = False
    if recombine:
        # Bind the upstream implementation directly (like ``_upstream_slice_`` /
        # ``_upstream_permute`` below) instead of caching whatever
        # ``lowerings.get`` held at import time.
        return torch._inductor.lowering.cat(inputs, dim)
    return fallback_handler(aten.cat.default)(inputs, dim)


overwrite_lowering(aten.cat, npu_cat, type_promotion_kind=None)


_upstream_slice_ = torch._inductor.lowering.slice_


def npu_slice(x, dim=0, start=0, end=2**63, step=1, clamp=True):
    """NPU slice. On the unbacked path, torch 2.13's slice_ reads get_stride()[dim]
    eagerly, which a gather View can't answer (raises NotImplementedError). Clone
    the View into a contiguous buffer there so the stride resolves; static slices
    are untouched. The unbacked condition is read from the node's unbacked_bindings."""
    if (
        isinstance(x, ir.TensorBox)
        and isinstance(x.data, ir.BaseView)
        and not ir.is_storage_and_layout(x)
    ):
        current_node = V.graph.current_node
        unbacked_bindings = (
            current_node.meta.get("unbacked_bindings", {})
            if current_node is not None
            else {}
        )
        if unbacked_bindings:
            from torch._inductor.lowering import clone
            x = clone(x)

    # Bisheng strided-broadcast-load miscompile workaround (realize_strided_slice_input).
    # A step>1 slice over an unrealized chain fuses into operand loads; if one is a
    # low-rank broadcast the fused load is a strided broadcast, which ascend
    # miscompiles to all-ZEROS. Realizing the input makes the slice read it full-rank
    # (an FX clone gets DCE'd back, so force IR-level realize). Step>1 producers only.
    if (
        step != 1
        and isinstance(x, ir.TensorBox)
        and ncfg.realize_strided_slice_input
        and not ir.is_storage_and_layout(x)
    ):
        data = x.data
        is_pointwise_producer = isinstance(data, ir.StorageBox) and isinstance(
            getattr(data, "data", None), (ir.Pointwise, ir.Reduction)
        )
        if is_pointwise_producer:
            x.realize()

    return _upstream_slice_(x, dim=dim, start=start, end=end, step=step, clamp=clamp)


overwrite_lowering(aten.slice, npu_slice, type_promotion_kind=None)


_upstream_slice_scatter = torch._inductor.lowering.slice_scatter


def npu_slice_scatter(x, src, dim=0, start=None, end=None, step=1):
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    def _has_unbacked(v):
        if v is None:
            return False
        return bool(free_unbacked_symbols(sympy.expand(v)))

    if _has_unbacked(start) or _has_unbacked(end):
        return fallback_handler(aten.slice_scatter.default)(
            x, src, dim, start, end, step
        )

    return _upstream_slice_scatter(x, src, dim=dim, start=start, end=end, step=step)
overwrite_lowering(aten.slice_scatter, npu_slice_scatter, type_promotion_kind=None)


# ---- index_put / index_put_: cast-then-extern-fallback ----
# Upstream index_put_impl_ (torch/_inductor/lowering.py `index_put_impl_`) casts
# values to self.dtype and then emits a real ir.Scatter triton kernel. On NPU we
# KEEP the dtype alignment but route execution to the extern ir.IndexPutFallback
# (calls aten.index_put_) INSTEAD of the Scatter kernel -- index_put runs on the
# proven aten path rather than a generated scatter kernel. Without the cast, fp16
# self / fp32 values (check_model_gpu lowp downcasts inputs but not a graph-created
# torch.ones()) reaches aten._index_put_impl_ unchanged and CANN rejects it
# (aclnnIndexPutImpl EZ1001). The fallback blacklist leaves these overloads
# untouched so _register_npu_inductor_fallbacks does NOT clobber this
# custom lowering back into a bare make_fallback.
from torch._inductor.lowering import (
    clone as _index_put_clone,
    index_put_fallback as _index_put_fallback,
)


def npu_index_put(x, indices, values, accumulate=False):
    # Out-of-place: clone self so the in-place IndexPutFallback mutates the copy,
    # not the caller's tensor (mirrors upstream index_put, which does clone(x)).
    x = _index_put_clone(x)
    values = to_dtype(values, x.get_dtype())
    return _index_put_fallback(x, indices, values, accumulate)


def npu_index_put_(self, indices, values, accumulate=False):
    # In-place: pass self directly; IndexPutFallback marks self mutated.
    values = to_dtype(values, self.get_dtype())
    return _index_put_fallback(self, indices, values, accumulate)


overwrite_lowering(aten.index_put, npu_index_put, type_promotion_kind=None)
overwrite_lowering(aten.index_put_, npu_index_put_, type_promotion_kind=None)


# bishengir degrades a tail-axis-broadcast fused pointwise to SCALAR when the
# broadcast inner axis is below the vector width (910B3: len 8 -> 4us, len 4 ->
# 60+us). Realize into its own buffer only when strictly below threshold.
def _is_tail_axis_broadcast(x, sizes):
    """True iff expanding x to sizes broadcasts the inner dim and the target inner
    length is below the live ``tail_bcast_min_vec`` threshold.
    ExpandView has no get_stride(), so inspect x's own size vs the target sizes."""
    try:
        in_size = x.get_size()
    except Exception:
        return False
    if len(in_size) == 0 or len(sizes) < 2 or len(in_size) != len(sizes):
        return False
    in_inner = in_size[-1]
    tgt_inner = sizes[-1]
    if not V.graph.sizevars.statically_known_equals(in_inner, sympy.Integer(1)):
        return False
    if not isinstance(tgt_inner, (int, sympy.Integer)):
        return False
    tgt_inner = int(tgt_inner)
    return 1 < tgt_inner < ncfg.tail_bcast_min_vec


from torch._inductor.lowering import expand as _orig_expand

# Stash the pristine upstream handler on the (never-reloaded) upstream module:
# re-executing THIS module would otherwise bind ``_orig_expand`` to the already
# patched ``npu_expand`` (set below via ``lowering.expand = npu_expand``) and
# recurse into itself forever (RecursionError seen in accuracy flows).
_lowering_mod = torch._inductor.lowering
if getattr(_lowering_mod, "_npu_upstream_expand_saved", None) is None:
    _lowering_mod._npu_upstream_expand_saved = _orig_expand
_orig_expand = _lowering_mod._npu_upstream_expand_saved

import threading as _threading

_expand_reentry = _threading.local()


def _is_lt_soc_version_950() -> bool:
    try:
        soc = _device_props._soc_version_no_init()
        return soc is None or soc < _SOC_VERSION_ASCEND_950
    except Exception:
        return True


def npu_expand(x, sizes, **kwargs):
    """NPU expand: realize a SHORT tail-axis broadcast into its own contiguous
    buffer so the consumer reads a full [s,c] operand and bishengir keeps the vector
    path on pre-950 devices. Pinned no-fuse (see _is_tail_axis_broadcast).
    ``**kwargs`` is forwarded untouched to the upstream handler."""
    result = _orig_expand(x, sizes, **kwargs)
    if not ncfg.realize_tail_bcast or not _is_lt_soc_version_950():
        return result
    if not _is_tail_axis_broadcast(x, sizes):
        return result
    if getattr(_expand_reentry, "active", False):
        # Re-entered while a tail-bcast realization is still materializing its
        # inputs (lazy values can drag lowering back through broadcast chains).
        # Keep the plain upstream result so the cycle terminates.
        return result
    # realize() on the ExpandView realizes its underlying storage, not the [s,c]
    # result; wrap it in a Pointwise copy and realize THAT to materialize the
    # broadcast as its own buffer.
    _expand_reentry.active = True
    try:
        copied = Pointwise.create(
            device=result.get_device(),
            dtype=result.get_dtype(),
            inner_fn=result.make_loader(),
            ranges=list(result.get_size()),
        )
        name = copied.realize()
    except Exception as e:
        log.debug("[NPU] realize tail-bcast expand skipped: %r", e)  # noqa: G200
        return result
    finally:
        _expand_reentry.active = False
    if name:
        V.graph.no_fuse_buffer_names.add(name)
        log.debug("[NPU] realize tail-axis broadcast expand: buf=%s in_size=%s target=%s",
                  name, x.get_size(), list(sizes))
    return copied


overwrite_lowering(aten.expand, npu_expand, type_promotion_kind=None)
# broadcast_tensors calls the module-level ``expand`` directly (not the FX table),
# so rebind it too.
torch._inductor.lowering.expand = npu_expand


_upstream_permute = torch._inductor.lowering.permute


def _permuted_inner_stride(x, dims):
    """Innermost stride the permuted view would carry (input_stride[dims[-1]]), or
    None if not statically determinable. Read from the input, not the view (a fresh
    PermuteView over an unrealized producer may not answer get_stride())."""
    try:
        in_stride = x.get_stride()
    except Exception:
        return None
    if not dims or len(dims) != len(in_stride):
        return None
    last_src = dims[-1]
    if last_src < 0 or last_src >= len(in_stride):
        return None
    return in_stride[last_src]


def _elemsize_of(x):
    """Element size in bytes of ``x``, for the permute-gather benefit gate
    (transpose granularity = inner_stride * elemsize)."""
    try:
        return x.get_dtype().itemsize
    except Exception:
        return 4


def _permute_below_realize_floor(result) -> bool:
    """Whether ``result`` is under ``permute_realize_min_elems`` (keep the view).

    ``get_numel`` can return a statically-simplifiable SymPy expression even
    when the shape is known; ``sizevars.simplify`` collapses it before the
    integer test.  A genuinely symbolic numel, a failed query, or a disabled
    floor (``0``) all fall through to the realize path.
    """
    floor = ncfg.permute_realize_min_elems
    if floor <= 0:
        return False
    try:
        numel = result.get_numel()
    except Exception:
        return False
    if isinstance(numel, sympy.Expr):
        try:
            numel = V.graph.sizevars.simplify(numel)
        except Exception:
            return False
    if not isinstance(numel, (int, sympy.Integer)):
        return False
    return int(numel) < floor


def npu_permute(x, dims):
    """NPU permute: realize a permute that pushes a NON-UNIT stride onto the inner
    axis into a contiguous buffer, instead of folding it into the consumer's loads
    as an inner-axis strided gather (which ascend degrades to a scalar gather; T5
    fwd softmax pos_bias 279us->30us). OFF by default (realize_permute_gather): a
    non-unit inner stride is often fine (transpose-for-matmul). When on: inner
    stride statically != 1, inner length statically > 1, input an unrealized
    producer or plain buffer; else delegate to upstream permute.

    A launch floor sits on top of those gates: a permute with fewer than
    ``config.permute_realize_min_elems`` elements keeps the zero-copy view.  At
    that size the committed copy kernel is pure launch overhead (a [16, 16]
    reduction-output transpose measured 3 kernels / 0.270 ms realized versus
    2 kernels / 0.206 ms as a strided read), so the consumer reads the view
    instead.  A symbolic ``numel`` (or ``permute_realize_min_elems == 0``) falls
    back to the realize path."""
    result = _upstream_permute(x, dims)
    _pn = getattr(V.graph, "current_node", None)
    if (_pn is not None and _pn.op == "call_function" and _pn.users
            and all(u.op == "output" for u in _pn.users)):
        return result
    # enable_permute_gather keeps the permute as a zero-copy logical view: the
    # consumer's reduction load is rewritten (codegen) into a contiguous DMA +
    # tl.gather. It bypasses the realize path entirely (and the default upstream
    # fast-path gate below), leaving the view unrealized for the consumer kernel.
    #
    # Benefit gate: keep the view only when the rewrite is expected to beat the
    # realize fallback -- i.e. the transpose granularity (inner stride * elemsize)
    # is small and the strided/realize path would be DMA-poor. When the gate
    # rejects (large inner stride, e.g. seg=2M @ stride_r=256), fall through to
    # the realize path below so the fallback is the fast materialized permute
    # (measured 434us < eager 709us) rather than the scalar-gather strided load.
    if ncfg.enable_permute_gather:
        inner_stride = _permuted_inner_stride(x, list(dims))
        if not isinstance(inner_stride, (int, sympy.Integer)):
            # stride unknown (dynamic H): keep the view only when the dynamic-H
            # trans fallback is on; otherwise fall through to realize so the
            # permuted layout is materialized instead of a strided scalar-gather
            # on an unrealized view (codegen geometry returns None in that case).
            if ncfg.permute_gather_dynamic_trans:
                return result
        elif ncfg.permute_gather_mode(int(inner_stride), _elemsize_of(x)):
            # gather (small inner stride, stride_bytes < 256) or trans (>= 256B,
            # e.g. H>=64 fp32, int axis chunked to permute_gather_ktile) both keep
            # the zero-copy view for the codegen rewrite; the geometry picks the
            # primitive. Realize is no longer the fallback for a large inner
            # stride -- trans is measured faster there (H=64 65.7us vs two-kernel
            # realize 219us).
            return result
        # else: realize below
    elif not ncfg.realize_permute_gather:
        return result
    if not isinstance(x, ir.TensorBox) or not isinstance(result, ir.TensorBox):
        return result

    inner_stride = _permuted_inner_stride(x, list(dims))
    if inner_stride is None:
        return result
    # Realize unless the inner stride is PROVABLY unit (the no-gather fast path).
    if isinstance(inner_stride, (int, sympy.Integer)):
        if int(inner_stride) == 1:
            return result
    else:
        try:
            if V.graph.sizevars.statically_known_equals(
                inner_stride, sympy.Integer(1)
            ):
                return result
        except Exception:
            pass

    # Inner axis must not be a provable singleton (size-1 inner is not a gather).
    try:
        res_size = result.get_size()
    except Exception:
        return result
    if len(res_size) == 0:
        return result
    inner_len = res_size[-1]
    if isinstance(inner_len, (int, sympy.Integer)):
        if int(inner_len) <= 1:
            return result
    else:
        try:
            if V.graph.sizevars.statically_known_leq(inner_len, sympy.Integer(1)):
                return result
        except Exception:
            pass

    data = x.data
    inner = getattr(data, "data", None)
    is_realizable = (
        isinstance(data, ir.StorageBox)
        and isinstance(inner, (ir.Pointwise, ir.Reduction, ir.Buffer))
        and not isinstance(inner, ir.InputBuffer)
    )
    if not is_realizable:
        return result

    # Launch floor: a tiny permuted buffer is cheaper read strided from the
    # consumer kernel than materialized in a kernel of its own (see
    # config.permute_realize_min_elems for the measurement).
    if _permute_below_realize_floor(result):
        return result

    try:
        copied = Pointwise.create(
            device=result.get_device(),
            dtype=result.get_dtype(),
            inner_fn=result.make_loader(),
            ranges=list(result.get_size()),
        )
        name = copied.realize()
    except Exception as e:
        log.debug("[NPU] realize permute-gather skipped: %r", e)  # noqa: G200
        return result
    if name:
        V.graph.no_fuse_buffer_names.add(name)
        log.debug("[NPU] realize permute inner-stride gather: buf=%s dims=%s inner_stride=%s out_size=%s",
                  name, list(dims), inner_stride, list(result.get_size()))
    return copied


overwrite_lowering(aten.permute, npu_permute, type_promotion_kind=None)


_upstream_clone = torch._inductor.lowering.clone


def _as_sym_expr(v):
    """int if statically constant, else its sympy expr -- WITHOUT
    specializing a SymInt (int() plants the guard that breaks mark_dynamic).
    Upstream convert_symint_to_expr + concrete-value folding; unreadable
    -> None."""
    v = convert_symint_to_expr(v)
    if isinstance(v, (int, sympy.Integer)):
        return int(v)
    if isinstance(v, sympy.Basic):
        return v
    return None


def _sym_exprs(values):
    """[_as_sym_expr(v) for v in values]; unreadable entries stay None."""
    return [_as_sym_expr(v) for v in values]


def _clone_layout_from_ir(x):
    """Scenario 1: FixedLayout source (graph input / extern output) answers
    get_size/get_stride directly; symbols stay symbols, nothing resolves."""
    sizes = _sym_exprs(x.get_size())
    if any(s is None for s in sizes):
        return None  # unreadable sizes: not this scenario
    try:
        strides = _sym_exprs(x.get_stride())
    except Exception:
        # Generic View over an undecided producer: get_stride() raises
        # NotImplementedError -- not this scenario.
        return None
    if any(s is None for s in strides) or len(strides) != len(sizes):
        return None
    return sizes, strides


def _clone_layout_from_fx_meta():
    """Scenario 2: IR cannot commit -- the FX snapshot answers instead
    (node.args[0].meta["val"], the fake-tensor shape/stride; the fold-back
    chain lands here).  Symbols stay symbols."""
    node = getattr(V.graph, "current_node", None)
    if node is None:
        return None  # not inside a lowering dispatch
    try:
        val = node.args[0].meta["val"]
        sizes = _sym_exprs(val.shape)
        strides = _sym_exprs(val.stride())
    except Exception:
        return None  # meta unusable (args[0] not a Node / no "val")
    if any(s is None for s in sizes + strides) or len(sizes) != len(strides):
        return None
    return sizes, strides


def _clone_input_layout(x):
    """(sizes, strides) of the clone input -- ints and/or sympy exprs -- or
    None when unknowable (both scenarios miss; caller keeps upstream)."""
    layout = _clone_layout_from_ir(x)
    if layout is not None:
        return layout
    return _clone_layout_from_fx_meta()


def _record_fold_bet(sizes, strides, reason, substrate=None, src_name=None):
    """Record a Line-1 fold bet for the codegen cross-check.  Key = (source
    buffer name, LIVE (size, stride) multiset), built by rescue_rules.bet_key
    -- the ONE shared join point, so the codegen cross-check cannot drift.
    The multiset is
    permutation-invariant (codegen sees the same memory in another dim
    order) and the name stops same-layout buffers from cross-matching
    (forged WARNs / strict raises).  The multiset prefers optimization_hint
    resolution so the codegen-side hinted-int join still matches.  Join is
    one-directional: unmatched is never an error."""
    try:
        bets = getattr(V.graph, "_npu_clone_fold_bets", None)
        if bets is None:
            bets = {}
            V.graph._npu_clone_fold_bets = bets
        sub = (substrate if substrate is not None
               else rescue_rules.INT_SUBSTRATE)

        def _hint_pair(s, st):
            sv = V.graph.sizevars
            return (int(sv.optimization_hint(s)),
                    int(sv.optimization_hint(st)))

        bets[rescue_rules.bet_key(src_name, zip(sizes, strides), sub,
                                  resolve=_hint_pair)] = reason
    except Exception:
        pass


def npu_clone(x, *, memory_format=None):
    """NPU clone -- Line 1 of the clone-fold contract.

    Upstream keeps contiguous_format clone lazy so the scheduler folds the
    permuted view into the consumer's load -- catastrophic on Ascend when
    bishengir cannot rescue the folded load (mobilevit_s: 27-48 ms/launch
    vs ~1 ms eager), while over-materializing healthy folds costs 1.6-2.7x
    (clip_qkv / select_scatter / permute_simple).  fold_verdict decides;
    materialize lowers to one extern aclnn strided copy (vendor DMA ~12x
    faster than a generated triton transpose copy).  clone_policy:
    "contract" (default) / "fold-all"|None (upstream) / "materialize-all".
    Symbolic layouts: same verdict over the guard-free SizevarsSubstrate;
    clone_contract_dynamic=False restores the old skip-to-fold."""
    result = _upstream_clone(x, memory_format=memory_format)
    policy = ncfg.clone_policy
    if policy not in (None, "contract", "fold-all", "materialize-all"):
        raise ValueError(
            f"config.clone_policy must be one of None, 'contract', "
            f"'fold-all', 'materialize-all'; got {policy!r}")
    if policy in (None, "fold-all"):
        return result
    if memory_format != torch.contiguous_format:
        return result

    reason = "policy materialize-all"
    if policy != "materialize-all":
        layout = _clone_input_layout(x)
        if layout is None:
            log.debug("[clone-contract] fold (layout-unknowable): size=%s",
                      list(map(str, x.get_size())))
            return result
        _sizes, _strides = layout
        _substrate = None            # None -> plain-int default substrate
        _skip = None
        if any(not isinstance(v, int) for v in _sizes + _strides):
            # Dynamic shape: same algorithm over the guard-free substrate.
            if not ncfg.clone_contract_dynamic:
                log.debug("[clone-contract] fold (dynamic, "
                          "clone_contract_dynamic=False): size=%s stride=%s",
                          _sizes, _strides)
                return result
            try:
                _substrate = rescue_rules.SizevarsSubstrate(V.graph.sizevars)
            except Exception as e:                                # noqa: BLE001
                _skip = f"dynamic layout, substrate unavailable: {e!r}"
        if _skip is None:
            # Upstream row-major check (stride-first args), symbol-aware.
            if ir.is_contiguous_strides_for_shape(_strides, _sizes):
                log.debug("[clone-contract] fold (row-major): size=%s "
                          "stride=%s", _sizes, _strides)
                return result
            _itemsize = get_dtype_size(x.get_dtype())
            try:
                verdict, why = rescue_rules.fold_verdict(
                    _sizes, _strides, _itemsize,
                    max_swaps=ncfg.clone_rescue_bet_max_swaps,
                    min_axis=ncfg.clone_rescue_bet_min_axis,
                    substrate=_substrate)
            except Exception as e:                                # noqa: BLE001
                verdict, why = "materialize", (
                    f"dynamic verdict error (conservative): {e!r}")
            if verdict == "fold":
                # Bet identity: get_name() is pure delegation through
                # views/boxes to Buffer.name -- it never realizes.
                try:
                    _bet_src = x.get_name()
                except Exception:                                  # noqa: BLE001
                    _bet_src = None
                _record_fold_bet(_sizes, _strides, why, _substrate, _bet_src)
                log.debug("[clone-contract] fold (%s): size=%s stride=%s",
                          why, _sizes, _strides)
                return result
            reason = why
        else:
            reason = _skip

    # No IR stride queries here: x may be a generic View over an undecided
    # producer whose get_stride() raises (foldback lands here via fx-meta).
    log.debug("[clone-contract] materialize (%s), size=%s",
              reason, list(map(str, x.get_size())))
    try:
        return fallback_handler(aten.clone.default)(x, memory_format=memory_format)
    except Exception as e:
        # E.g. a DynamicView the extern kernel cannot realize: keep the lazy
        # clone (correctness net) but say so -- a materialize verdict
        # downgraded into the exact fold it rejected.
        log.debug("[clone-contract] materialize degraded to fold: %r", e)  # noqa: G200
        return result


overwrite_lowering(aten.clone, npu_clone, type_promotion_kind=None)


def npu_contiguous(x, memory_format=torch.contiguous_format):
    """NPU contiguous -- delegate to npu_clone.

    aten.contiguous has no upstream lowering (unlike as_strided), so the bulk
    fallback pass never sees it and a strict-mode compile of any graph that
    emits a bare contiguous node (e.g. inside the diag_embed decomposition
    chain) fails with MissingOperatorWithoutDecomp.  contiguous is exactly a
    clone with a memory_format contract, so reuse npu_clone: for an already
    row-major input fold_verdict folds it to a no-op view, and a non-contiguous
    input lowers to one on-device copy (generated or vendor DMA) -- keeping the
    copy fuseable instead of a device-side FallbackKernel round-trip."""
    return npu_clone(x, memory_format=memory_format)


overwrite_lowering(aten.contiguous, npu_contiguous, type_promotion_kind=None)
# --- P1: separable aclnn index_select for aten._unsafe_index / aten.index ---
# msprof: the aclnn Index fallback costs 10ms/iter on yolov3's head (2
# launches), while eager runs the same x[:, :, ih[:,None], iw] near-zero via
# separable index_select. Lower the accepted pattern to two chained
# index_select FALLBACK calls (mirrors eager's fast dispatch path). Both
# entries are covered — dynamo traces x[:, :, a[:,None], b] to aten.index
# directly on some paths and to its _unsafe_index decomposition on others;
# both hit the same AICPU aclnnIndex fallback otherwise. Admission is
# guard-only (no config gate): the guards accept exactly the provably
# equivalent separable form (run-of-2: first index an (M,1) column, second
# 1-D; run-of-1: 1-D); every other shape combination keeps the upstream
# fallback.


# Reuse the original 65536 index-numel calibration bar for non-A5
# single-index admission (where upstream Triton indirect tl.load scales
# linearly with L, unlike A5's flat ~38 us gather). On Ascend910B4 this is a
# bounded trade-off rather than a strict win at every point: p > 0 standalone
# wins at 65536 (305 vs 576 us), while p == 0 at 65536 is ~300 vs ~260 us
# (~40 us slower) before winning from 131072 onward (1.4x at 131K,
# 2.6-3.1x at 262K, 5.2x at 1M).
_WRAP_OWN_KERNEL_MIN_NUMEL = 65536


def _wrap_needs_own_kernel(idx):
    """True when wrapping idx cannot fuse into a producer loop."""
    import torch._inductor.ir as _ir
    data = getattr(idx, "data", None)
    while isinstance(data, (_ir.StorageBox, _ir.BaseView)):
        data = data.data
    return not isinstance(data, _ir.Pointwise)


def _index_numel_below_min(idx):
    """True only when idx's element count is statically below the threshold."""
    numel = sympy.Integer(1)
    for dim in idx.get_size():
        numel = numel * dim
    return V.graph.sizevars.statically_known_lt(
        numel, sympy.Integer(_WRAP_OWN_KERNEL_MIN_NUMEL)
    )


def _should_use_wrapped_index_select(p, idxs):
    """Decide whether wrapping + index_select beats _index_tail.

    For a separable 2-index outer product ((M, 1) + (L,)), _index_tail falls
    back to 2D-broadcast AICPU aclnnIndex, so keep the chained index_select
    rewrite regardless of index length.

    For a single leading-dim tensor index (p == 0), _index_tail routes to
    upstream Triton index_impl (single fused kernel with native negative-index
    wrapping). On A5, that gather stays flat through L=1M and beats
    wrap + extern index_select across all sizes; on non-A5 (e.g. 910B4),
    indirect tl.load scales linearly with L, so switch to wrapped index_select
    once index numel reaches _WRAP_OWN_KERNEL_MIN_NUMEL.

    For a single non-leading-dim index (p > 0), _index_tail is a single-index
    aclnnIndex extern: take the rewrite when the wrap fuses into an unrealized
    pointwise producer (zero extra launch). When a standalone wrap kernel is
    needed, A5 conservatively keeps _up (aclnnIndex), while non-A5 switches to
    wrapped index_select once index numel reaches _WRAP_OWN_KERNEL_MIN_NUMEL.
    """
    if len(idxs) == 2:
        return True
    idx = idxs[0]
    if p == 0:
        if _device_props.is_a5():
            return False
        return not _index_numel_below_min(idx)
    if not _wrap_needs_own_kernel(idx):
        return True
    if _device_props.is_a5():
        return False
    return not _index_numel_below_min(idx)


def _wrap_negative_index(idx, size):
    """idx with ATen's negative-index wrap applied, or None if unavailable.

    aten.index accepts negative indices and wraps them (-1 is the last
    element); aten.index_select does NOT -- upstream treats a negative
    index as out of range. Rewriting the former into the latter therefore
    narrows the accepted input, and on NPU an out-of-range index reaches
    GatherV3 without an eager error. Wrap once on the index tensor itself,
    outside the gather.
    """
    from torch._inductor.lowering import lowerings as _lowerings
    try:
        _lt = _lowerings[torch.ops.aten.lt.Scalar]
        _add = _lowerings[torch.ops.aten.add.Tensor]
        _where = _lowerings[torch.ops.aten.where.self]
    except KeyError:
        return None
    return _where(_lt(idx, 0), _add(idx, size), idx)


def _index_select_rewrite(x, indices, _up):
    import torch._inductor.ir as _ir
    # Accepted pattern: len(indices) == x.ndim; exactly one run of 1-2
    # consecutive Tensor entries; all other entries None.
    if not isinstance(x, _ir.TensorBox) or len(indices) != len(x.get_size()):
        return _up(x, indices)
    tensor_pos = [i for i, t in enumerate(indices) if t is not None]
    if not tensor_pos:
        return _up(x, indices)
    if any(not isinstance(indices[i], _ir.TensorBox) for i in tensor_pos):
        return _up(x, indices)
    if tensor_pos != list(range(tensor_pos[0], tensor_pos[-1] + 1)):
        return _up(x, indices)
    if len(tensor_pos) > 2:
        return _up(x, indices)
    p = tensor_pos[0]
    idxs = [indices[p + k] for k in range(len(tensor_pos))]
    for t in idxs:
        if not _is_integer_index_dtype(t.get_dtype()):
            return _up(x, indices)
        size = list(t.get_size())
        if len(size) == 2:
            if not V.graph.sizevars.statically_known_equals(
                    size[1], sympy.Integer(1)):
                return _up(x, indices)
    # G8 (joint semantics): index rank must be 1 or 2 — rank-0 keeps the dim
    # under aten semantics (index_select drops the trailing 1), rank>=3 has
    # no index_select form. Run-of-2 accepts exactly the separable
    # outer-product broadcast x[..., a(La,1), b(Lb,)]: within the column
    # restriction above it is the only combination whose aten broadcast
    # equals the chained result shape (..., La, Lb) — pairing/diagonal
    # both-1-D and both-column forms pair indices differently and must fall
    # back. Run-of-1 admits 1-D only for the same reason.
    if any(len(t.get_size()) not in (1, 2) for t in idxs):
        return _up(x, indices)
    if len(idxs) == 1:
        if len(idxs[0].get_size()) != 1:
            return _up(x, indices)
    elif len(idxs[0].get_size()) != 2 or len(idxs[1].get_size()) != 1:
        return _up(x, indices)
    if not _should_use_wrapped_index_select(p, idxs):
        return _up(x, indices)
    # Require concrete static dim sizes for every indexed dimension before
    # emitting any IR so symbolic/unbacked dims conservatively keep _up
    # without constructing throwaway buffers or forcing symbolic guards.
    dim_sizes = []
    for k in range(len(idxs)):
        dim_size = x.get_size()[p + k]
        if not isinstance(dim_size, (int, sympy.Integer)):
            return _up(x, indices)
        dim_sizes.append(int(dim_size))
    from torch._inductor.lowering import lowerings as _lowerings
    if not all(
        op in _lowerings
        for op in (
            torch.ops.aten.lt.Scalar,
            torch.ops.aten.add.Tensor,
            torch.ops.aten.where.self,
        )
    ):
        return _up(x, indices)
    _up_reshape = _lowerings[torch.ops.aten.reshape.default]
    _aclnn_index_select = fallback_handler(torch.ops.aten.index_select.default)
    out = x
    for k, t in enumerate(idxs):
        flat = _up_reshape(t, [-1]) if len(t.get_size()) == 2 else t
        wrapped = _wrap_negative_index(flat, dim_sizes[k])
        if wrapped is None:
            return _up(x, indices)
        out = _aclnn_index_select(out, p + k, wrapped)
    return out


def _is_simple_row_gather(x, indices):
    """True for x[idx] with a single leading-dim 1-D integer index
    (== index_select(x, 0, idx))."""
    if not (
        isinstance(x, ir.TensorBox)
        and len(x.get_size()) > 0
        and len(indices) == 1
        and isinstance(indices[0], ir.TensorBox)
        and len(indices[0].get_size()) == 1
    ):
        return False
    return _is_integer_index_dtype(indices[0].get_dtype())


def npu_unsafe_index(x, indices):
    from torch._inductor.subgraph_lowering import PointwiseSubgraphLowering

    if isinstance(V.graph, PointwiseSubgraphLowering):
        from torch._inductor.lowering import index_impl

        return index_impl(x, indices, check=False)
    # Precision-fallback dtypes keep the aclnn extern (as in npu_index_select).
    if (
        isinstance(x, ir.TensorBox)
        and x.get_dtype() in LOWERING_PRECISION_FALLBACK_DTYPES
    ):
        return fallback_handler(aten._unsafe_index.Tensor)(x, indices)
    # Simple row gather x[idx] == index_select(x, 0, idx): same wrap_neg
    # lowering, unless master's perf decision prefers the wrapped aclnn
    # index_select (non-A5 large gathers).
    if _is_simple_row_gather(x, indices) and not _should_use_wrapped_index_select(
            0, [indices[0]]):
        return npu_lowering_index_select(
            x, 0, indices[0], wrap_neg=True, allow_register_gather=False
        )
    return _index_select_rewrite(x, indices, _up_unsafe_index_tail)


def npu_index(x, indices):
    from torch._inductor.subgraph_lowering import PointwiseSubgraphLowering

    if isinstance(V.graph, PointwiseSubgraphLowering):
        from torch._inductor.lowering import index_impl

        return index_impl(x, indices, check=True)
    # Precision-fallback dtypes keep the aclnn extern (as in npu_index_select).
    if (
        isinstance(x, ir.TensorBox)
        and x.get_dtype() in LOWERING_PRECISION_FALLBACK_DTYPES
    ):
        return fallback_handler(aten.index.Tensor)(x, indices)
    # Simple row gather x[idx] == index_select(x, 0, idx): same wrap_neg
    # lowering, unless master's perf decision prefers the wrapped aclnn
    # index_select (non-A5 large gathers).
    if _is_simple_row_gather(x, indices) and not _should_use_wrapped_index_select(
            0, [indices[0]]):
        return npu_lowering_index_select(
            x, 0, indices[0], wrap_neg=True, allow_register_gather=False
        )
    return _index_select_rewrite(x, indices, _up_index_tail)


import torch._inductor.lowering as _il_mod


def _upstream_index_lowering_or_fallback(name, op):
    handler = getattr(_il_mod, name, None)
    fallback = fallback_handler(op)
    if not callable(handler):
        return fallback

    def _lower(*args, **kwargs):
        try:
            return handler(*args, **kwargs)
        except (NotImplementedError, AttributeError):
            return fallback(*args, **kwargs)

    return _lower


_up_unsafe_index = _upstream_index_lowering_or_fallback(
    "_unsafe_index", torch.ops.aten._unsafe_index.Tensor
)
_up_index = _upstream_index_lowering_or_fallback(
    "index", torch.ops.aten.index.Tensor
)


def _index_tail(upstream, fallback):
    """Pick the tail lowering once ``_index_select_rewrite`` rejects a form.

    The upstream triton index lowering is required for a single tensor index
    on the leading dimension: it fuses the resulting indirect load into a
    staged kernel, whereas the aclnn extern gather would introduce a memory
    planning cycle.  It is *not* numerically correct for indices on
    non-leading dimensions (e.g. x[:, :, i] with i rank >= 3), so those keep
    the aclnn fallback used by the guard-only rewrite.
    """
    def _tail(x, indices):
        from torch._inductor.ir import TensorBox

        tensor_pos = [i for i, t in enumerate(indices) if t is not None]
        if (
            len(tensor_pos) == 1
            and tensor_pos[0] == 0
            and isinstance(indices[0], TensorBox)
        ):
            return upstream(x, indices)
        return fallback(x, indices)

    return _tail


_up_unsafe_index_tail = _index_tail(
    _up_unsafe_index, fallback_handler(torch.ops.aten._unsafe_index.Tensor)
)
_up_index_tail = _index_tail(
    _up_index, fallback_handler(torch.ops.aten.index.Tensor)
)

# gitcode #6119: the upstream scan lowering is verified on NPU only for
# innermost-axis scans with xnumel > 1 over fp16/bf16/fp32. Everything else
# keeps the extern fallback: xnumel == 1 hits the linearize fixup transpose
# (#6105, rank-1 is a special case), non-innermost axes are #6088/#6090, and
# int/bool/float64 scan codegen does not compile on triton-ascend.
_NPU_SCAN_GUARD_MARKER = "_npu_scan_safe_domain_guarded"


def _wrap_scan_safe_domain_guard():
    from torch._inductor.lowering import (
        cumsum as _upstream_cumsum,
        fallback_cumsum,
    )

    verified_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def guarded(scan_fn, fallback_fn):
        def inner(x, axis=None, dtype=None):
            ndim = len(x.get_size())
            scan_axis = axis if axis is not None else ndim - 1
            if ndim < 2 or scan_axis % ndim != ndim - 1:
                return fallback_fn(x, dim=axis, dtype=dtype)
            xnumel = 1
            for i, size in enumerate(x.get_size()):
                if i != scan_axis % ndim:
                    xnumel = xnumel * size
            out_dtype = dtype if dtype is not None else x.get_dtype()
            if (
                xnumel == 1
                or x.get_dtype() not in verified_dtypes
                or out_dtype not in verified_dtypes
            ):
                return fallback_fn(x, dim=axis, dtype=dtype)
            return scan_fn(x, axis=axis, dtype=dtype)

        setattr(inner, _NPU_SCAN_GUARD_MARKER, True)
        return inner

    def install_scan_guard(op, upstream_fn, fallback_fn):
        current = lowerings.get(op)
        if current is None:
            log.warning(
                "scan safe-domain guard: no registered lowering for %s; "
                "leaving it unguarded",
                op,
            )
            return
        if getattr(current, _NPU_SCAN_GUARD_MARKER, False):
            return
        if current is not upstream_fn:
            log.warning(
                "scan safe-domain guard: unexpected lowering for %s (%r); "
                "leaving it unguarded",
                op,
                current,
            )
            return
        lowerings[op] = guarded(current, fallback_fn)

    # cumsum only: it is the one scan op already outside the !49886 blacklist.
    # cumprod stays on the blacklist's extern fallback - re-owning it for the
    # verified domain needs a paired non-degradation measurement in that
    # domain first (rmch review on this PR).
    install_scan_guard(torch.ops.aten.cumsum.default, _upstream_cumsum, fallback_cumsum)


# _activate() imports the module first, THEN calls
# _register_npu_inductor_fallbacks(), whose make_fallback loop would clobber a
# directly-registered overwrite. Rebind the module-level registrar so the
# index lowerings are (re)applied after the fallback sweep.
_orig_npu_inductor_fallbacks = _register_npu_inductor_fallbacks


def _register_scatter_src_lowering():
    scatter_src_op = getattr(aten.scatter, "src", None)
    if scatter_src_op is None:
        return
    upstream_scatter_src = capture_lowering_baseline().lowerings_copy.get(
        scatter_src_op
    )
    if upstream_scatter_src is None:
        return

    def _npu_scatter_src(x, dim, index, src):
        if any(
            (
                arg.get_dtype() in LOWERING_PRECISION_FALLBACK_DTYPES
                if hasattr(arg, "get_dtype")
                else isinstance(arg, complex)
            )
            for arg in (x, src)
        ):
            out = fallback_handler(aten.clone.default)(x)
            ir.ScatterFallback(aten.scatter_.src, out, dim, index, src)
            return out
        return upstream_scatter_src(x, dim, index, src)

    overwrite_lowering(scatter_src_op, _npu_scatter_src, type_promotion_kind=None)
    install_device_lowering_dispatch((scatter_src_op,))


def _register_mm_dtype_lowering():
    mm_dtype_op = getattr(aten.mm, "dtype", None)
    if mm_dtype_op is None:
        return
    upstream_decomp = decompositions.get(mm_dtype_op)
    if upstream_decomp is not None and not getattr(
        upstream_decomp, "_npu_mm_dtype_guarded", False
    ):
        def _decompose_mm_dtype(self, *args, **kwargs):
            if self.device.type == "npu" and _get_backend() == "triton_experimental":
                return NotImplemented
            return upstream_decomp(self, *args, **kwargs)

        _decompose_mm_dtype._npu_mm_dtype_guarded = True
        decompositions[mm_dtype_op] = _decompose_mm_dtype

    import torch._inductor.kernel.mm as inductor_mm
    from torch._inductor.kernel.mm_common import mm_args

    aten_mm_dtype = getattr(inductor_mm, "aten_mm_dtype", None)
    if aten_mm_dtype is not None:
        def _npu_mm_dtype(mat1, mat2, out_dtype, *, layout=None):
            _, _, _, layout, mat1, mat2 = mm_args(
                mat1, mat2, layout=layout, out_dtype=out_dtype
            )
            return aten_mm_dtype.bind(
                (mat1, mat2), layout, out_dtype=out_dtype
            ).output_node()

        mm_dtype_lowering = _npu_mm_dtype
    else:
        mm_dtype_lowering = fallback_handler(mm_dtype_op, add_to_fallback_set=False)

    overwrite_lowering(mm_dtype_op, mm_dtype_lowering, type_promotion_kind=None)
    install_device_lowering_dispatch((mm_dtype_op,))


def _register_npu_inductor_fallbacks():  # noqa: F811
    _orig_npu_inductor_fallbacks()
    overwrite_lowering(torch.ops.aten._unsafe_index, npu_unsafe_index,
                       type_promotion_kind=None)
    overwrite_lowering(torch.ops.aten.index.Tensor, npu_index,
                       type_promotion_kind=None)
    _register_value_only_max_min_dim_lowerings()
    overwrite_lowering(
        aten.upsample_nearest2d_backward.default,
        npu_upsample_nearest2d_backward,
        type_promotion_kind=None,
    )
    _register_scatter_src_lowering()
    _register_mm_dtype_lowering()
    _register_dtype_aware_triton_routing()
    _wrap_scan_safe_domain_guard()
    _register_convolution_bias_routing()
    _register_foreach_pow_integer_guard()
    _register_precision_fallbacks()


_NEAREST2D_BWD_MAX_UNROLL_WINDOW = 64
# Provable exactness bound for single-step float32 inverse-index correction and
# int32 arithmetic: for 1 <= gi_d, go_d <= 2^20 (1_048_576), both integers are
# exact in IEEE-754 float32 (< 2^24) and |ceil(f32(k * s_bwd)) - exact_start(k)|
# <= 1, so one -1/+1 step is bit-exact for every finite positive scale. Larger
# static axes conservatively delegate to fallback_handler.
_NEAREST2D_BWD_MAX_F32_EXACT_DIM = 1 << 20
_NEAREST2D_BWD_MAX_INT32_DIM = (1 << 31) - 2


def _f32_scalar(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def _try_static_int(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, sympy.Integer):
        return int(val)
    if isinstance(val, sympy.Expr) and val.is_number and val.is_integer:
        return int(val)
    return None


def _try_static_scale(scale):
    if scale is None:
        return True, None
    if isinstance(scale, bool):
        return False, None
    if isinstance(scale, (int, float)):
        val = float(scale)
        return (math.isfinite(val), val)
    if isinstance(scale, sympy.Expr) and scale.is_number:
        val = float(scale)
        return (math.isfinite(val), val)
    return False, None


def _exact_nearest_start_host(k: int, gi_d: int, go_d: int, inv_s: float, s_bwd: float) -> int:
    if k <= 0:
        return 0
    if k >= gi_d:
        return go_d
    j = int(math.ceil(_f32_scalar(_f32_scalar(k) * s_bwd)))
    j = max(0, min(go_d, j))
    while j > 0 and math.floor(_f32_scalar(_f32_scalar(j - 1) * inv_s)) >= k:
        j -= 1
    while j < go_d and math.floor(_f32_scalar(_f32_scalar(j) * inv_s)) < k:
        j += 1
    return j


def _nearest2d_axis_spec(gi_d: int, go_d: int, scale, all_axes_equal=False):
    """Describe exact backward range mapping for one spatial axis.

    Reference is eager upsample_nearest2d_backward on NPU (the device tests
    in this file compare the compiled result against NPU eager); the general
    mapping is the exact preimage of the ATen forward ``nearest_idx`` index
    function, which is what ATen CPU scatters through:
    - whole-tensor spatial sizes equal -> identity (factor 1), even when an
      explicit scale differs from 1 (e.g. scale_factor=1.24 on a 4x4 map).
      The short-circuit is whole-tensor, hence ``all_axes_equal``: a single
      equal axis inside an otherwise rescaled tensor still honors its
      explicit scale;
    - explicit positive scale -> per-axis floorf(j * (1/scale)) mapping, even
      when the size ratio happens to be integral (scale_factor=2.1 on
      4 -> 8 must not take the 2x fast path). An explicit scale that states
      exactly a power-of-2 size ratio (scale_factor=4.0 on 32 -> 128) is the
      one case where the two agree bit for bit, and takes the integer fast
      path;
    - scale omitted/non-positive -> go_d == gi_d identity or go_d == 2 * gi_d
      2x fast path, else floorf(float32(j) * float32(gi_d) / float32(go_d)),
      clamped to gi_d - 1.
    Explicit scale == 1.0/2.0 has the same mapping as the id/2x fast paths.
    No CUDA parity is claimed: the CUDA backward kernel builds its bins from
    ``min(ceilf(k * scale), go)`` and has no equal-size identity
    short-circuit, so for equal sizes with an explicit scale it differs from
    both this mapping and ATen CPU.
    """
    explicit_scale = scale is not None and scale > 0.0
    if go_d == gi_d and (
        all_axes_equal or not explicit_scale or scale == 1.0
    ):
        return ("id", 1, 1, None, None)
    if go_d == 2 * gi_d and (
        not explicit_scale or scale == 2.0
    ):
        return ("2x", 2, 2, None, None)
    if explicit_scale:
        inv_s = _f32_scalar(1.0 / scale)
    else:
        inv_s = _f32_scalar(_f32_scalar(gi_d) / _f32_scalar(go_d))
    if not (inv_s > 0.0 and math.isfinite(inv_s)):
        return None
    s_bwd = _f32_scalar(1.0 / float(inv_s))
    if not (s_bwd > 0.0 and math.isfinite(s_bwd)):
        return None

    # Exact power-of-2 integer factor: the window partition of
    # avg_pool2d(factor) is the exact preimage of floorf(j * (1/scale)) when
    # 1/scale is exact in IEEE-754 float32, which holds for a power-of-2
    # ratio. Taken both when the scale is omitted/non-positive (ratio derived
    # from float32(gi_d) / float32(go_d)) and when an explicit scale states
    # exactly that ratio (scale_factor=4.0 on 32 -> 128 maps identically to
    # the derived 4x path; a non-power-of-2 integer scale like 3.0 or a
    # non-integer one like 2.1 keeps the general scale path, where the ratio
    # and the scale can disagree).
    fast_factor = None
    if go_d % gi_d == 0:
        ratio = go_d // gi_d
        explicit_matches_ratio = explicit_scale and scale == float(ratio)
        if (
            (not explicit_scale or explicit_matches_ratio)
            and (ratio & (ratio - 1)) == 0
            and go_d <= (1 << 24)
        ):
            fast_factor = ratio

    last_start = _exact_nearest_start_host(gi_d - 1, gi_d, go_d, inv_s, s_bwd)
    kmax = max(
        1,
        min(
            go_d,
            max(math.ceil(1.0 / float(inv_s)) + 1, go_d - last_start),
        ),
    )
    return ("scale", fast_factor, kmax, inv_s, s_bwd)


def npu_upsample_nearest2d_backward(
    x, output_size=None, input_size=None, scales_h=None, scales_w=None
):
    """Scale-aware Triton lowering for aten.upsample_nearest2d_backward.default.

    Matches eager NPU upsample_nearest2d_backward; see
    :func:`_nearest2d_axis_spec` for the index mapping and for how it relates
    to the ATen CPU and CUDA backward kernels.
    - Spatial input/output sizes equal on every axis are identity regardless
      of explicit scale; explicit scales otherwise drive the per-axis
      mapping.
    - Exact integer fast path (1x, 2x, or an exact power-of-2 ratio, taken
      both without an explicit scale and with an explicit scale that states
      exactly that ratio) reuses avg_pool2d(..., divisor_override=1) with
      fp32 accumulation for fp16/bf16.
    - General static scales/sizes with bounded window (h_kmax * w_kmax <= 64)
      emit a fusible Triton Pointwise kernel with exact float32 inverse bounds.
    - Symbolic spatial sizes, non-finite scales, or oversized unroll windows
      conservatively delegate to native fallback without introducing guards.
    """
    *_batch_go, go_h, go_w = x.get_size()
    *_batch_gi, gi_h, gi_w = input_size

    go_h_i = _try_static_int(go_h)
    go_w_i = _try_static_int(go_w)
    gi_h_i = _try_static_int(gi_h)
    gi_w_i = _try_static_int(gi_w)
    sh_ok, sh_val = _try_static_scale(scales_h)
    sw_ok, sw_val = _try_static_scale(scales_w)

    if (
        go_h_i is None
        or go_w_i is None
        or gi_h_i is None
        or gi_w_i is None
        or not sh_ok
        or not sw_ok
    ):
        return fallback_handler(
            aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
        )(x, output_size, input_size, scales_h, scales_w)

    orig_dtype = x.get_dtype()
    if gi_h_i <= 0 or gi_w_i <= 0 or go_h_i <= 0 or go_w_i <= 0:
        return Pointwise.create(
            device=x.get_device(),
            dtype=orig_dtype,
            inner_fn=lambda idx: ops.constant(0, orig_dtype),
            ranges=list(input_size),
        )

    h_spec = _nearest2d_axis_spec(
        gi_h_i, go_h_i, sh_val, all_axes_equal=(gi_h_i == go_h_i and gi_w_i == go_w_i)
    )
    w_spec = _nearest2d_axis_spec(
        gi_w_i, go_w_i, sw_val, all_axes_equal=(gi_h_i == go_h_i and gi_w_i == go_w_i)
    )
    if h_spec is None or w_spec is None:
        return fallback_handler(
            aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
        )(x, output_size, input_size, scales_h, scales_w)

    h_mode, h_fast, h_kmax, h_inv_s, h_s_bwd = h_spec
    w_mode, w_fast, w_kmax, w_inv_s, w_s_bwd = w_spec

    if (
        h_fast is not None
        and w_fast is not None
        and h_fast * w_fast <= _NEAREST2D_BWD_MAX_UNROLL_WINDOW
        and max(gi_h_i, go_h_i, gi_w_i, go_w_i) <= _NEAREST2D_BWD_MAX_INT32_DIM
    ):
        x.realize_hint()
        if orig_dtype in (torch.float16, torch.bfloat16):
            pooled = avg_pool2d(
                to_dtype(x, torch.float32), [h_fast, w_fast], divisor_override=1
            )
            return to_dtype(pooled, orig_dtype)
        return avg_pool2d(x, [h_fast, w_fast], divisor_override=1)

    if (
        h_kmax * w_kmax > _NEAREST2D_BWD_MAX_UNROLL_WINDOW
        or max(gi_h_i, go_h_i, gi_w_i, go_w_i) > _NEAREST2D_BWD_MAX_INT32_DIM
        or (h_mode == "scale" and max(gi_h_i, go_h_i) > _NEAREST2D_BWD_MAX_F32_EXACT_DIM)
        or (w_mode == "scale" and max(gi_w_i, go_w_i) > _NEAREST2D_BWD_MAX_F32_EXACT_DIM)
    ):
        return fallback_handler(
            aten.upsample_nearest2d_backward.default, add_to_fallback_set=False
        )(x, output_size, input_size, scales_h, scales_w)

    x.realize_hint()
    x_loader = x.make_loader()
    acc_dtype = (
        torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    )
    zero_other = 0.0 if acc_dtype.is_floating_point else 0

    def _axis_bounds(k_sym, gi_d, go_d, mode, inv_s, s_bwd):
        k32 = ops.index_expr(k_sym, torch.int32)
        if mode == "id":
            return k32, ops.add(k32, ops.constant(1, torch.int32))
        if mode == "2x":
            start = ops.mul(k32, ops.constant(2, torch.int32))
            return start, ops.add(start, ops.constant(2, torch.int32))

        zero_i = ops.constant(0, torch.int32)
        one_i = ops.constant(1, torch.int32)
        go_i = ops.constant(go_d, torch.int32)
        inv_s_c = ops.constant(inv_s, torch.float32)
        s_bwd_c = ops.constant(s_bwd, torch.float32)

        def _start_for(kv):
            kf = ops.to_dtype(kv, torch.float32)
            j = ops.to_dtype(ops.ceil(ops.mul(kf, s_bwd_c)), torch.int32)
            j = ops.minimum(ops.maximum(j, zero_i), go_i)
            jm1 = ops.maximum(ops.sub(j, one_i), zero_i)
            cond_dec = ops.and_(
                ops.gt(j, zero_i),
                ops.ge(ops.floor(ops.mul(ops.to_dtype(jm1, torch.float32), inv_s_c)), kf),
            )
            j = ops.where(cond_dec, ops.sub(j, one_i), j)
            cond_inc = ops.and_(
                ops.lt(j, go_i),
                ops.lt(ops.floor(ops.mul(ops.to_dtype(j, torch.float32), inv_s_c)), kf),
            )
            j = ops.where(cond_inc, ops.add(j, one_i), j)
            return ops.where(ops.eq(kv, zero_i), zero_i, j)

        start = _start_for(k32)
        end = ops.where(
            ops.eq(k32, ops.constant(gi_d - 1, torch.int32)),
            go_i,
            _start_for(ops.add(k32, one_i)),
        )
        return start, end

    def fn(idx):
        *batch_idx, kh, kw = idx
        h_start, h_end = _axis_bounds(kh, gi_h_i, go_h_i, h_mode, h_inv_s, h_s_bwd)
        w_start, w_end = _axis_bounds(kw, gi_w_i, go_w_i, w_mode, w_inv_s, w_s_bwd)

        zero_i = ops.constant(0, torch.int32)
        go_h_max = ops.constant(go_h_i - 1, torch.int32)
        go_w_max = ops.constant(go_w_i - 1, torch.int32)

        acc = None
        for dh in range(h_kmax):
            jh = h_start if dh == 0 else ops.add(h_start, ops.constant(dh, torch.int32))
            vh = ops.lt(jh, h_end)
            safe_h = ops.indirect_indexing(
                ops.minimum(ops.maximum(jh, zero_i), go_h_max),
                go_h_i,
                check=False,
                wrap_neg=False,
            )
            for dw in range(w_kmax):
                jw = w_start if dw == 0 else ops.add(w_start, ops.constant(dw, torch.int32))
                vw = ops.lt(jw, w_end)
                valid = ops.and_(vh, vw)
                safe_w = ops.indirect_indexing(
                    ops.minimum(ops.maximum(jw, zero_i), go_w_max),
                    go_w_i,
                    check=False,
                    wrap_neg=False,
                )

                def _load(_h=safe_h, _w=safe_w):
                    val = x_loader([*batch_idx, _h, _w])
                    if acc_dtype != orig_dtype:
                        val = ops.to_dtype(val, acc_dtype)
                    return val

                contrib = ops.masked(valid, _load, zero_other)
                acc = contrib if acc is None else ops.add(acc, contrib)

        if acc_dtype != orig_dtype:
            acc = ops.to_dtype(acc, orig_dtype)
        return acc

    return Pointwise.create(
        device=x.get_device(),
        dtype=orig_dtype,
        inner_fn=fn,
        ranges=list(input_size),
    )


def _register_value_only_max_min_dim_lowerings():
    """Avoid allocating dead int32 index buffers on value-only aten.max/min.dim."""
    from torch._inductor import lowering as _ind

    use_all_fn = getattr(_ind, "_current_node_uses_all_tuple_outputs", None)
    if use_all_fn is None:
        return
    for op, val_name, arg_name in (
        (aten.max.dim, "reduce_amax", "reduce_argmax"),
        (aten.min.dim, "reduce_amin", "reduce_argmin"),
    ):
        val_fn, arg_fn = getattr(_ind, val_name), getattr(_ind, arg_name)
        both_fn = getattr(_ind, f"{arg_name}_with_value")

        def _lowering(x, dim, keepdim=False, _v=val_fn, _a=arg_fn, _b=both_fn):
            if _ind.is_triton(x) and x.get_dtype() != torch.bool and use_all_fn((0, 1)):
                return _b(x, axis=dim, keepdims=keepdim)
            return (_v(x, axis=dim, keepdims=keepdim), _a(x, axis=dim, keepdims=keepdim))

        overwrite_lowering(op, _lowering, type_promotion_kind=None)

# Argument names whose int64 dtype represents element indices/coordinates,
# not full-width data values subject to 32-bit value truncation. Guarding on
# them would hijack fp32/fp16 data ops whose index arg is PyTorch's default
# int64 back to eager (e.g. index/scatter: 38.8x regression).
_PRECISION_GUARD_INDEX_ARG_NAMES = frozenset({"index", "indices"})


def _precision_guard_index_arg_positions(op):
    schema = getattr(op, "_schema", None)
    if schema is None:
        return frozenset()
    return frozenset(
        idx
        for idx, arg in enumerate(schema.arguments)
        if arg.name in _PRECISION_GUARD_INDEX_ARG_NAMES
    )


def _extract_conv_args(args, kwargs, expected_len):
    names = (
        "x",
        "weight",
        "bias",
        "stride",
        "padding",
        "dilation",
        "transposed",
        "output_padding",
        "groups",
    )
    if len(args) >= 9:
        return args[:9]
    if len(args) + len(kwargs) < expected_len:
        return None
    values = list(args)
    for name in names[len(values):]:
        if name in kwargs:
            values.append(kwargs[name])
        elif name == "x" and "input" in kwargs:
            values.append(kwargs["input"])
        else:
            return None
    return tuple(values[:9])


def _npu_convolution_with_bias(
    x,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """Lower NPU bias-ful convolution via upstream ExternKernelChoice without bias peeling."""
    from torch._inductor import config
    from torch._inductor.kernel import conv as upstream_conv
    from torch._inductor.utils import pad_listlike, sympy_product

    stride = tuple(stride)
    padding = tuple(padding)
    dilation = tuple(dilation)
    output_padding = tuple(output_padding)
    if not isinstance(groups, int):
        groups = V.graph.sizevars.guard_int(groups)
    if not isinstance(groups, int):
        raise AssertionError(f"Expected int for groups, got {type(groups)}")

    stride = tuple(V.graph.sizevars.guard_int_seq(stride))
    padding = tuple(V.graph.sizevars.guard_int_seq(padding))
    if transposed:
        dilation = tuple(V.graph.sizevars.guard_int_seq(dilation))

    if len(x.get_size()) == len(weight.get_size()) - 1:
        return lowerings[aten.squeeze](
            _npu_convolution_with_bias(
                lowerings[aten.expand](x, [1, *x.get_size()]),
                weight,
                bias,
                stride,
                padding,
                dilation,
                transposed,
                output_padding,
                groups,
            ),
            dim=0,
        )

    _, _, *kernel_shape = V.graph.sizevars.guard_int_seq(weight.get_size())
    ndim = len(kernel_shape)
    stride = pad_listlike(stride, ndim)
    padding = pad_listlike(padding, ndim)
    dilation = pad_listlike(dilation, ndim)
    output_padding = pad_listlike(output_padding, ndim)
    conv_kwargs = {
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "transposed": transposed,
        "output_padding": output_padding,
        "groups": groups,
    }

    hints_fn = getattr(V.graph.sizevars, "guarding_hints_or_throw", None)
    if hints_fn is None:
        hints_fn = V.graph.sizevars.size_hints

    def channels_last_conv():
        if V.graph.layout_opt and ndim == 2:
            return True
        layout = upstream_conv.conv_layout(x, weight, None, **conv_kwargs)
        req_stride_order = ir.get_stride_order(hints_fn(layout.stride))
        return req_stride_order == ir.NHWC_STRIDE_ORDER

    autotuning_gemm = config.max_autotune or config.max_autotune_gemm
    if (
        (config.conv_1x1_as_mm or (autotuning_gemm and channels_last_conv()))
        and upstream_conv.is_ones(kernel_shape)
        and upstream_conv.is_ones(stride)
        and upstream_conv.is_zeros(padding)
        and upstream_conv.is_ones(dilation)
        and not transposed
        and upstream_conv.is_zeros(output_padding)
        and groups == 1
        and V.graph.sizevars.statically_known_gt(sympy_product(x.get_size()), 0)
    ):
        return upstream_conv.convert_1x1_conv_to_mm(x, weight, bias)

    x.realize()
    weight.realize()
    if V.graph.layout_opt and ndim == 2:
        V.graph.num_channels_last_conv += 1
        x = ir.ExternKernel.require_channels_last(x)
        weight = ir.ExternKernel.require_channels_last(weight)
        layout = upstream_conv.conv_layout(x, weight, None, **conv_kwargs)
    else:
        layout = upstream_conv.conv_layout(x, weight, None, **conv_kwargs)
        req_stride_order = ir.get_stride_order(hints_fn(layout.stride))
        x = ir.ExternKernel.require_stride_order(x, req_stride_order)
        weight = ir.ExternKernel.require_stride_order(weight, req_stride_order)

    ordered_kwargs = [
        "stride",
        "padding",
        "dilation",
        "transposed",
        "output_padding",
        "groups",
    ]
    bias = ir.ExternKernel.realize_input(bias)
    if bias is None:
        raise AssertionError("bias must not be None after realize_input")
    bias.freeze_layout()
    V.graph.sizevars.guard_int_seq(bias.get_size())
    args = [x, weight, bias]
    choices = [
        upstream_conv.aten_convolution.bind(
            args, layout, ordered_kwargs, **conv_kwargs
        )
    ]
    selected = upstream_conv.autotune_select_algorithm(
        "convolution", choices, args, layout
    )
    return selected[0] if isinstance(selected, tuple) else selected


def _register_convolution_bias_routing():
    """Keep bias inside NPU convolution via ExternKernelChoice, without FallbackKernel.

    The upstream lowering peels the bias off for every non-CPU device
    (torch/_inductor/kernel/conv.py: "peel off the bias, cudnn is slower with
    it") and adds it back as a separate pointwise op, which rounds the
    convolution output to the tensor dtype before the bias is applied. CANN's
    convolution adds bias inside the kernel, off the fp32 accumulator, so the
    peeled form rounds twice and diverges from NPU eager by one ulp of the
    pre-bias magnitude -- far above the opinfo tolerances once the output
    cancels (nn.functional.conv3d f32, nn.functional.conv_transpose{1,2}d f16).

    For NPU convolutions with ``bias is not None``, route to
    ``_npu_convolution_with_bias`` which keeps upstream's unbatched handling,
    ``convert_1x1_conv_to_mm`` (``addmm``), ``conv_layout`` / stride ordering,
    and ``ExternKernelChoice(aten_convolution)`` while skipping only the cuDNN
    bias-peel branch. Bias-less and non-NPU (e.g. CPU) convolutions delegate
    directly to upstream. Both ``aten.convolution`` and ``aten._convolution``
    are wrapped because upstream ``_convolution`` invokes Python
    ``convolution(...)`` directly instead of ``lowerings[aten.convolution]``.
    """
    routed_specs = (
        (aten.convolution, 9),
        (aten.convolution.default, 9),
        (aten._convolution, 13),
        (aten._convolution.default, 13),
    )
    for key, expected_len in routed_specs:
        upstream = lowerings.get(key)
        if (
            upstream is None
            or getattr(upstream, "_is_fallback_handler", False)
            or getattr(upstream, "_npu_conv_bias_routing", False)
        ):
            continue

        def routed(*args, _upstream=upstream, _expected_len=expected_len, **kwargs):
            conv_args = _extract_conv_args(args, kwargs, _expected_len)
            if conv_args is None:
                return _upstream(*args, **kwargs)
            x, _, bias = conv_args[0], conv_args[1], conv_args[2]
            if bias is None or ir.get_device_type(x) != "npu":
                return _upstream(*args, **kwargs)
            return _npu_convolution_with_bias(*conv_args)

        routed._npu_conv_bias_routing = True
        lowerings[key] = routed


def _register_foreach_pow_integer_guard():
    """aten._foreach_pow.List: integer dtypes must not reach the upstream
    foreach pow lowering.  Upstream ``pow`` lowers integer TensorBox exponents
    through fallback_pow_tensor_tensor -> FallbackKernel; under
    BackendFeature.FOREACH the extern output is registered into the foreach
    operation_list and FusedSchedulerNode.__init__ crashes reading ``.group``
    off an ExternKernelSchedulerNode.  Route any integer-dtype input to one
    native fallback at the foreach entry (upstream pow falls back for integer
    tensors anyway) instead of letting each list element become a fallback
    pow.  Float dtypes keep the TE Triton kernel (1.78x fp32 / 1.62x bf16 at
    8x1024x1024, review-measured on 950DT)."""
    op = torch.ops.aten._foreach_pow.List
    upstream = lowerings.get(op)
    if upstream is None or getattr(upstream, "_npu_foreach_pow_int_guard", False):
        return
    native = fallback_handler(op, add_to_fallback_set=False)

    def guarded(*args, _upstream=upstream, _native=native, **kwargs):
        for arg in tree_leaves((args, kwargs)):
            if hasattr(arg, "get_dtype") and is_integer_dtype(arg.get_dtype()):
                return _native(*args, **kwargs)
        return _upstream(*args, **kwargs)

    guarded._npu_foreach_pow_int_guard = True
    lowerings[op] = guarded

def _register_precision_fallbacks():
    """Guard full-width values after fallback and dtype routing registration.

    index/indices arguments (positional by schema, or keyword) are element
    coordinates, not full-width data values; skip them so an fp32/fp16 data op
    with int64 indices is not wrongly routed to eager (38.8x index/scatter
    regression).
    """
    for op, upstream in list(lowerings.items()):
        if not isinstance(op, torch._ops.OpOverload):
            continue
        if is_lowering_fallback(op) or not is_precision_fallback(op):
            continue
        # An op that is also on EXPLICIT_FALLBACK_LIST is already served by a
        # fallback handler. Wrapping it replaces that handler with an untagged
        # closure, so lowerings[op] no longer looks like a fallback to consumers
        # that check ``_is_fallback_handler`` (e.g. the black-list sync tests).
        # The guard is a no-op for pure precision entries: only the fallback
        # branch below is skipped, and the fallback handler is what the wrapped
        # ``_upstream`` call would have reached anyway.
        qualname = getattr(upstream, "__qualname__", "")
        if getattr(upstream, "_is_fallback_handler", False) is True or (
            isinstance(qualname, str) and "fallback_handler" in qualname
        ):
            continue
        native = fallback_handler(op, add_to_fallback_set=False)
        skip_pos = _precision_guard_index_arg_positions(op)

        def guarded(*args, _upstream=upstream, _native=native, _skip_pos=skip_pos, **kwargs):
            check_args = (
                tuple(a for idx, a in enumerate(args) if idx not in _skip_pos)
                if _skip_pos
                else args
            )
            check_kwargs = (
                {k: v for k, v in kwargs.items() if k not in _PRECISION_GUARD_INDEX_ARG_NAMES}
                if _skip_pos
                else kwargs
            )
            for arg in tree_leaves((check_args, check_kwargs)):
                dtype = arg if isinstance(arg, torch.dtype) else None
                if hasattr(arg, "get_dtype"):
                    dtype = arg.get_dtype()
                if dtype in LOWERING_PRECISION_FALLBACK_DTYPES or isinstance(arg, complex):
                    return _native(*args, **kwargs)
            return _upstream(*args, **kwargs)

        if getattr(upstream, "_npu_conv_bias_routing", False):
            guarded._npu_conv_bias_routing = True
        lowerings[op] = guarded


# erf/log1p stay out of dtype-aware routing: their upstream triton lowerings
# already serve every dtype; routing them
# would divert fp32/f64 to extern and regress test_log1p_pointwise.
_DTYPE_AWARE_TRITON_OPS = (
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "ceil",
    "copysign", "cosh", "erfinv", "floor", "fmod", "isinf",
    "isnan", "lgamma", "log10", "nextafter", "sinh", "trunc",
)


def _register_dtype_aware_triton_routing():
    """f16/bf16 take upstream triton lowering (with fp32 upcast); the rest go
    extern fallback. f64 stays extern (triton compute-type remap breaks the
    precision tolerance)."""
    for name in _DTYPE_AWARE_TRITON_OPS:
        packet = getattr(torch.ops.aten, name)
        # Walk every overload (e.g. fmod's .default/.out); a graph node can carry any of them.
        for ovl_name in packet.overloads():
            overload = getattr(packet, ovl_name)
            upstream = lowerings.get(overload)
            if upstream is None:
                continue
            eager = fallback_handler(overload)

            def _lower(x, *args, _eager=eager, _upstream=upstream, **kwargs):
                try:
                    dtype = x.get_dtype()
                except Exception:
                    dtype = None
                if dtype in (torch.float16, torch.bfloat16):
                    return _upstream(x, *args, **kwargs)
                return _eager(x, *args, **kwargs)

            overwrite_lowering(overload, _lower, type_promotion_kind=None)
