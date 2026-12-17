# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Licensed under the Apache-2.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Post-grad fx pass: insert c10d wait_tensor after async collective outputs.

The TE backend keeps c10d collectives in the lowering fallback list, so they go
through make_fallback (an eager aclnn HCCL launch) instead of the upstream
comm_lowering (_CollectiveKernel), which models the async HCCL launch -> wait
dependency. For the *_out variants and the still-blacklisted collectives
(B1/B2: all_gather_into_tensor[_out], all_to_all_single, batch_p2p_ops,
broadcast, reduce_scatter_tensor[_out]) the output can be consumed before the
collective completes, returning wrong values. This pass inserts
`_c10d_functional.wait_tensor(output)` after each c10d collective that produces
a tensor result, so downstream readers wait.

wait_tensor on NPU dispatches to c10d::wait_tensor (ProcessGroup.cpp), which
pops the Work registered for the tensor's storage by the collective call
(e.g. Functional.cpp all_gather_into_tensor_out -> register_work(output, work))
and blocks on work->wait(); it is a genuine wait, not a no-op.
"""

import operator

import torch
from torch._higher_order_ops import auto_functionalize
from torch._inductor.custom_graph_pass import (
    CustomGraphPass,
    get_custom_graph_passes,
    get_hash_for_files,
)

_AUTO_FUNCTIONALIZED = auto_functionalize.auto_functionalized
_AUTO_FUNCTIONALIZED_V2 = auto_functionalize.auto_functionalized_v2

# The tensor-producing, non-inplace `_c10d_functional` collectives the TE
# backend keeps in its lowering fallback list. Ops NOT on that list (e.g.
# all_reduce, reduce_scatter_tensor_coalesced) go through upstream
# comm_lowering, which already models the async launch -> wait dependency;
# inserting another wait_tensor there would only serialize the pipeline.
# isend/irecv register their Work on the returned tensor (Functional.cpp), so
# waiting on it is a real wait; they are covered here as well.
_COLLECTIVE_PACKETS = frozenset({
    "all_gather_into_tensor",
    "all_gather_into_tensor_out",
    "all_gather_into_tensor_coalesced",
    "all_reduce_coalesced",
    "all_to_all_single",
    "batch_p2p_ops",
    "broadcast",
    "irecv",
    "isend",
    "reduce_scatter_tensor",
    "reduce_scatter_tensor_out",
})

# Collectives returning Tensor[] (detected from the op schema in
# _returns_tensor_list, not a hardcoded name list): wait_tensor takes a single
# Tensor, so the wait must attach to each element (via operator.getitem), never
# to the list. Among the fallback-list collectives these are the coalesced
# gather/reduce and batch_p2p_ops.

def _is_wait_tensor_node(node):
    """True if a node is a c10d wait_tensor call."""
    if node.op != "call_function":
        return False
    target = node.target
    if target is torch.ops._c10d_functional.wait_tensor:
        return True
    if isinstance(target, torch._ops.OpOverload):
        return (
            target.namespace in ("_c10d_functional", "c10d_functional")
            and target.overloadpacket.__name__ == "wait_tensor"
        )
    return False


def _collective_target(node):
    """The wrapped _c10d_functional OpOverload for a collective node, or None.

    *_out variants are wrapped by AOTAutograd's auto_functionalized /
    auto_functionalized_v2 HigherOrderOperator; unwrap the first arg (the
    wrapped OpOverload). Non-_c10d_functional nodes return None.
    """
    target = node.target
    if isinstance(target, torch._ops.OpOverload):
        if target.namespace == "_c10d_functional":
            return target
        return None
    if target in (_AUTO_FUNCTIONALIZED, _AUTO_FUNCTIONALIZED_V2):
        wrapped = node.args[0] if node.args else None
        if (
            isinstance(wrapped, torch._ops.OpOverload)
            and wrapped.namespace == "_c10d_functional"
        ):
            return wrapped
    return None


def _collective_packet(node):
    target = _collective_target(node)
    return target.overloadpacket.__name__ if target is not None else None


def _is_c10d_collective(node):
    if node.op != "call_function":
        return False
    packet = _collective_packet(node)
    if packet is None:
        return False
    # In-place variants (all_reduce_coalesced_) return None; wait_tensor is
    # handled separately. Only tensor-producing collectives need a wait.
    return packet in _COLLECTIVE_PACKETS and not packet.endswith("_")


def _is_tensor_list_type(t):
    """True if a schema type is a list of tensors (Tensor[]).

    torch stringifies ListType(Tensor) as "Tensor[]" (newer) or
    "List[Tensor]" (torch 2.15); check both, with the type class as backstop.
    """
    if str(t) in ("Tensor[]", "List[Tensor]"):
        return True
    try:
        return isinstance(t, torch._C.ListType) and str(t.getElementType()) == "Tensor"
    except Exception:
        return False


def _returns_tensor_list(node):
    """True if the collective's schema returns Tensor[] (a list of tensors).

    Read from the op schema rather than an op-name list so any
    Tensor[]-returning collective is covered uniformly (the coalesced
    gather/reduce and batch_p2p_ops).
    """
    target = _collective_target(node)
    if target is None:
        return False
    ret = target._schema.returns
    return len(ret) == 1 and _is_tensor_list_type(ret[0].type)


def _wait_targets(node):
    """Return the tensor-valued outputs a wait should attach to.

    An auto_functionalized / auto_functionalized_v2 HOP value may be a tuple
    consumed through operator.getitem (wait on each getitem) or, when the
    lowering folds the out-variant into a single tensor, consumed directly
    (fall back to the node itself). Direct OpOverload collectives return a
    single Tensor.
    """
    if node.target in (_AUTO_FUNCTIONALIZED, _AUTO_FUNCTIONALIZED_V2):
        gis = [u for u in node.users if u.target is operator.getitem]
        if gis:
            return gis
        return [node]
    return [node]


def _node_order_map(graph):
    return {n: idx for idx, n in enumerate(graph.nodes)}


def _insert_wait_before_earliest_user(graph, target):
    """Insert wait_tensor(target) right before target's earliest unwaited user.

    Skips insertion when all users are already wait_tensor nodes (avoiding
    duplicate premature waits) and places the wait immediately before the
    earliest unwaited consumer so independent compute between the collective
    launch and its first consumer retains async HCCL overlap.
    """
    unwaited_users = [u for u in target.users if not _is_wait_tensor_node(u)]
    if not unwaited_users:
        return None
    order = _node_order_map(graph)
    earliest_user = min(unwaited_users, key=lambda u: order[u])
    with graph.inserting_before(earliest_user):
        wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (target,)
        )
    if "val" in target.meta:
        wait.meta["val"] = target.meta["val"]
    for user in unwaited_users:
        user.replace_input_with(target, wait)
    return wait


def _coalesced_count(node):
    """Number of output tensors of a Tensor[]-returning collective, or None."""
    val = node.meta.get("val")
    if isinstance(val, (list, tuple)):
        return len(val)
    # Fall back to the schema's first Tensor[] input: the output list is one
    # tensor per input for the coalesced gather/reduce and batch P2P variants.
    # The tensor list is not always arg 0 (batch_p2p_ops carries it at arg 3).
    target = _collective_target(node)
    if target is None:
        return None
    for idx, arg in enumerate(target._schema.arguments):
        if _is_tensor_list_type(arg.type):
            if not (0 <= idx < len(node.args)):
                return None
            args = node.args[idx]
            if isinstance(args, (list, tuple)):
                return len(args)
            return None
    return None


def _insert_tensor_list_waits(graph, node):
    """Wait on each element of a Tensor[]-returning collective.

    The returned list is normally consumed through operator.getitem; wait on
    each getitem (the extracted tensor). If the list itself is consumed
    directly (e.g. passed to torch.cat), wait on each element via fresh
    getitem nodes and rebuild the list so direct consumers read waited
    elements. Coalesced collectives register the same Work against every
    output tensor (Functional.cpp), so waiting on each element is idempotent.
    """
    gis = [u for u in node.users if u.target is operator.getitem]
    direct = [u for u in node.users if u not in gis and not _is_wait_tensor_node(u)]
    for gi in gis:
        if len(gi.users) != 0:
            _insert_wait_before_earliest_user(graph, gi)
    if not direct:
        return
    count = _coalesced_count(node)
    if count is None:
        # Cannot enumerate the list statically; waiting on the list value
        # would be a runtime type error, so leave it alone.
        return
    order = _node_order_map(graph)
    earliest_direct = min(direct, key=lambda u: order[u])
    val_list = node.meta.get("val")
    waited = []
    with graph.inserting_before(earliest_direct):
        for i in range(count):
            gi = graph.call_function(operator.getitem, (node, i))
            wait = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default, (gi,)
            )
            if isinstance(val_list, (list, tuple)) and i < len(val_list):
                gi.meta["val"] = val_list[i]
                wait.meta["val"] = val_list[i]
            waited.append(wait)
        rebuilt = graph.call_function(list, (tuple(waited),))
        if isinstance(val_list, (list, tuple)):
            rebuilt.meta["val"] = list(val_list)
    for user in direct:
        user.replace_input_with(node, rebuilt)


def insert_c10d_waits(graph):
    for node in list(graph.nodes):
        if not _is_c10d_collective(node):
            continue
        if _returns_tensor_list(node):
            _insert_tensor_list_waits(graph, node)
            continue
        for target in _wait_targets(node):
            if len(target.users) == 0:
                continue
            if any(_is_wait_tensor_node(u) for u in target.users):
                # A wait_tensor already consumes this output (e.g. an
                # overlap_scheduling graph ag -> mm -> wait -> consumer);
                # inserting another would double-wait and serialize the async
                # collective against independent compute.
                continue
            _insert_wait_before_earliest_user(graph, target)
    graph.lint()
    return graph


class C10dWaitPass(CustomGraphPass):
    """Post-grad pass inserting wait_tensor after c10d collectives.

    A uuid-bearing CustomGraphPass (rather than a raw callable) keeps the
    cross-process FX graph cache enabled and lets the TE backend's
    _install_elide_int_float_int_pass compose with it.
    """

    def __call__(self, graph):
        insert_c10d_waits(graph)

    def uuid(self):
        return get_hash_for_files((__file__,))


def patch_c10d_wait_pass():
    """Compose C10dWaitPass into post_grad_custom_post_pass.

    The slot already holds a chain of backend-installed passes by the time this
    runs (TE: TeSourcePinPass + ElideIntFloatIntPass; triton: AscendCustomPostPass).
    Replacing it wholesale would drop those passes and, as a raw callable, also
    disable the FX graph cache; compose instead.
    """
    from torch._inductor import config as inductor_config

    prev = get_custom_graph_passes(inductor_config.post_grad_custom_post_pass)
    chain = [p for p in prev if not isinstance(p, C10dWaitPass)]
    chain.append(C10dWaitPass())
    inductor_config.post_grad_custom_post_pass = chain
