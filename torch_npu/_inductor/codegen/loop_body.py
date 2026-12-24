"""Rebuild coordinate-dependent LoopBodies without modifying the source body."""

import collections
import functools
import itertools

import sympy
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.loop_body import (
    CaptureIndexing,
    CountOps,
    InterpreterShim,
    LightTracer,
    LoopBody,
    LoopBodyBlock,
    MemoryUsageType,
)
from torch._inductor.virtualized import V, ops
from torch.fx.traceback import preserve_node_meta

from .. import config as npu_config
from .axis_analysis import NPUAxisAnalyzer
from .codegen_contracts import NodeCoordinateMap


class _ReplayBlock:
    """Callable graph view for the community masked lowerer."""

    def __init__(self, graph, submodules):
        self.graph = graph
        self.submodules = submodules

    def __call__(self):
        return InterpreterShim(self.graph, self.submodules).run(V.get_ops_handler())


class _BodyReplay:
    """Read source graphs through locally owned index state and bindings.

    Source blocks and their submodules are never invoked. A fresh interpreter
    reads each graph; masked children share only this replay's temporary state.
    Coordinates and indirect values are substituted simultaneously from the
    base expressions, so renaming indirect0 to indirect1 cannot cascade into a
    later replacement of the source indirect1.
    """

    def __init__(self, body, node_map=None):
        self.variables = (
            node_map.new_iter_vars + node_map.new_reduce_vars
            if node_map is not None
            else tuple(body.var_ranges)
        )
        self.expressions = (
            {name: result.rewritten for name, result in node_map.indexing}
            if node_map is not None
            else body.indexing_exprs
        )
        self.coordinates = None
        self.indirect = {}
        self.submodules = {}
        self.root_block = _ReplayBlock(body.root_block.graph, self.submodules)
        self.subblocks = {
            name: _ReplayBlock(block.graph, self.submodules)
            for name, block in body.subblocks.items()
        }
        bindings = (
            {binding.target: binding for binding in node_map.indirect_bindings}
            if node_map is not None
            else {}
        )
        for name, fn in body.submodules.items():
            if getattr(fn, "__func__", None) is LoopBody.get_index:
                self.submodules[name] = self.get_index
                continue
            clone = fn.clone
            metadata = clone.keywords
            if clone.func is LoopBody.bind_masked_shim:
                self.submodules[name] = LoopBody.bind_masked_shim(self, metadata["name"])
            elif clone.func is LoopBody.bind_scan_shim:
                self.submodules[name] = LoopBody.bind_scan_shim(
                    self, metadata["combine_fn"]
                )
            elif clone.func is LoopBody.bind_set_indirect_shim:
                if node_map is not None:
                    binding = bindings[name]
                    var, size, check, wrap = (
                        binding.symbol,
                        binding.size.rewritten,
                        binding.check,
                        binding.wrap_neg,
                    )
                else:
                    var, size, check, wrap = (
                        metadata[key] for key in ("var", "size", "check", "wrap_neg")
                    )
                self.submodules[name] = self.bind_indirect(var, size, check, wrap)
            else:
                raise ValueError(f"unsupported LoopBody binding: {name}")

    def expression(self, expr):
        assert self.coordinates is not None
        return sympy.sympify(expr).xreplace({**self.coordinates, **self.indirect})

    def get_index(self, name):
        return self.expression(self.expressions[name])

    def bind_indirect(self, var, size, check, wrap_neg):
        def indirect(value):
            # Debug lowering supplies preprocessed indices during kernel emission.
            wrap = wrap_neg and not (npu_config.dump_fx_graph and isinstance(value, CSEVariable))
            self.indirect[var] = V.ops.indirect_indexing(
                value, self.expression(size), check, wrap
            )

        return indirect

    def __call__(self, *indices, allow_same_symbol_in_index=False):
        index = tuple(itertools.chain.from_iterable(indices))
        assert len(index) == len(self.variables)
        assert allow_same_symbol_in_index or all(v not in self.variables for v in index)
        assert self.coordinates is None
        self.coordinates = dict(zip(self.variables, index))
        try:
            return self.root_block()
        finally:
            self.coordinates = None
            self.indirect.clear()


class _CaptureIndexing(CaptureIndexing):
    def _simplify(self, expr):
        # Do not re-enter SizeVarAllocator.simplify_with_ranges (or introduce
        # IndexPropagation's additional assumptions) after the proven rewrite.
        return self.body._analyzer.analyze_expression(
            sympy.sympify(expr),
            self.body.var_ranges,
            opaque_symbols=self.body.indirect_vars,
        ).rewritten

    def masked(self, mask_proxy, masked_body, other_proxy):
        name = self.body.add_submodule(None, "masked_subblock")
        self.body.submodules[name] = self.body.bind_masked_shim(name)
        self.body.subblocks[name] = _capture_block(self.body, masked_body, [])
        return self.tracer.create_proxy(
            "call_module", name, (mask_proxy, other_proxy), {}
        )


def _capture_block(body, fn, args):
    # LoopBodyBlock hardcodes CaptureIndexing and optional IndexPropagation.
    # Keep this bridge small: reuse the community tracer, counting handler,
    # capture operations, block interpreter and shims, with only our proven
    # index simplifier. This allocates a block; it is not Block.clone().
    block = LoopBodyBlock.__new__(LoopBodyBlock)
    block.body = body
    tracer = LightTracer()
    proxy_ops = tracer.create_proxy("placeholder", "ops", (), {})
    handler = CountOps(_CaptureIndexing(proxy_ops, body, tracer), body.op_counts)
    with V.set_ops_handler(handler):
        ops.output(fn(*args))
    block.graph = tracer.graph
    return block


class _ReplayLoopBody(LoopBody):
    def __call__(self, *indices, allow_same_symbol_in_index=False):
        # Replay owns its temporary bindings, including coordinate-dependent
        # indirect bounds, and clears them even if emission raises.
        return _BodyReplay(self)(
            *indices, allow_same_symbol_in_index=allow_same_symbol_in_index
        )


class _ReindexedLoopBody(_ReplayLoopBody):
    def __init__(self, replay, node_map, sizevars):
        self._analyzer = NPUAxisAnalyzer(sizevars)
        i, r = list(node_map.new_iter_vars), list(node_map.new_reduce_vars)
        ranges = dict(zip(i + r, sum(node_map.new_ranges, ())))
        try:
            super().__init__(
                functools.partial(replay, allow_same_symbol_in_index=True),
                (i, r),
                ranges,
                i,
                r,
            )
        finally:
            del self._analyzer

    def _init_with_tracing(self, fn, args):
        self.indexing_exprs = {}
        self.indexing_exprs_name = {}
        self.submodules = {"get_index": self.get_index}
        self.subblocks = {}
        self.indirect_vars = []
        self.indirect_var_ranges = {}
        self.memory_usage = {kind: [] for kind in MemoryUsageType}
        self.op_counts = collections.Counter()
        try:
            self.root_block = _capture_block(self, fn, args)
            self.has_partial_accumulate = bool(
                self.root_block.graph.find_nodes(
                    op="call_method", target="partial_accumulate"
                )
            )
        finally:
            del self.indexing_exprs_name


def reindex_loop_body(original: LoopBody, node_map: NodeCoordinateMap, sizevars):
    """Build fresh graphs/statistics from an analyzer-approved coordinate map.

    ``indexing`` already composes every source index with ``old_indices``;
    indirect bounds are separately composed in ``indirect_bindings``. Retain
    the source value graph, callbacks and operation order while recapturing
    those rewritten indices. Node installation belongs to the caller.
    """
    assert {name: item.original for name, item in node_map.indexing} == (
        original.indexing_exprs
    )
    replay = _BodyReplay(original, node_map)
    # FX's preserve-meta mode shallow-copies nested custom metadata. Rebuild
    # internal-body metadata rather than retaining mutable source containers;
    # this context restores the caller's mode even when tracing raises.
    with preserve_node_meta(enable=False):
        return _ReindexedLoopBody(replay, node_map, sizevars)
