# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Direct tests for the flat-reduction layout proof.

``NPUTritonKernel._npu_flat_reduction_layout_proven`` is the admission
predicate for the explicit multi-kernel persistent candidate: a wrong "proven"
answer lets a persistent kernel into the MultiKernel pair whose physical tile
order was never established. The gate tests elsewhere replace the whole
predicate with a stub, so they cover how its return value is used but never run
its body.

These tests exercise the body itself against structured fakes. They need no
NPU and no compilation: the predicate is a static method over scheduler/IR
facts, so every rejection branch is reachable from a hand-built node. The
dependency objects are the real ``MemoryDep`` / ``StarDep`` / ``WeakDep``
classes because the predicate dispatches on their types.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import sympy

X0 = sympy.Symbol("x0")
R0 = sympy.Symbol("r0")
R1 = sympy.Symbol("r1")
TMP0 = sympy.Symbol("tmp0")
S0 = sympy.Symbol("s0")

# 8 iteration elements x a (4, 32) reduction decomposition flattened to 128.
X_SIZES = (8,)
R_SIZES = (4, 32)
RNUMEL = 128
FLAT_INDEX = 128 * X0 + 32 * R0 + R1
ALL_VARS = (X0, R0, R1)
DEP_RANGES = (sympy.Integer(8), sympy.Integer(4), sympy.Integer(32))

LAYOUTS = {
    "in": SimpleNamespace(size=[8, 4, 32], stride=[128, 32, 1], offset=0),
    "out": SimpleNamespace(size=[8], stride=[1], offset=0),
}


def _predicate():
    from torch_npu._inductor.triton_experimental.codegen.triton import (
        NPUTritonKernel,
    )

    return NPUTritonKernel._npu_flat_reduction_layout_proven


def _memory_dep(name, index=FLAT_INDEX, var_names=ALL_VARS):
    from torch._inductor.dependencies import MemoryDep

    return MemoryDep(name, index, tuple(var_names), DEP_RANGES[: len(var_names)])


def _default_rw():
    return SimpleNamespace(
        reads=(_memory_dep("in"),),
        writes=(_memory_dep("out", index=X0, var_names=(X0,)),),
    )


def _node(x_sizes=X_SIZES, r_sizes=R_SIZES, logical=None, exprs="default", rw=None):
    iter_vars = list(ALL_VARS[: len(x_sizes)])
    reduce_vars = [R0, R1][: len(r_sizes)]
    var_ranges = dict(zip(iter_vars, x_sizes))
    var_ranges.update(zip(reduce_vars, r_sizes))
    if exprs == "default":
        # Mixed-radix flattening of the (4, 32) reduction: outer stride 32
        # exceeds the full inner span 31, so the two loops tile one r0_index.
        exprs = {"index0": 32 * reduce_vars[0] + reduce_vars[-1]} if len(
            r_sizes
        ) > 1 else {"index0": reduce_vars[0]}
        exprs = {"index0": 128 * X0 + exprs["index0"]}
    body = SimpleNamespace(
        sizes=(list(x_sizes), list(r_sizes)),
        iter_vars=iter_vars,
        reduce_vars=reduce_vars,
        var_ranges=var_ranges,
        indexing_exprs=exprs,
    )
    logical_sizes = list(logical if logical is not None else r_sizes)
    return SimpleNamespace(
        _body=body,
        get_ranges=lambda _x=list(x_sizes), _r=list(r_sizes): (_x, _r),
        node=SimpleNamespace(
            data=SimpleNamespace(get_reduction_size=lambda _l=logical_sizes: _l)
        ),
        read_writes=rw if rw is not None else _default_rw(),
    )


def _fake_v(layouts=None, missing=()):
    table = LAYOUTS if layouts is None else layouts

    def get_buffer(name):
        if name in missing or name not in table:
            raise RuntimeError(f"Failed to find buffer matching name {name}")
        return SimpleNamespace(layout=table[name])

    from torch._inductor.sizevars import SizeVarAllocator

    return SimpleNamespace(
        graph=SimpleNamespace(sizevars=SizeVarAllocator(), get_buffer=get_buffer)
    )


def _prove(nodes=None, rnumel=RNUMEL, numel=8, layouts=None, missing=(), pointwise=()):
    from torch._inductor.codegen import simd
    from torch_npu._inductor.triton_experimental.codegen import triton as te_triton

    nodes = [_node()] if nodes is None else nodes
    features = SimpleNamespace(numel=numel, scheduler_nodes=lambda: [*nodes, *pointwise])
    virtualized = _fake_v(layouts, missing)
    with mock.patch.object(te_triton, "V", virtualized), mock.patch.object(simd, "V", virtualized):
        return _predicate()(nodes, rnumel, features)


def _pointwise_node(sizes, expr):
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.loop_body import LoopBody

    variables = list(ALL_VARS[:len(sizes)])
    body = SimpleNamespace(
        sizes=(list(sizes), []),
        iter_vars=variables,
        reduce_vars=[],
        var_ranges=dict(zip(variables, sizes)),
        indexing_exprs={"index0": expr},
    )
    body.indexing_from_args = lambda indices: LoopBody.indexing_from_args(body, indices)
    dep = MemoryDep("in", expr, tuple(variables), tuple(map(sympy.Integer, sizes)))
    rw = SimpleNamespace(reads=(dep,), writes=())
    return SimpleNamespace(_body=body, get_ranges=lambda: (sizes, ()), read_writes=rw)


class TestFlatReductionLayoutProof(unittest.TestCase):
    def test_flat_two_axis_reduction_is_proven(self):
        self.assertEqual(
            _prove(),
            {
                "rnumel": 128,
                "r_sizes": (4, 32),
                "x_sizes": (8,),
                "node_count": 1,
                "access_count": 1,
                "layout_count": 2,
            },
        )

    def test_symbolic_rnumel_rejected(self):
        self.assertIsNone(_prove(rnumel=S0))

    def test_symbolic_iteration_numel_rejected(self):
        self.assertIsNone(_prove(numel=S0))

    def test_reduction_sizes_not_partitioning_rnumel_rejected(self):
        # 4 * 16 != 128: the scheduler decomposition contradicts rnumel. The IR
        # logical size is pinned to the valid (4, 32) so that the scheduler
        # ranges are the only mutated fact and the rejection cannot come from
        # the separate logical-size cross-check.
        self.assertIsNone(
            _prove(nodes=[_node(r_sizes=(4, 16), logical=(4, 32))])
        )

    def test_logical_ir_sizes_not_partitioning_rnumel_rejected(self):
        # The IR reduction size is cross-checked against rnumel independently
        # of the scheduler ranges: 2 * 32 != 128.
        self.assertIsNone(_prove(nodes=[_node(logical=(2, 32))]))

    def test_empty_indexing_exprs_rejected(self):
        self.assertIsNone(_prove(nodes=[_node(exprs={})]))

    def test_non_affine_reduction_index_rejected(self):
        # Product of two reduction vars: no per-var constant stride exists.
        self.assertIsNone(
            _prove(nodes=[_node(exprs={"index0": R0 * R1})])
        )

    def test_overlapping_reduction_strides_rejected(self):
        # Outer stride 16 does not clear the inner span (32 - 1) * 1 = 31, so
        # flattening would revisit physical elements out of order.
        self.assertIsNone(
            _prove(nodes=[_node(exprs={"index0": 16 * R0 + R1})])
        )

    def test_reduction_stride_inner_span_boundary(self):
        for outer_stride, expected in ((31, False), (32, True), (64, True)):
            with self.subTest(outer_stride=outer_stride):
                row_stride = 4 * outer_stride
                index = row_stride * X0 + outer_stride * R0 + R1
                layouts = dict(LAYOUTS)
                layouts["in"] = SimpleNamespace(
                    size=[8, 4, 32], stride=[row_stride, outer_stride, 1], offset=0
                )
                rw = SimpleNamespace(
                    reads=(_memory_dep("in", index=index),),
                    writes=(_memory_dep("out", index=X0, var_names=(X0,)),),
                )
                fact = _prove(nodes=[_node(exprs={"index0": index}, rw=rw)], layouts=layouts)
                self.assertEqual(fact is not None, expected)

    def test_fused_pointwise_uses_actual_reduction_mapping(self):
        cases = (
            ((1,), sympy.S.Zero, True),
            ((8,), X0, True),
            ((1024,), X0, True),
            ((8, 4, 32), FLAT_INDEX, True),
            ((8, 4, 32), 128 * X0 + R0 + 4 * R1, False),
            ((8, 4, 32), FLAT_INDEX + TMP0, False),
        )
        for sizes, expr, expected in cases:
            with self.subTest(sizes=sizes, expr=expr):
                fact = _prove(pointwise=(_pointwise_node(sizes, expr),))
                self.assertEqual(fact is not None, expected)

    def test_fused_pointwise_unresolved_buffer_rejected(self):
        node = _pointwise_node((8, 4, 32), FLAT_INDEX)
        node.read_writes = SimpleNamespace(
            reads=(_memory_dep("unknown", FLAT_INDEX),), writes=()
        )
        self.assertIsNone(_prove(pointwise=(node,)))

    def test_index_symbol_outside_validated_set_rejected(self):
        self.assertIsNone(
            _prove(nodes=[_node(exprs={"index0": FLAT_INDEX + S0})])
        )

    def test_mixed_decomposition_across_fused_nodes_rejected(self):
        # Both nodes are individually provable; their physical decompositions
        # disagree, so the fused tile order is ambiguous.
        second = _node(r_sizes=(8, 16), exprs={"index0": 128 * X0 + 16 * R0 + R1})
        self.assertIsNone(_prove(nodes=[_node(), second]))

    def test_indirect_dep_index_rejected(self):
        rw = SimpleNamespace(
            reads=(_memory_dep("in", index=FLAT_INDEX + TMP0),),
            writes=(_memory_dep("out", index=X0, var_names=(X0,)),),
        )
        self.assertIsNone(_prove(nodes=[_node(rw=rw)]))

    def test_non_static_layout_offset_rejected(self):
        layouts = dict(LAYOUTS)
        layouts["in"] = SimpleNamespace(size=[8, 4, 32], stride=[128, 32, 1], offset=S0)
        self.assertIsNone(_prove(layouts=layouts))

    def test_symbolic_layout_stride_rejected(self):
        layouts = dict(LAYOUTS)
        layouts["in"] = SimpleNamespace(size=[8, 4, 32], stride=[S0, 32, 1], offset=0)
        self.assertIsNone(_prove(layouts=layouts))

    def test_unresolvable_buffer_rejected(self):
        self.assertIsNone(_prove(missing=("in",)))


class TestFlatReductionLayoutProofDependencyKinds(unittest.TestCase):
    """Pin the documented treatment of the non-MemoryDep dependency kinds.

    These kinds carry no layout fact and are skipped rather than checked. The
    docstring of the predicate argues why that is sound; these tests fix the
    behaviour so the argument and the code cannot drift apart silently.
    """

    def test_star_dep_alongside_a_memory_dep_is_skipped(self):
        from torch._inductor.dependencies import StarDep

        rw = SimpleNamespace(
            reads=(StarDep("mutated"),),
            writes=(_memory_dep("out", index=X0, var_names=(X0,)),),
        )
        fact = _prove(nodes=[_node(rw=rw)])
        self.assertIsNotNone(fact)
        self.assertEqual(fact["layout_count"], 1)

    def test_weak_dep_alongside_a_memory_dep_is_skipped(self):
        from torch._inductor.dependencies import WeakDep

        rw = SimpleNamespace(
            reads=(WeakDep("ordering", "mutating_buf"),),
            writes=(_memory_dep("out", index=X0, var_names=(X0,)),),
        )
        fact = _prove(nodes=[_node(rw=rw)])
        self.assertIsNotNone(fact)
        self.assertEqual(fact["layout_count"], 1)

    def test_only_opaque_deps_leaves_no_layout_fact_and_is_rejected(self):
        from torch._inductor.dependencies import StarDep

        rw = SimpleNamespace(reads=(StarDep("a"),), writes=(StarDep("b"),))
        self.assertIsNone(_prove(nodes=[_node(rw=rw)]))


if __name__ == "__main__":
    unittest.main()
