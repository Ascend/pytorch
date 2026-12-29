"""Execute real captured FX with original and mapped logical coordinates.

This is an IR semantic oracle, not a new LoopBody builder or device emitter.
RNG is checked by primitive identity/seed/counter events, not by a substitute RNG.
"""

import copy
import itertools
import math
import operator
import unittest

import sympy
import torch
from torch._inductor.loop_body import InterpreterShim, LoopBody
from torch._inductor.virtualized import OpsWrapper, V, ops
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from torch_npu._inductor.codegen.codegen_contracts import AnalysisDiagnostic
import test_linear_codegen_axis_analysis as fixtures
from test_linear_codegen_axis_coverage import integer_value


class _ScalarOps:
    def __init__(self, buffers, sort_values=None):
        self.buffers = copy.deepcopy(buffers)
        self.trace = []
        self.acc = {}
        self.deferred = {}
        self.sort_values = sort_values
        self.site = None
        self.row = ()
        self.rindex = 0

    def constant(self, value, dtype):
        return torch.tensor(value).to(dtype).item()

    to_dtype = constant

    def index_expr(self, value, dtype):
        if isinstance(value, sympy.Basic):
            value = integer_value(value, self.values)
        return self.constant(value, dtype)

    value_expr = index_expr

    def load(self, name, index):
        value = self.buffers[name][int(index)]
        self.trace.append(("load", name, int(index), value))
        return value

    load_seed = load

    def store(self, name, index, value, mode=None):
        index = int(index)
        self.trace.append(("store", name, index, value, mode))
        if mode == "atomic_add":
            self.buffers[name][index] += value
        else:
            assert mode is None
            self.buffers[name][index] = value

    def store_reduction(self, name, index, value):
        self.deferred[name, int(index)] = value

    def scan(self, dtypes, combine_fn, values):
        key = self.row, self.site
        self.trace.append(("scan", self.row, self.rindex, values))
        if key in self.acc:
            values = OpsWrapper._unwrap(combine_fn(self.acc[key], values))
        self.acc[key] = values
        return values

    def sort(self, dtypes, values, stable, descending):
        self.trace.append(("sort", self.row, self.rindex, values, stable, descending))
        return self.sort_values[self.row][self.rindex]

    def reduction(self, dtype, src_dtype, kind, value):
        key = self.row, self.site
        self.trace.append(
            ("reduction", kind, self.row, self.rindex, value, dtype, src_dtype)
        )
        previous = self.acc.get(key)
        if kind in ("argmax", "argmin"):
            current = (value, self.rindex)
            if previous is None or (
                (value > previous[0]) if kind == "argmax" else (value < previous[0])
            ):
                previous = current
            self.acc[key] = previous
            return previous[1]
        if kind in ("welford_reduce", "welford_combine"):
            current = (value, 0.0, 1.0) if kind == "welford_reduce" else value
            if previous is None or previous[2] == 0:
                result = current
            elif current[2] == 0:
                result = previous
            else:
                mean, m2, count = previous
                other_mean, other_m2, other_count = current
                total = count + other_count
                delta = other_mean - mean
                result = (
                    mean + delta * other_count / total,
                    m2 + other_m2 + delta * delta * count * other_count / total,
                    total,
                )
            self.acc[key] = result
            return result
        if kind == "sum":
            result = (previous if previous is not None else 0) + value
        elif kind == "prod":
            result = (previous if previous is not None else 1) * value
        else:
            raise NotImplementedError(kind)
        self.acc[key] = result
        return result

    def __getattr__(self, name):
        if name in ("rand", "randn", "randint64", "rand_eager"):

            def random_event(*args):
                token = (name, *args)
                self.trace.append(("rng", token))
                return token

            return random_event
        functions = {
            "add": operator.add,
            "sub": operator.sub,
            "mul": operator.mul,
            "truediv": operator.truediv,
            "lt": operator.lt,
            "le": operator.le,
            "gt": operator.gt,
            "ge": operator.ge,
            "eq": operator.eq,
            "neg": operator.neg,
            "where": lambda cond, a, b: a if cond else b,
        }
        if name not in functions:
            raise AttributeError(name)
        return functions[name]


class _Evaluate(InterpreterShim):
    def __init__(self, body, block, handler, values, mapping):
        graph = body.root_block.graph if block is None else body.subblocks[block].graph
        super().__init__(graph, {})
        self.body, self.block, self.handler, self.values, self.mapping = (
            body,
            block,
            handler,
            values,
            mapping,
        )
        self.positions = {op: i for i, op in enumerate(graph.nodes)}
        self.rewrites = (
            {name: result.rewritten for name, result in mapping.indexing}
            if mapping
            else body.indexing_exprs
        )
        self.bindings = (
            {binding.site: binding for binding in mapping.indirect_bindings}
            if mapping
            else {}
        )

    def evaluate(self, expr):
        return integer_value(sympy.sympify(expr), self.values)

    def argument(self, value, path):
        if isinstance(value, sympy.Basic):
            return self.evaluate(value)
        if isinstance(value, (tuple, list)):
            return tuple(self.argument(v, (*path, i)) for i, v in enumerate(value))
        if isinstance(value, dict):
            return {k: self.argument(v, (*path, k)) for k, v in value.items()}
        return value

    def run_node(self, op):
        self.handler.site = self.block, self.positions[op]
        args, kwargs = self.fetch_args_kwargs_from_env(op)
        return getattr(self, op.op)(
            op.target,
            self.argument(args, ("args",)),
            self.argument(kwargs, ("kwargs",)),
        )

    def call_module(self, target, args, kwargs):
        fn = self.body.submodules[target]
        if getattr(fn, "__func__", None) is LoopBody.get_index:
            return self.evaluate(self.rewrites[args[0]])
        clone = fn.clone
        metadata = clone.keywords
        if clone.func is LoopBody.bind_masked_shim:
            mask, other = args
            self.handler.trace.append(("masked", bool(mask), other))
            if not mask:
                return other
            return _Evaluate(
                self.body, metadata["name"], self.handler, self.values, self.mapping
            ).run(self.handler)
        if clone.func is LoopBody.bind_set_indirect_shim:
            binding = self.bindings.get(self.handler.site)
            size = self.evaluate(
                binding.size.rewritten if binding else metadata["size"]
            )
            check = binding.check if binding else metadata["check"]
            wrap = binding.wrap_neg if binding else metadata["wrap_neg"]
            value = int(args[0])
            original = value
            if wrap and value < 0:
                value += size
            if check and not 0 <= value < size:
                raise IndexError((value, size))
            self.handler.trace.append(("indirect", original, size, check, wrap, value))
            self.values[metadata["var"]] = value
            return None
        if clone.func is LoopBody.bind_scan_shim:
            return self.handler.scan(args[0], metadata["combine_fn"], args[1])
        raise NotImplementedError(target)


def execute(node, buffers, mapping=None, shapes=None, sort_values=None):
    shapes = shapes or {}
    body = node._body
    handler = _ScalarOps(buffers, sort_values)
    sizes = mapping.new_ranges if mapping else node._sizes
    variables = (
        mapping.new_iter_vars + mapping.new_reduce_vars
        if mapping
        else tuple(body.iter_vars) + tuple(body.reduce_vars)
    )
    for point in itertools.product(
        *(range(integer_value(v, shapes)) for v in sizes[0] + sizes[1])
    ):
        values = {**shapes, **dict(zip(variables, point))}
        handler.values = values
        old = (
            tuple(integer_value(v, values) for v in mapping.old_indices)
            if mapping
            else point
        )
        handler.row = old[: len(node._sizes[0])]
        handler.rindex = sum(
            v * math.prod(node._sizes[1][i + 1 :])
            for i, v in enumerate(old[len(node._sizes[0]) :])
        )
        with V.set_ops_handler(handler):
            _Evaluate(body, None, handler, values, mapping).run(handler)
    for (name, index), value in handler.deferred.items():
        handler.store(name, index, value)
    return handler.buffers, handler.trace


class TestCoordinateSemantics(unittest.TestCase):
    node = fixtures.TestCoordinateLinearization.node
    plan = fixtures.TestCoordinateLinearization.plan

    def setUp(self):
        fixtures.TestCoordinateLinearization.setUp(self)
        self.graph.get_dtype = lambda name: (
            torch.int64 if name in ("indices", "seeds") else torch.float32
        )

    def compare(self, node, buffers, **kwargs):
        original = execute(node, buffers, **kwargs)
        plan = self.plan([node])
        self.assertEqual(execute(node, buffers, plan.node_maps[0], **kwargs), original)
        return plan, original[0], original[1]

    def test_nested_masked_indirect_preserves_predicate_fill_and_value_source(self):
        def fn(i, r):
            q = i[0]

            def inner():
                data = ops.load("indices", ModularIndexing(q, 1, 6))
                index = ops.indirect_indexing(data, q + 1, check=True, wrap_neg=True)
                return ops.load("weights", index)

            value = ops.masked(
                ops.lt(
                    ops.index_expr(ModularIndexing(q, 1, 6), torch.int32),
                    ops.constant(3, torch.int32),
                ),
                lambda: ops.masked(
                    ops.ge(
                        ops.index_expr(FloorDiv(q, 6), torch.int32),
                        ops.constant(1, torch.int32),
                    ),
                    inner,
                    13,
                ),
                -7,
            )
            return ops.store("out", q, value)

        node = self.node("masked", (24,), fn=fn)
        buffers = {
            "indices": [-1] * 6,
            "weights": [3 * i + 1 for i in range(24)],
            "out": [0] * 24,
        }
        plan, result, trace = self.compare(node, buffers)
        self.assertEqual(plan.kernel_ranges, ((4, 6), ()))
        self.assertEqual(
            result["out"],
            [
                buffers["weights"][q]
                if q % 6 < 3 and q // 6 >= 1
                else 13
                if q % 6 < 3
                else -7
                for q in range(24)
            ],
        )
        self.assertEqual(sum(event[:2] == ("load", "indices") for event in trace), 9)
        (binding,) = plan.node_maps[0].indirect_bindings
        self.assertTrue(binding.check and binding.wrap_neg)
        self.assertTrue(
            any(
                binding.symbol in item.rewritten.free_symbols
                for _, item in plan.node_maps[0].indexing
            )
        )

    def test_masked_empty_indirect_branch_is_not_executed(self):
        def fn(i, r):
            value = ops.masked(
                ops.constant(False, torch.bool),
                lambda: ops.load(
                    "weights", ops.indirect_indexing(ops.load("indices", i[0]), 0)
                ),
                17,
            )
            return ops.store("out", i[0], value)

        node = self.node("masked_empty", (4,), fn=fn)
        _, result, trace = self.compare(
            node, {"weights": [], "indices": [], "out": [0] * 4}
        )
        self.assertEqual(result["out"], [17] * 4)
        self.assertFalse(any(event[0] == "load" for event in trace))

    def test_opaque_values_and_atomic_collisions_do_not_become_coordinates(self):
        def fn(i, r):
            data = ops.load("indices", ModularIndexing(i[0], 1, 6))
            index = ops.indirect_indexing(data, 6)
            return ops.store("out", index, ops.load("values", i[0]), mode="atomic_add")

        node = self.node("scatter", (12,), fn=fn)
        indices = [2, 2, -1, 0, 2, 5]
        plan, result, _ = self.compare(
            node, {"indices": indices, "values": list(range(12)), "out": [0] * 6}
        )
        expected = torch.zeros(6, dtype=torch.int64).scatter_add_(
            0, torch.tensor([i % 6 for i in indices] * 2), torch.arange(12)
        )
        self.assertEqual(result["out"], expected.tolist())
        opaque = {b.symbol for b in plan.node_maps[0].indirect_bindings}
        self.assertFalse(
            any(
                extent.free_symbols & opaque
                for group in plan.kernel_ranges
                for extent in group
            )
        )

    def test_unchecked_unwrapped_indirect_flags_are_preserved(self):
        def fn(i, r):
            index = ops.indirect_indexing(
                ops.load("indices", ModularIndexing(i[0], 1, 3)),
                20,
                check=False,
                wrap_neg=False,
            )
            return ops.store("out", i[0], ops.load("weights", index + 5))

        node = self.node("unchecked", (6,), fn=fn)
        plan, result, _ = self.compare(
            node, {"indices": [0, 1, 2], "weights": list(range(20)), "out": [0] * 6}
        )
        self.assertEqual(result["out"], [5, 6, 7, 5, 6, 7])
        (binding,) = plan.node_maps[0].indirect_bindings
        self.assertFalse(binding.check or binding.wrap_neg)

    def test_noncommutative_scan_keeps_logical_order(self):
        def combine(a, b):
            return ops.mul(b[0], a[0]), ops.add(ops.mul(b[0], a[1]), b[1])

        def fn(i, r):
            index = 6 * i[0] + 3 * ModularIndexing(r[0], 1, 2) + FloorDiv(r[0], 2)
            scale, bias = ops.scan(
                (torch.float32, torch.float32),
                combine,
                (ops.load("scale", index), ops.load("bias", index)),
            )
            ops.store("out_scale", 6 * i[0] + r[0], scale)
            return ops.store("out_bias", 6 * i[0] + r[0], bias)

        node = self.node("scan", (2,), (6,), fn=fn)
        buffers = {
            "scale": [1, 2, 1, 3, 1, 2] * 2,
            "bias": list(range(1, 13)),
            "out_scale": [0] * 12,
            "out_bias": [0] * 12,
        }
        plan, result, _ = self.compare(node, buffers)
        expected = []
        for row in range(2):
            value = 0
            for r in range(6):
                address = 6 * row + 3 * (r % 2) + r // 2
                value = buffers["scale"][address] * value + buffers["bias"][address]
                expected.append(value)
        self.assertEqual(result["out_bias"], expected)
        self.assertEqual(plan.kernel_ranges[1], (3, 2))

    def test_argreduce_ties_use_logical_indices_not_addresses(self):
        for kind in ("argmax", "argmin"):

            def fn(i, r):
                index = 6 * i[0] + FloorDiv(r[0], 3) + 2 * ModularIndexing(r[0], 1, 3)
                value = ops.reduction(
                    torch.int64, torch.float32, kind, ops.load("input", index)
                )
                return ops.store_reduction("out", i[0], value)

            node = self.node(kind, (2,), (6,), fn=fn)
            values = [0, 9, 1, 2, 9, 3] * 2
            if kind == "argmin":
                values = [-v for v in values]
            plan, result, _ = self.compare(node, {"input": values, "out": [0] * 2})
            self.assertEqual(result["out"], [2, 2])
            self.assertEqual(plan.kernel_ranges[1], (2, 3))

    def test_welford_variants_preserve_count_and_inputs(self):
        for kind in ("welford_reduce", "welford_combine"):

            def fn(i, r):
                index = 6 * i[0] + FloorDiv(r[0], 3) + 2 * ModularIndexing(r[0], 1, 3)
                value = ops.load("input", index)
                if kind == "welford_combine":
                    value = (value, ops.load("m2", index), ops.load("weight", index))
                mean, m2, count = ops.reduction(
                    torch.float32, torch.float32, kind, value
                )
                ops.store_reduction("mean", i[0], mean)
                ops.store_reduction("m2_out", i[0], m2)
                return ops.store_reduction("count", i[0], count)

            node = self.node(kind, (2,), (6,), fn=fn)
            buffers = {
                "input": [1.0, 2.0, 4.0, 5.0, 8.0, 9.0] * 2,
                "m2": [0.0] * 12,
                "weight": [1.0, 2.0, 0.0, 1.0, 3.0, 1.0] * 2,
                "mean": [0.0] * 2,
                "m2_out": [0.0] * 2,
                "count": [0.0] * 2,
            }
            _, result, _ = self.compare(node, buffers)
            samples = (
                buffers["input"][:6]
                if kind == "welford_reduce"
                else [
                    value
                    for value, weight in zip(
                        buffers["input"][:6], buffers["weight"][:6]
                    )
                    for _ in range(int(weight))
                ]
            )
            sample = torch.tensor(samples, dtype=torch.float64)
            self.assertAlmostEqual(result["mean"][0], sample.mean().item())
            self.assertAlmostEqual(
                result["m2_out"][0], sample.var(correction=0).item() * len(samples)
            )
            self.assertEqual(result["count"], [len(samples)] * 2)

    def test_rng_primitive_seed_counter_and_event_count(self):
        for kind in ("rand", "randn", "randint64", "rand_eager"):

            def fn(i, r):
                q = i[0]
                seed = ops.load_seed("seeds", 0)
                offset = ops.index_expr(100 * q + ModularIndexing(q, 1, 6), torch.int32)
                args = (seed, offset)
                if kind == "randint64":
                    args += (-5, 17)
                if kind == "rand_eager":
                    args += (
                        16,
                        ops.index_expr(ModularIndexing(q, 1, 6), torch.int32),
                        4,
                    )
                return ops.store("out", q, getattr(ops, kind)(*args))

            node = self.node(kind, (24,), fn=fn)
            _, result, trace = self.compare(node, {"seeds": [1234], "out": [None] * 24})
            self.assertEqual(len([event for event in trace if event[0] == "rng"]), 24)
            self.assertEqual(
                [value[1:3] for value in result["out"]],
                [(1234, 100 * q + q % 6) for q in range(24)],
            )
            if kind == "rand_eager":
                self.assertEqual(
                    [value[3:] for value in result["out"]],
                    [(16, q % 6, 4) for q in range(24)],
                )

    def test_sort_preserves_stability_and_logical_output_positions(self):
        def fn(i, r):
            address = FloorDiv(r[0], 3) + 2 * ModularIndexing(r[0], 1, 3)
            value, index = ops.sort(
                (torch.float32, torch.int64),
                (ops.load("input", address), ops.index_expr(r[0], torch.int64)),
                True,
                False,
            )
            ops.store("out", r[0], value)
            return ops.store("indices", r[0], index)

        node = self.node("sort", (), (6,), fn=fn)
        values = [4.0, 1.0, 4.0, 2.0, 1.0, 3.0]
        logical = torch.tensor(values)[torch.tensor([0, 2, 4, 1, 3, 5])]
        sorted_values, indices = torch.sort(logical, stable=True)
        table = {(): list(zip(sorted_values.tolist(), indices.tolist()))}
        _, result, _ = self.compare(
            node,
            {"input": values, "out": [0.0] * 6, "indices": [0] * 6},
            sort_values=table,
        )
        self.assertEqual(result["out"], sorted_values.tolist())
        self.assertEqual(result["indices"], indices.tolist())

    def test_inplace_alias_events_keep_their_original_order(self):
        def fn(i, r):
            value = ops.load("input", i[0])
            bias = ops.load("bias", ModularIndexing(i[0], 1, 6))
            return ops.store("alias", i[0], ops.add(value, bias))

        node = self.node("mutation", (12,), fn=fn)
        storage = [0.0] * 12
        _, result, _ = self.compare(
            node,
            {
                "input": storage,
                "alias": storage,
                "bias": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            },
        )
        self.assertEqual(result["input"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 2)

    def test_fixed_width_value_cast_stays_in_the_value_graph(self):
        def fn(i, r):
            value = ops.add(
                ops.value_expr(3 * i[0] + 120, torch.int8),
                ops.index_expr(ModularIndexing(i[0], 1, 6), torch.int32),
            )
            return ops.store("out", i[0], value)

        node = self.node("cast", (24,), fn=fn)
        _, result, _ = self.compare(node, {"out": [0] * 24})
        self.assertEqual(
            result["out"],
            [
                torch.tensor(3 * q + 120).to(torch.int8).item() + q % 6
                for q in range(24)
            ],
        )

    def test_metadata_symbols_are_not_captured_by_new_axis_names(self):
        bound = sympy.Symbol("_npu_coord_s0", integer=True, positive=True)

        def fn(i, r):
            index = ops.indirect_indexing(
                ops.load("indices", ModularIndexing(i[0], 1, 6)), bound
            )
            return ops.store("out", i[0], ops.load("weights", index))

        node = self.node("names", (12,), fn=fn)
        plan, _, _ = self.compare(
            node,
            {"indices": [0] * 6, "weights": [8], "out": [0] * 12},
            shapes={bound: 1},
        )
        self.assertFalse(
            any(str(v) == str(bound) for v in plan.node_maps[0].new_iter_vars)
        )

    def test_raw_fx_names_do_not_define_semantics_and_analysis_is_read_only(self):
        def fn(i, r):
            return ops.masked(
                ops.lt(ops.index_expr(i[0], torch.int32), ops.constant(2, torch.int32)),
                lambda: ops.load("input", i[0]),
                0,
            )

        node = self.node("readonly", (4,), fn=fn)
        body = node._body
        for op in body.root_block.graph.nodes:
            if op.op == "call_module" and hasattr(body.submodules[op.target], "clone"):
                op.name = "unrelated_name"
        before = (
            str(body.root_block.graph),
            {k: str(b.graph) for k, b in body.subblocks.items()},
            dict(body.indexing_exprs),
            dict(body.op_counts),
            dict(body.indirect_var_ranges),
            dict(body.submodules),
        )
        self.plan([node])
        self.assertEqual(
            before,
            (
                str(body.root_block.graph),
                {k: str(b.graph) for k, b in body.subblocks.items()},
                dict(body.indexing_exprs),
                dict(body.op_counts),
                dict(body.indirect_var_ranges),
                dict(body.submodules),
            ),
        )
        self.assertIsNone(body.indexing)

    def test_unknown_shim_is_not_approved_by_its_name(self):
        node = self.node(
            "unknown",
            (4,),
            fn=lambda i, r: ops.masked(
                ops.constant(True, torch.bool), lambda: ops.load("input", i[0]), 0
            ),
        )
        target = next(
            op.target
            for op in node._body.root_block.graph.nodes
            if op.op == "call_module"
            and hasattr(node._body.submodules[op.target], "clone")
        )
        node._body.submodules[target] = lambda *args: None
        result = self.analyzer.build_best_plan([node])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertIn("unknown submodule", result.reason)

    def test_reduction_store_must_have_a_spatial_completion_address(self):
        def fn(i, r):
            value = ops.reduction(
                torch.float32, torch.float32, "sum", ops.load("input", r[0])
            )
            return ops.store_reduction("out", r[0], value)

        result = self.analyzer.build_best_plan([self.node("bad_store", (2,), (3,), fn=fn)])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertEqual(result.stage, "P2")

    def test_runtime_radix_is_retained_and_never_promoted_to_a_loop_axis(self):
        def fn(i, r):
            indirect = ops.indirect_indexing(
                ops.load("indices", ModularIndexing(i[0], 1, 3)), 4
            )
            return ops.store(
                "out", i[0], ops.load("weights", FloorDiv(i[0], indirect + 1))
            )

        node = self.node("runtime_divisor", (12,), fn=fn)
        plan, result, _ = self.compare(
            node, {"indices": [0, 1, 2], "weights": list(range(12)), "out": [0] * 12}
        )
        self.assertEqual(result["out"], [q // (q % 3 + 1) for q in range(12)])
        opaque = {binding.symbol for binding in plan.node_maps[0].indirect_bindings}
        self.assertFalse(
            any(
                extent.free_symbols & opaque
                for group in plan.kernel_ranges
                for extent in group
            )
        )
        self.assertTrue(any(item.stage == "P4" for item in plan.diagnostics))

    def test_literal_indirect_source_is_preserved(self):
        def fn(i, r):
            index = ops.indirect_indexing(2, 4)
            value = ops.add(
                ops.load("weights", index),
                ops.load("bias", ModularIndexing(i[0], 1, 2)),
            )
            return ops.store("out", i[0], value)

        plan, result, _ = self.compare(
            self.node("literal", (8,), fn=fn),
            {"weights": [4, 5, 6, 7], "bias": [1, 2], "out": [0] * 8},
        )
        self.assertEqual(result["out"], [7, 8] * 4)
        self.assertEqual(len(plan.node_maps[0].indirect_bindings), 1)

    def test_masked_collective_needs_its_completion_proof(self):
        def fn(i, r):
            return ops.masked(
                ops.lt(ops.index_expr(r[0], torch.int32), ops.constant(2, torch.int32)),
                lambda: ops.reduction(
                    torch.float32, torch.float32, "sum", ops.load("input", r[0])
                ),
                0,
            )

        result = self.analyzer.build_best_plan(
            [self.node("masked_collective", (2,), (4,), fn=fn)]
        )
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertIn("completion proof", result.reason)

    def test_equal_total_volume_does_not_license_mixing_space_and_reduction(self):
        node = self.node("cross_role", (2,), (3,))

        other = self.node("other", (3,), (2,))
        result = self.analyzer.build_best_plan([node, other])
        self.assertIsInstance(result, AnalysisDiagnostic)
        self.assertEqual(result.status, "DISPROVEN")


if __name__ == "__main__":
    unittest.main()
