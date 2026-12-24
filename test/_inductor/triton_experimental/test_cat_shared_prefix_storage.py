# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the prefix-chain shared storage of channel cats.

``shared_input_cat_fusion`` (default off) turns a *strictly increasing
prefix chain* of channel cats -- cat([x, f1]), cat([x, f1, f2]), ... -- into
one shared buffer B sized for the chain tail: the head allocates B, every
member copies only its newly appearing inputs into their channel slice of
B, intermediate members return zero-copy prefix views, and the tail returns
contiguous B.  Sparse sharing and every guard miss keep the aclnn fallback.

The planning/lowering tests below run without a device: the planner is a
pure function over the fx graph (driven with duck-typed ``meta['val']``
fakes), and the lowering orchestration runs against stubbed ``V``/``ir``.
The codegen/correctness tests at the bottom need a real NPU.
"""

import os
import re
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch  # noqa: E402
import torch._inductor.lowering  # noqa: E402
from torch._inductor.utils import fresh_cache, run_and_get_code  # noqa: E402
from torch.testing._internal.common_utils import TestCase, run_tests  # noqa: E402

import torch_npu  # noqa: F401,E402
import torch_npu._inductor  # noqa: F401,E402
from torch_npu._inductor.triton_experimental import config as ncfg  # noqa: E402
from torch_npu._inductor.triton_experimental import lowering as npu_lowering  # noqa: E402

aten = torch.ops.aten

EXPERIMENTAL_MARKER = (
    "from torch_npu._inductor.triton_experimental import npu_triton_heuristics"
)
NATIVE_CAT_CALL = re.compile(r"torch\.ops\.aten\.cat\.default\(")
NPU_ALLOC = re.compile(r"empty_strided_npu\(\((\d+), (\d+), (\d+), (\d+)\)")


class _FakeVal:
    """Duck-typed ``meta['val']``: FP16 NPU 4-D NCHW by default."""

    def __init__(
        self,
        shape,
        *,
        device="npu",
        dtype=torch.float16,
        contiguous=True,
        storage=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.device = SimpleNamespace(type=device)
        self.dtype = dtype
        self._contiguous = contiguous
        self._storage = storage

    def is_contiguous(self, memory_format=None):
        if memory_format is torch.contiguous_format:
            return self._contiguous
        return not self._contiguous

    def untyped_storage(self):
        if self._storage is None:
            raise RuntimeError("no fake storage")
        return self._storage


class _FakeStorage:
    def __init__(self, cdata):
        self._cdata = cdata


def _fallback_lowering(*args, **kwargs):
    return None


_FALLBACK = _fallback_lowering
_FALLBACK._is_fallback_handler = True  # type: ignore[attr-defined]


def _plain_lowering(*args, **kwargs):
    return None


def _fake_lowerings():
    """Minimal lowering registry: relu/mul/view lowered, convolution extern."""
    return {
        aten.relu.default: _plain_lowering,
        aten.mul.Tensor: _plain_lowering,
        aten.view.default: _plain_lowering,
        aten.convolution.default: _FALLBACK,
    }


def _add_node(graph, nodes, name, op, target, args=(), val=None):
    node = graph.create_node(op, target, args, {})
    if val is not None:
        node.meta["val"] = val
    nodes[name] = node
    return node


def _val(channels, storage_id):
    return _FakeVal((2, channels, 4, 4), storage=_FakeStorage(storage_id))


def _reoutput(graph, nodes, names, erase=()):
    """Swap the graph's outputs (and drop unneeded consumers) in place."""
    out = next(n for n in graph.nodes if n.op == "output")
    graph.erase_node(out)
    for name in erase:
        graph.erase_node(nodes[name])
    graph.output(tuple(nodes[name] for name in names))


def _drop_output(graph):
    """Erase the output node so new nodes can be appended before it."""
    out = next(n for n in graph.nodes if n.op == "output")
    graph.erase_node(out)


def _chain_graph(dim=1, tensors=list, storage_base=100):
    """cat([x0,f1]); cat([x0,f1,f2]); cat([x0,f1,f2,f3]) with relu consumers.

    Returns (graph, {name: node}).  The tail cat is the graph's final output;
    intermediates feed ``aten.relu`` (a lowered, view-safe consumer).
    """
    graph = torch.fx.Graph()
    nodes = {}
    _add_node(graph, nodes, "x0", "placeholder", "x0", val=_val(8, storage_base))
    _add_node(graph, nodes, "f1", "placeholder", "f1", val=_val(8, storage_base + 1))
    _add_node(graph, nodes, "f2", "placeholder", "f2", val=_val(8, storage_base + 2))
    _add_node(graph, nodes, "f3", "placeholder", "f3", val=_val(8, storage_base + 3))
    _add_node(
        graph,
        nodes,
        "c1",
        "call_function",
        aten.cat.default,
        (tensors([nodes["x0"], nodes["f1"]]), dim),
        val=_val(16, storage_base + 10),
    )
    _add_node(
        graph,
        nodes,
        "c2",
        "call_function",
        aten.cat.default,
        (tensors([nodes["x0"], nodes["f1"], nodes["f2"]]), dim),
        val=_val(24, storage_base + 11),
    )
    _add_node(
        graph,
        nodes,
        "c3",
        "call_function",
        aten.cat.default,
        (tensors([nodes["x0"], nodes["f1"], nodes["f2"], nodes["f3"]]), dim),
        val=_val(32, storage_base + 12),
    )
    _add_node(
        graph,
        nodes,
        "r1",
        "call_function",
        aten.relu.default,
        (nodes["c1"],),
        val=_val(16, storage_base + 20),
    )
    _add_node(
        graph,
        nodes,
        "r2",
        "call_function",
        aten.relu.default,
        (nodes["c2"],),
        val=_val(24, storage_base + 21),
    )
    graph.output((nodes["r1"], nodes["r2"], nodes["c3"]))
    return graph, nodes


def _plan_of(graph):
    with mock.patch.object(npu_lowering, "lowerings", _fake_lowerings()):
        return npu_lowering._npu_cat_build_prefix_chain_plan(graph)


def _single_chain(plan):
    chains = {entry[0] for entry in plan.values()}
    assert len(chains) == 1, f"expected one chain, got {len(chains)}"
    return next(iter(chains))


class TestCatPrefixChainPlanning(TestCase):
    def test_switch_defaults_off(self):
        self.assertFalse(ncfg.shared_input_cat_fusion)

    def test_dense_chain_planned(self):
        graph, nodes = _chain_graph()
        plan = _plan_of(graph)
        self.assertEqual(set(plan), {nodes["c1"], nodes["c2"], nodes["c3"]})
        chain = _single_chain(plan)
        self.assertEqual([plan[n][1] for n in chain.nodes], [0, 1, 2])
        self.assertEqual(chain.input_counts, [2, 3, 4])
        self.assertEqual(chain.offsets, [(0, 8), (8, 16), (16, 24), (24, 32)])
        self.assertEqual(chain.final_size, (2, 32, 4, 4))

    def test_dim_minus3_normalized(self):
        graph, _ = _chain_graph(dim=-3)
        self.assertEqual(len(_plan_of(graph)), 3)

    def test_other_dims_rejected(self):
        for dim in (0, 2, -1, -4):
            with self.subTest(dim=dim):
                graph, _ = _chain_graph(dim=dim)
                self.assertEqual(_plan_of(graph), {})

    def test_tuple_inputs_accepted(self):
        graph, _ = _chain_graph(tensors=tuple)
        self.assertEqual(len(_plan_of(graph)), 3)

    def test_sparse_single_input_overlap_keeps_fallback(self):
        # cat([s, a]) and cat([s, b]) share one input but no prefix relation.
        graph = torch.fx.Graph()
        nodes = {}
        _add_node(graph, nodes, "s", "placeholder", "s", val=_val(8, 300))
        _add_node(graph, nodes, "a", "placeholder", "a", val=_val(8, 301))
        _add_node(graph, nodes, "b", "placeholder", "b", val=_val(8, 302))
        _add_node(
            graph,
            nodes,
            "ca",
            "call_function",
            aten.cat.default,
            ([nodes["s"], nodes["a"]], 1),
            val=_val(16, 310),
        )
        _add_node(
            graph,
            nodes,
            "cb",
            "call_function",
            aten.cat.default,
            ([nodes["s"], nodes["b"]], 1),
            val=_val(16, 311),
        )
        _add_node(
            graph, nodes, "ra", "call_function", aten.relu.default,
            (nodes["ca"],), val=_val(16, 320),
        )
        _add_node(
            graph, nodes, "rb", "call_function", aten.relu.default,
            (nodes["cb"],), val=_val(16, 321),
        )
        graph.output((nodes["ra"], nodes["rb"]))
        self.assertEqual(_plan_of(graph), {})

    def test_reverse_order_keeps_fallback(self):
        # The longer cat comes first: no strictly increasing chain exists.
        graph = torch.fx.Graph()
        nodes = {}
        _add_node(graph, nodes, "x0", "placeholder", "x0", val=_val(8, 400))
        _add_node(graph, nodes, "f1", "placeholder", "f1", val=_val(8, 401))
        _add_node(graph, nodes, "f2", "placeholder", "f2", val=_val(8, 402))
        _add_node(
            graph,
            nodes,
            "cbig",
            "call_function",
            aten.cat.default,
            ([nodes["x0"], nodes["f1"], nodes["f2"]], 1),
            val=_val(24, 410),
        )
        _add_node(
            graph,
            nodes,
            "csmall",
            "call_function",
            aten.cat.default,
            ([nodes["x0"], nodes["f1"]], 1),
            val=_val(16, 411),
        )
        _add_node(
            graph, nodes, "rb", "call_function", aten.relu.default,
            (nodes["cbig"],), val=_val(24, 420),
        )
        _add_node(
            graph, nodes, "rs", "call_function", aten.relu.default,
            (nodes["csmall"],), val=_val(16, 421),
        )
        graph.output((nodes["rb"], nodes["rs"]))
        self.assertEqual(_plan_of(graph), {})

    def test_intermediate_as_graph_output_drops_chain(self):
        graph, nodes = _chain_graph()
        _reoutput(graph, nodes, ("c2", "r2", "c3"), erase=("r1",))
        self.assertEqual(_plan_of(graph), {})

    def test_head_as_graph_output_drops_chain(self):
        graph, nodes = _chain_graph()
        _reoutput(graph, nodes, ("c1", "r2", "c3"), erase=("r1",))
        self.assertEqual(_plan_of(graph), {})

    def test_tail_as_graph_output_keeps_chain(self):
        graph, _ = _chain_graph()
        self.assertEqual(len(_plan_of(graph)), 3)

    def test_extern_consumer_drops_chain(self):
        graph, nodes = _chain_graph()
        nodes["r1"].target = aten.convolution.default
        self.assertEqual(_plan_of(graph), {})

    def test_view_consumer_is_transparent(self):
        for final_target, expected in (
            (aten.relu.default, 3),
            (aten.convolution.default, 0),
        ):
            with self.subTest(final_target=final_target):
                graph, nodes = _chain_graph()
                _drop_output(graph)
                graph.erase_node(nodes["r1"])
                view = graph.create_node(
                    "call_function", aten.view.default, (nodes["c1"], [384]), {}
                )
                view.meta["val"] = _FakeVal((384,), storage=None)
                final = graph.create_node("call_function", final_target, (view,), {})
                graph.output((final, nodes["r2"], nodes["c3"]))
                self.assertEqual(len(_plan_of(graph)), expected)

    def test_inplace_mutation_drops_chain(self):
        graph, nodes = _chain_graph()
        _drop_output(graph)
        graph.create_node("call_function", aten.silu_.default, (nodes["x0"],), {})
        graph.output((nodes["r1"], nodes["r2"], nodes["c3"]))
        self.assertEqual(_plan_of(graph), {})

    def test_aliased_mutation_through_view_drops_chain(self):
        graph, nodes = _chain_graph()
        _drop_output(graph)
        view = graph.create_node(
            "call_function", aten.view.default, (nodes["x0"], [128]), {}
        )
        # Shares x0's fake storage, so the in-place write aliases the input.
        view.meta["val"] = _FakeVal(
            (128,), storage=nodes["x0"].meta["val"].untyped_storage()
        )
        graph.create_node("call_function", aten.silu_.default, (view,), {})
        graph.output((nodes["r1"], nodes["r2"], nodes["c3"]))
        self.assertEqual(_plan_of(graph), {})

    def test_unrelated_mutation_keeps_chain(self):
        graph, nodes = _chain_graph()
        _drop_output(graph)
        other = graph.create_node("placeholder", "other", (), {})
        other.meta["val"] = _val(8, 900)
        graph.create_node("call_function", aten.silu_.default, (other,), {})
        graph.output((nodes["r1"], nodes["r2"], nodes["c3"]))
        self.assertEqual(len(_plan_of(graph)), 3)

    def test_skip_lowering_member_is_bypassed(self):
        # c2 is skipped: c1's inputs stay a prefix of c3's, so c1/c3 still
        # chain and c2 alone keeps its regular route.
        graph, nodes = _chain_graph()
        nodes["c2"].meta["skip_lowering"] = True
        plan = _plan_of(graph)
        self.assertEqual(set(plan), {nodes["c1"], nodes["c3"]})

    def test_admission_rejects(self):
        cases = {
            "fp32": _FakeVal((2, 8, 4, 4), dtype=torch.float32),
            "cpu": _FakeVal((2, 8, 4, 4), device="cpu"),
            "non_contiguous": _FakeVal((2, 8, 4, 4), contiguous=False),
            "rank3": _FakeVal((8, 4, 4)),
            "dynamic": _FakeVal((2, 8, "s0", 4)),
            "zero_dim": _FakeVal((2, 0, 4, 4)),
        }
        for name, bad in cases.items():
            with self.subTest(case=name):
                _, nodes = _chain_graph()
                nodes["x0"].meta["val"] = bad
                self.assertIsNone(
                    npu_lowering._npu_cat_chain_candidate(nodes["c1"])
                )
        _, nodes = _chain_graph()
        nodes["c1"].meta["skip_lowering"] = True
        self.assertIsNone(npu_lowering._npu_cat_chain_candidate(nodes["c1"]))

    def test_single_or_non_node_inputs_rejected(self):
        _, nodes = _chain_graph()
        nodes["c1"].args = ([nodes["x0"]], 1)
        self.assertIsNone(npu_lowering._npu_cat_chain_candidate(nodes["c1"]))
        nodes["c1"].args = ([nodes["x0"], "constant"], 1)
        self.assertIsNone(npu_lowering._npu_cat_chain_candidate(nodes["c1"]))

    def test_dim_from_args_or_kwargs(self):
        _, nodes = _chain_graph()
        nodes["c1"].args = ([nodes["x0"], nodes["f1"]],)
        nodes["c1"].kwargs = {"dim": 1}
        self.assertIsNotNone(npu_lowering._npu_cat_chain_candidate(nodes["c1"]))

    def test_two_blocks_form_independent_chains(self):
        graph = torch.fx.Graph()
        nodes = {}
        for block in range(2):
            base = 500 + block * 10
            for feat in ("x0", "f1", "f2"):
                _add_node(
                    graph,
                    nodes,
                    f"{feat}_{block}",
                    "placeholder",
                    f"{feat}_{block}",
                    val=_val(8, base + ("x0", "f1", "f2").index(feat)),
                )
            _add_node(
                graph,
                nodes,
                f"c1_{block}",
                "call_function",
                aten.cat.default,
                ([nodes[f"x0_{block}"], nodes[f"f1_{block}"]], 1),
                val=_val(16, base + 5),
            )
            _add_node(
                graph,
                nodes,
                f"c2_{block}",
                "call_function",
                aten.cat.default,
                (
                    [nodes[f"x0_{block}"], nodes[f"f1_{block}"], nodes[f"f2_{block}"]],
                    1,
                ),
                val=_val(24, base + 6),
            )
            _add_node(
                graph,
                nodes,
                f"r_{block}",
                "call_function",
                aten.relu.default,
                (nodes[f"c1_{block}"],),
                val=_val(16, base + 7),
            )
        graph.output(
            (nodes["r_0"], nodes["c2_0"], nodes["r_1"], nodes["c2_1"])
        )
        plan = _plan_of(graph)
        self.assertEqual(len(plan), 4)
        self.assertEqual(len({entry[0] for entry in plan.values()}), 2)

    def test_plan_runs_once_per_graph_and_is_cached(self):
        graph, nodes = _chain_graph()
        fake_graph_obj = SimpleNamespace(is_inference=True)
        fake_graph_obj.register_buffer = mock.Mock(side_effect=["buf1"])
        with (
            mock.patch.object(
                npu_lowering,
                "V",
                SimpleNamespace(graph=fake_graph_obj, current_node=nodes["c1"]),
            ),
            mock.patch.object(npu_lowering, "lowerings", _fake_lowerings()),
        ):
            first = npu_lowering._npu_cat_prefix_chain_plan()
            second = npu_lowering._npu_cat_prefix_chain_plan()
        self.assertIs(first, second)
        self.assertEqual(len(first), 3)
        cached = fake_graph_obj._npu_cat_prefix_chain_plan
        self.assertIs(cached[0], graph)
        self.assertIs(cached[1], first)

    def test_training_graph_yields_empty_plan(self):
        _, nodes = _chain_graph()
        fake_graph_obj = SimpleNamespace(is_inference=False)
        with mock.patch.object(
            npu_lowering,
            "V",
            SimpleNamespace(graph=fake_graph_obj, current_node=nodes["c1"]),
        ):
            self.assertEqual(npu_lowering._npu_cat_prefix_chain_plan(), {})

    def test_non_fx_current_node_yields_empty_plan(self):
        fake_graph_obj = SimpleNamespace(is_inference=True)
        with mock.patch.object(
            npu_lowering,
            "V",
            SimpleNamespace(graph=fake_graph_obj, current_node=object()),
        ):
            self.assertEqual(npu_lowering._npu_cat_prefix_chain_plan(), {})


def _stub_chain_ir(events):
    """Record shared-buffer allocations, views and slice writes."""

    class TensorBox:
        def __init__(self, data):
            self.data = data

    def empty_strided(size, stride, *, dtype, device):
        events.append(("alloc", tuple(size)))
        return TensorBox(object())

    def slice_(buffer, dim, start, end, step, clamp):
        events.append(("view", dim, start, end, clamp))
        return TensorBox(SimpleNamespace(storage=buffer.data, start=start, end=end))

    def copy_(dst, src):
        events.append(("copy", dst.data.start, dst.data.end))

    return mock.patch.multiple(
        npu_lowering,
        ir=SimpleNamespace(TensorBox=TensorBox),
        _npu_cat_empty_strided=empty_strided,
        _npu_cat_slice_=slice_,
        _npu_cat_copy_=copy_,
    )


class _FakeIRInput:
    def __init__(self, name):
        self.name = name

    def get_device(self):
        return "npu"

    def get_dtype(self):
        return "fp16"


def _lower_chain(nodes, dims=None, mutate=None):
    """Drive _npu_cat_prefix_chain_lower over the chain, recording events."""
    events = []
    fake_graph_obj = SimpleNamespace(is_inference=True)
    inputs = {
        name: [_FakeIRInput(n.name) for n in nodes[name].args[0]]
        for name in ("c1", "c2", "c3")
    }
    if mutate:
        mutate(inputs)
    results = {}
    with (
        _stub_chain_ir(events),
        mock.patch.object(npu_lowering, "lowerings", _fake_lowerings()),
        mock.patch.object(
            npu_lowering,
            "V",
            SimpleNamespace(graph=fake_graph_obj, current_node=None),
        ),
    ):
        for name in ("c1", "c2", "c3"):
            npu_lowering.V.current_node = nodes[name]
            dim = dims[name] if dims else 1
            results[name] = npu_lowering._npu_cat_prefix_chain_lower(
                inputs[name], dim
            )
    return results, events


class TestCatPrefixChainLowering(TestCase):
    def test_head_allocates_final_buffer_once(self):
        _, nodes = _chain_graph()
        _, events = _lower_chain(nodes)
        allocations = [e for e in events if e[0] == "alloc"]
        self.assertEqual(allocations, [("alloc", (2, 32, 4, 4))])

    def test_incremental_writes_and_zero_copy_views(self):
        _, nodes = _chain_graph()
        results, events = _lower_chain(nodes)
        writes = [e for e in events if e[0] == "copy"]
        # Every unique input is written exactly once: O(L) slice writes.
        self.assertEqual(
            writes,
            [
                ("copy", 0, 8),
                ("copy", 8, 16),
                ("copy", 16, 24),
                ("copy", 24, 32),
            ],
        )
        views = [e for e in events if e[0] == "view"]
        self.assertEqual(
            views,
            [
                ("view", 1, 0, 8, False),
                ("view", 1, 8, 16, False),
                ("view", 1, 0, 16, False),  # c1's zero-copy prefix view
                ("view", 1, 16, 24, False),
                ("view", 1, 0, 24, False),  # c2's zero-copy prefix view
                ("view", 1, 24, 32, False),
            ],
        )
        self.assertEqual(results["c1"].data.end, 16)
        self.assertEqual(results["c2"].data.end, 24)
        self.assertIs(results["c3"].data, results["c1"].data.storage)

    def test_dim_minus3_lowering_hits(self):
        _, nodes = _chain_graph(dim=-3)
        dims = dict.fromkeys(("c1", "c2", "c3"), -3)
        results, events = _lower_chain(nodes, dims=dims)
        self.assertIsNotNone(results["c1"])
        self.assertIsNotNone(results["c3"])
        self.assertEqual(len([e for e in events if e[0] == "alloc"]), 1)

    def test_dim_mismatch_falls_back(self):
        _, nodes = _chain_graph()
        dims = dict.fromkeys(("c1", "c2", "c3"), 0)
        results, _ = _lower_chain(nodes, dims=dims)
        self.assertTrue(all(result is None for result in results.values()))

    def test_mid_chain_bail_propagates(self):
        def shrink_c2(inputs):
            inputs["c2"] = inputs["c2"][:1]

        _, nodes = _chain_graph()
        results, _ = _lower_chain(nodes, mutate=shrink_c2)
        self.assertIsNotNone(results["c1"])
        self.assertIsNone(results["c2"])
        self.assertIsNone(results["c3"])


class TestCatRoutingOrder(TestCase):
    def test_chain_takes_priority_over_recombine(self):
        _, nodes = _chain_graph()
        fake_graph_obj = SimpleNamespace(is_inference=True)
        inputs = [_FakeIRInput("x0"), _FakeIRInput("f1")]
        upstream = mock.Mock(return_value="upstream")
        fallback = mock.Mock(return_value="fallback")
        with (
            ncfg.patch(shared_input_cat_fusion=True),
            _stub_chain_ir([]),
            mock.patch.object(npu_lowering, "lowerings", _fake_lowerings()),
            mock.patch.object(
                npu_lowering,
                "V",
                SimpleNamespace(graph=fake_graph_obj, current_node=nodes["c1"]),
            ),
            mock.patch.object(
                npu_lowering, "_npu_cat_should_recombine", return_value=True
            ),
            mock.patch.object(torch._inductor.lowering, "cat", upstream),
            mock.patch.object(npu_lowering, "fallback_handler", return_value=fallback),
        ):
            result = npu_lowering.npu_cat(inputs, 1)
        self.assertIsNotNone(result)
        self.assertNotEqual(result, "upstream")
        self.assertNotEqual(result, "fallback")
        upstream.assert_not_called()
        fallback.assert_not_called()

    def test_flag_off_never_consults_the_plan(self):
        probe = mock.Mock(return_value=None)
        fallback = mock.Mock(return_value="fallback")
        with (
            mock.patch.object(npu_lowering, "_npu_cat_prefix_chain_lower", probe),
            mock.patch.object(
                npu_lowering, "_npu_cat_should_recombine", return_value=False
            ),
            mock.patch.object(npu_lowering, "fallback_handler", return_value=fallback),
        ):
            self.assertEqual(npu_lowering.npu_cat([object(), object()], 1), "fallback")
        probe.assert_not_called()
        fallback.assert_called_once()


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestSharedPrefixStorageCodegen(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @staticmethod
    def _compile(fn, *args, dynamic=False):
        compiled = torch.compile(
            fn, options={"npu_backend": "triton_experimental"}, dynamic=dynamic
        )
        result, codes = run_and_get_code(compiled, *args)
        full_code = "\n".join(codes)
        if EXPERIMENTAL_MARKER not in full_code:
            raise AssertionError("kernel was not generated by triton_experimental")
        return result, full_code

    @staticmethod
    def _native_cat_calls(code):
        return len(NATIVE_CAT_CALL.findall(code))

    @staticmethod
    def _alloc_channels(code):
        return [int(m.group(2)) for m in NPU_ALLOC.finditer(code)]

    @staticmethod
    def _chain_fn(x0, f1, f2, f3):
        c1 = torch.cat([x0, f1], 1)
        c2 = torch.cat([x0, f1, f2], 1)
        c3 = torch.cat([x0, f1, f2, f3], 1)
        return c1.sum(dim=(1, 2, 3)), c2.sum(dim=(1, 2, 3)), c3

    def _chain_inputs(self):
        return tuple(
            torch.randn(2, 8, 4, 4, device="npu", dtype=torch.float16)
            for _ in range(4)
        )

    def test_prefix_chain_codegen_and_correctness(self):
        inputs = self._chain_inputs()

        def run(flag):
            torch._dynamo.reset()
            with (
                torch.inference_mode(),
                ncfg.patch(shared_input_cat_fusion=flag),
            ):
                return self._compile(self._chain_fn, *inputs)

        with torch.inference_mode():
            expected = self._chain_fn(*inputs)
        # Both compilations use the same empty FX cache. Their generated Cat
        # calls must differ even though only the backend config changed.
        with fresh_cache(), torch._inductor.config.patch(fx_graph_cache=True):
            result_off, code_off = run(False)
            result_on, code_on = run(True)
        torch.testing.assert_close(result_off, expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(result_on, expected, atol=0.02, rtol=0.02)

        # Off: three extern cats; their outputs come from the aten call
        # itself, so no 4-D alloc exists in the wrapper.
        self.assertEqual(self._native_cat_calls(code_off), 3)
        self.assertEqual(self._alloc_channels(code_off), [])
        # On: no native cat; B (32 channels) is allocated exactly once and
        # the intermediate prefixes (16/24) are never materialized.
        self.assertEqual(self._native_cat_calls(code_on), 0)
        self.assertEqual(self._alloc_channels(code_on), [32])

    def test_prefix_chain_with_dependent_features(self):
        def fn(x, first, w1, w2):
            c1 = torch.cat([x, first], 1)
            second = torch.nn.functional.conv2d(c1 * c1.mean(dim=1, keepdim=True), w1)
            c2 = torch.cat([x, first, second], 1)
            third = torch.nn.functional.conv2d(c2 * c2.mean(dim=1, keepdim=True), w2)
            return torch.cat([x, first, second, third], 1)

        x, first, _, _ = self._chain_inputs()
        w1 = torch.randn(8, 16, 1, 1, device="npu", dtype=torch.float16) * 0.1
        w2 = torch.randn(8, 24, 1, 1, device="npu", dtype=torch.float16) * 0.1
        inputs = (x, first, w1, w2)
        with torch.inference_mode():
            expected = fn(*inputs)
            with ncfg.patch(shared_input_cat_fusion=True):
                result, code = self._compile(fn, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        self.assertEqual(self._native_cat_calls(code), 0)

    def test_prefix_chain_dim_minus3(self):
        def fn(x0, f1, f2, f3):
            c1 = torch.cat([x0, f1], -3)
            c2 = torch.cat([x0, f1, f2], -3)
            c3 = torch.cat([x0, f1, f2, f3], -3)
            return c1.sum(dim=(1, 2, 3)), c2.sum(dim=(1, 2, 3)), c3

        inputs = self._chain_inputs()
        with torch.inference_mode():
            expected = fn(*inputs)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            result, code = self._compile(fn, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        self.assertEqual(self._native_cat_calls(code), 0)
        self.assertEqual(self._alloc_channels(code), [32])

    def test_sparse_sharing_keeps_native_cat(self):
        def fn(s, a, b):
            return (
                torch.cat([s, a], 1).sum(dim=(1, 2, 3)),
                torch.cat([s, b], 1).sum(dim=(1, 2, 3)),
            )

        inputs = tuple(
            torch.randn(2, 8, 4, 4, device="npu", dtype=torch.float16)
            for _ in range(3)
        )
        with torch.inference_mode():
            expected = fn(*inputs)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            result, code = self._compile(fn, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        self.assertEqual(self._native_cat_calls(code), 2)

    def test_channels_last_inputs_fall_back(self):
        inputs = tuple(
            torch.randn(2, 8, 4, 4, dtype=torch.float16)
            .contiguous(memory_format=torch.channels_last)
            .npu()
            for _ in range(4)
        )
        for tensor in inputs:
            self.assertTrue(tensor.is_contiguous(memory_format=torch.channels_last))
        with torch.inference_mode():
            expected = self._chain_fn(*inputs)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            result, code = self._compile(self._chain_fn, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        self.assertEqual(self._native_cat_calls(code), 3)

    def test_non_inference_falls_back(self):
        inputs = tuple(
            torch.randn(
                2, 8, 4, 4, device="npu", dtype=torch.float16, requires_grad=True
            )
            for _ in range(4)
        )
        with ncfg.patch(shared_input_cat_fusion=True):
            _, code = self._compile(self._chain_fn, *inputs)
        self.assertEqual(self._native_cat_calls(code), 3)

    def test_mixed_dtype_falls_back(self):
        def fn(x0, f1, f2, f3):
            c1 = torch.cat([x0, f1], 1)
            c2 = torch.cat([x0, f1, f2], 1)
            c3 = torch.cat([x0, f1, f2, f3], 1)
            return c1.sum(dim=(1, 2, 3)), c2.sum(dim=(1, 2, 3)), c3

        inputs = list(self._chain_inputs())
        inputs[0] = inputs[0].to(torch.float32)
        with torch.inference_mode():
            expected = fn(*inputs)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            result, code = self._compile(fn, *inputs)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        self.assertEqual(self._native_cat_calls(code), 3)

    def test_dynamic_shape_falls_back(self):
        inputs = list(self._chain_inputs())
        for tensor in inputs:
            torch._dynamo.mark_dynamic(tensor, 0)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            _, code = self._compile(self._chain_fn, *inputs, dynamic=True)
        self.assertEqual(self._native_cat_calls(code), 3)

    def test_recombine_route_survives_with_flag_on(self):
        def fn(a, b):
            r = (a * b).sum(dim=(2, 3), keepdim=True)
            return torch.cat([r * 1.0, r * 2.0], 1)

        a = torch.randn(2, 8, 4, 4, device="npu", dtype=torch.float16)
        b = torch.randn(2, 8, 4, 4, device="npu", dtype=torch.float16)
        with torch.inference_mode():
            expected = fn(a, b)
        with (
            torch.inference_mode(),
            ncfg.patch(shared_input_cat_fusion=True),
        ):
            result, code = self._compile(fn, a, b)
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
        # No prefix chain here: the cat must take the reduction-recombine
        # route (a Triton kernel), not the extern aclnn cat.
        self.assertEqual(self._native_cat_calls(code), 0)


if __name__ == "__main__":
    run_tests()
