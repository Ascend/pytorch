# Owner(s): ["module: dynamo"]

"""
Two same-named but different APIs: ``torch._dynamo.graph_break()`` vs
``torch.ops.npu_utils.graph_break``.

This file documents the distinction between the two same-named APIs and
carries the three-dimension semantics tests that verify it.

1. ``torch._dynamo.graph_break()`` -- a Dynamo trace-time Python API. It actively
   cuts the graph (increments ``frame_count``); the break point itself is *not*
   written into the FX graph, and it raises ``Unsupported`` under ``fullgraph=True``.
2. ``torch.ops.npu_utils.graph_break`` -- an in-graph custom op
   (``Sequence[Tensor] -> List[Tensor]``, ``dispatch_key="PrivateUse1"``). It enters
   the FX graph as a node (whose target contains ``npu_utils.graph_break``), does
   *not* cut the graph (``frame_count`` unchanged), and can be traced under
   ``fullgraph=True``.

Known limitation (alias warning): ``npu_utils.graph_break`` returns the input
tensors without cloning; PyTorch warns this will become an error in the future.
The two APIs are same-named but operate at completely different layers and must
not be confused.
"""

import re
import unittest

import torch
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import TestCase, run_tests


def dynamo_graph_break_fn(x):
    x = x + 1
    torch._dynamo.graph_break()
    return x + 2


def npu_utils_graph_break_fn(x):
    y = torch.ops.npu_utils.graph_break([x])
    return y[0] + 1


class TestNpuGraphBreakSemantics(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("torch_npu is not available") from None
        if not torch_npu.npu.is_available():
            raise unittest.SkipTest("Ascend NPU is not available")
        # Registers torch.ops.npu_utils.graph_break (not registered by default).
        # The registration goes through a deep torch_npu internal module path
        # (duplicated ``ascend_npu_ir``). Guard it separately from the
        # "torch_npu unavailable" SkipTest above so that a reshuffled torch_npu
        # layout surfaces as an explicit "op not registered" failure instead of
        # being masked as "torch_npu missing".
        try:
            import torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.npu_stream  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "torch.ops.npu_utils.graph_break is not registered: the deep "
                "torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.npu_stream "
                "import path is unavailable (torch_npu internal layout changed?). "
                "torch_npu itself is installed and available."
            ) from None

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def _frame_count(self, fn, x):
        cnts = CompileCounter()
        out = torch._dynamo.optimize(backend=cnts)(fn)(x)
        return cnts.frame_count, out

    def _fx_node_targets(self, fn, x):
        targets = []

        def backend(gm, example_inputs):
            for node in gm.graph.nodes:
                targets.append(str(node.target))
            return gm

        torch._dynamo.optimize(backend=backend)(fn)(x)
        return targets

    # ---- Dimension 1: frame_count ----

    def test_dynamo_graph_break_cuts_graph(self):
        x = torch.zeros(3, device="npu")
        frame_count, out = self._frame_count(dynamo_graph_break_fn, x)
        self.assertEqual(frame_count, 2)
        self.assertEqual(out, x + 3)

    def test_npu_utils_graph_break_does_not_cut_graph(self):
        x = torch.zeros(3, device="npu")
        frame_count, out = self._frame_count(npu_utils_graph_break_fn, x)
        self.assertEqual(frame_count, 1)
        self.assertEqual(out, x + 1)

    # ---- Dimension 2: whether it enters the FX graph ----

    def test_dynamo_graph_break_not_an_fx_node(self):
        x = torch.zeros(3, device="npu")
        # Dynamo cuts the graph into two subgraphs; the backend is called twice,
        # and neither subgraph contains a graph_break node.
        targets = self._fx_node_targets(dynamo_graph_break_fn, x)
        # Guard against the backend not being invoked (e.g. on a cache hit), which
        # would make the negative assertion below vacuously true.
        self.assertTrue(targets)
        self.assertFalse(any("graph_break" in t for t in targets), targets)

    def test_npu_utils_graph_break_is_an_fx_node(self):
        x = torch.zeros(3, device="npu")
        targets = self._fx_node_targets(npu_utils_graph_break_fn, x)
        self.assertTrue(targets)
        self.assertTrue(any("npu_utils.graph_break" in t for t in targets), targets)

    # ---- Dimension 3: fullgraph=True ----

    def test_dynamo_graph_break_fullgraph_raises(self):
        x = torch.zeros(3, device="npu")
        msg = re.escape("Call to `torch._dynamo.graph_break()`")
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(dynamo_graph_break_fn, fullgraph=True, backend="eager")(x)

    def test_npu_utils_graph_break_fullgraph_passes(self):
        x = torch.zeros(3, device="npu")
        out = torch.compile(npu_utils_graph_break_fn, fullgraph=True, backend="eager")(x)
        self.assertEqual(out, x + 1)


if __name__ == "__main__":
    run_tests()
