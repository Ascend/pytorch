# Owner(s): ["module: dynamo"]

"""
Graph break inside a generator (RFC #5834 C6).

A generator containing ``torch._dynamo.graph_break()`` is not traced, so Dynamo
skips the enclosing frame (``frame_count == 0``) and falls back to eager with a
correct result. This skip holds regardless of ``nested_graph_breaks``: the
torch_npu test-case ``setUp`` runs these tests with ``nested_graph_breaks=True``,
and the frame is still skipped (see
``test_nested_graph_breaks.py::test_generator_nested_graph_break``, which asserts
the same ``frame_count == 0`` under the default NGB=True). A focused port of the
upstream ``test_graph_break_in_generator``.

Note: the upstream comment "if we enable nested graph breaks on inlined
generators, we expect some sort of internal dynamo failure" is hypothetical — it
only applies if Dynamo actually traced the inlined generator body, which it never
does for a generator containing a graph break.
"""

import itertools
import unittest

import torch
import torch_npu  # noqa: F401
import torch._dynamo.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters


class GeneratorTests(torch._dynamo.test_case.TestCase):
    def test_graph_break_in_generator(self):
        def whoo():
            yield 1
            torch._dynamo.graph_break()
            yield 2

        def fn(t):
            gen = whoo()
            s = next(gen)
            s += next(gen)
            return t + s

        cnts = CompileCounter()
        opt = torch._dynamo.optimize(backend=cnts)(fn)
        t = torch.zeros(2)
        self.assertEqual(opt(t), t + 3)
        # a generator containing a graph break is not traced; fn is skipped
        self.assertEqual(cnts.frame_count, 0)

    def test_graph_break_outside_generator(self):
        def whoo(t):
            yield t + 1
            yield t + 2

        @torch.compile(backend="eager", fullgraph=False)
        def fn(t):
            gen = whoo(t)
            x = next(gen)
            torch._dynamo.graph_break()
            y = next(gen)
            return x + y

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, (t + 1) + (t + 2))

    def test_graph_break_before_calling_generator(self):
        def whoo(t):
            for perm in itertools.product(itertools.permutations((0, 1, 2)), repeat=1):
                yield sum(perm[0])

        def fn(t):
            s = 0
            for b, p in itertools.product(whoo(t), itertools.permutations((4, 5))):
                s += b
            return s

        t = torch.randn(2)
        expected = fn(t)
        got = torch.compile(backend="eager", fullgraph=False)(fn)(t)
        self.assertEqual(expected, got)

    def test_graph_break_and_reconstruct_generator(self):
        def whoo(t):
            yield t.sin()
            yield t.cos()
            yield t.tan()

        def g(t):
            torch._dynamo.graph_break()

        @torch.compile(backend="eager", fullgraph=False)
        def fn(t):
            gen = whoo(t)
            next(gen)
            g(t)
            return t.sin(), list(gen)

        t = torch.randn(2)
        y, gen = fn(t)
        self.assertEqual(y, t.sin())
        self.assertEqual(list(gen), [t.cos(), t.tan()])

    def test_graph_break_in_generator_while_reconstructing(self):
        def whoo():
            yield 1
            torch._dynamo.graph_break()
            yield 2

        def fn(t):
            gen = whoo()
            s = next(gen)
            torch._dynamo.graph_break()
            s += next(gen)
            return t + s

        cnts = CompileCounter()
        opt = torch._dynamo.optimize(backend=cnts)(fn)
        t = torch.zeros(2)
        self.assertEqual(opt(t), t + 3)
        # graph breaks inside the generator and in fn; fn is skipped
        self.assertEqual(cnts.frame_count, 0)

    def test_generator_with_side_effects_graph_break(self):
        counters.clear()
        i = 0

        def whoo(t):
            nonlocal i
            for j in range(5):
                i += 1
                yield t + j

        @torch.compile(backend="eager", fullgraph=False)
        def fn(t):
            gen = whoo(t)
            torch._dynamo.graph_break()
            next(gen)
            return gen, t.sin()

        t = torch.randn(2)
        gen, y = fn(t)
        self.assertEqual(y, t.sin())
        self.assertEqual(len(list(gen)), 4)
        found = any(
            "Generator reconstruction with mutations" in msg
            and "Cannot reconstruct a generator with variable mutations" in msg
            for msg in counters["unimplemented"]
        )
        self.assertTrue(found)

    def test_generator_with_side_effects_graph_break_2(self):
        i = 0

        def whoo(t):
            nonlocal i
            for j in range(5):
                i += 1
                yield t + j
                torch._dynamo.graph_break()

        def fn(t):
            gen = whoo(t)
            return list(zip(range(3), gen))

        cnts = CompileCounter()
        opt = torch._dynamo.optimize(backend=cnts)(fn)
        t = torch.randn(2)
        opt(t)
        # a generator with graph breaks is not traced; fn is skipped
        self.assertEqual(cnts.frame_count, 0)

    # XFAIL on all versions (tracked by gitcode #6342): reads of
    # gi_frame.f_back / gi_frame.f_trace while tracing are expected to raise
    # Unsupported("generator frame f_back" / "generator frame attribute").
    # The upstream guard that turns these into Unsupported is absent in every
    # Ascend build probed so far -- 2.13/2.14/2.15 AND the 2.16.0 *release*
    # branch (CI CANN 9.2.0, 2026-11-30: "Unsupported not raised"). Note the
    # upstream main 2.16.0a0+git5759423 DOES carry the guard, so a
    # torch.__version__ check is NOT a reliable readiness signal -- do not
    # re-narrow this marker by version number.
    # Activation: once an Ascend build actually raises Unsupported here, the
    # marker flips to *unexpected success* -- then drop it entirely.
    # Masking rule: a failure whose message is not "Unsupported not raised" /
    # Unsupported("generator frame ...") is NOT the tracked gap -- investigate.
    @unittest.expectedFailure
    def test_gi_frame_unmodeled_graph_break(self):
        def f():
            yield

        def f_back_after_close():
            g = f()
            frame = g.gi_frame
            g.close()
            return frame.f_back is None

        def f_trace():
            return f().gi_frame.f_trace is None

        with self.assertRaisesRegex(Unsupported, "generator frame f_back"):
            torch.compile(f_back_after_close, backend="eager", fullgraph=True)()
        with self.assertRaisesRegex(Unsupported, "generator frame attribute"):
            torch.compile(f_trace, backend="eager", fullgraph=True)()

    def test_dynamo_disable_generator(self):
        @torch._dynamo.disable
        def main_gen(t):
            yield t + 1
            yield t + 2
            yield t + 3

        @torch.compile(backend="eager", fullgraph=False)
        def fn(t):
            gen = main_gen(t)
            return list(gen)

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, [t + 1, t + 2, t + 3])

    def test_dynamo_disable_sub_generator(self):
        @torch._dynamo.disable
        def subgen(t):
            yield t + 2
            yield t + 3

        def main_gen(t):
            yield t + 1
            yield from subgen(t)

        @torch.compile(backend="eager", fullgraph=False)
        def fn(t):
            gen = main_gen(t)
            return list(gen)

        t = torch.randn(2)
        y = fn(t)
        self.assertEqual(y, [t + 1, t + 2, t + 3])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
