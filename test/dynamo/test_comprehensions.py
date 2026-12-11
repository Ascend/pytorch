# Owner(s): ["module: dynamo"]

"""
Language features combined with graph break (RFC #5834 C11).

Focused sampling: a graph break inside a list / dict comprehension correctly cuts
the graph (``frame_count == 2``) and the result matches eager. This is a port of
the upstream ``test_list_comprehension_graph_break`` /
``test_dict_comprehension_graph_break``.
"""

import operator

import torch
import torch_npu  # noqa: F401
import torch._dynamo.test_case
from torch._dynamo.testing import CompileCounter, EagerAndRecordGraphs, skipIfNotPy312


def count_op(graph, op):
    """Count occurrences of a specific operation in the graph."""
    return sum(1 for node in graph.graph.nodes if node.target == op)


@skipIfNotPy312
class ComprehensionGraphBreakTests(torch._dynamo.test_case.TestCase):
    def test_list_comprehension_graph_break(self):
        def fn(x):
            y = x + 1
            # graph_break() returns None (falsy), so `or i` yields i
            result = [torch._dynamo.graph_break() or i for i in range(3)]
            z = x + 2
            return y, result, z

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        y, result, z = compiled(x)
        ref_y, ref_result, ref_z = fn(x)
        self.assertEqual(y, ref_y)
        self.assertEqual(result, ref_result)
        self.assertEqual(z, ref_z)
        # the graph break inside the comprehension splits fn into two graphs
        self.assertEqual(cnts.frame_count, 2)

    def test_dict_comprehension_graph_break(self):
        def fn(x):
            y = x + 1
            # graph_break() returns None (falsy), so `or i**2` yields i**2
            result = {i: torch._dynamo.graph_break() or i**2 for i in range(3)}
            z = x + 2
            return y, result, z

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        y, result, z = compiled(x)
        ref_y, ref_result, ref_z = fn(x)
        self.assertEqual(y, ref_y)
        self.assertEqual(result, ref_result)
        self.assertEqual(z, ref_z)
        self.assertEqual(cnts.frame_count, 2)

    def test_list_comprehension_with_graph_break_function(self):
        def inner(i):
            if i == 3:
                torch._dynamo.graph_break()
            return i

        def fn(x):
            y = x * 2
            lst = [inner(i) for i in range(5)]
            z = x + sum(lst)
            return z, y

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)

    def test_discarded_comprehension_graph_break(self):
        def fn(x):
            a = x + 1
            [torch._dynamo.graph_break() or i for i in range(3)]
            b = x + 2
            return a, b

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)

    def test_comprehension_in_expression_graph_break(self):
        def fn(x):
            a = x + 1
            total = sum([torch._dynamo.graph_break() or i for i in range(3)])
            b = x + 2
            return a, total, b

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)

    def test_nested_multi_for_comprehension_graph_break(self):
        def fn(x):
            a = x + 1
            # graph break in the innermost comprehension; the whole
            # comprehension is skipped, splitting fn into two graphs
            result = [
                [(torch._dynamo.graph_break() or i + j + k) for k in range(2)]
                for i in range(2)
                for j in range(2)
            ]
            b = x + 2
            return a, result, b

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        a, result, b = compiled(x)
        ref_a, ref_result, ref_b = fn(x)
        self.assertEqual(a, ref_a)
        self.assertEqual(result, ref_result)
        self.assertEqual(b, ref_b)
        self.assertEqual(cnts.frame_count, 2)

    def test_multiple_comprehension_graph_breaks(self):
        def fn(x):
            a = x + 1
            list1 = [torch._dynamo.graph_break() or i for i in range(2)]
            b = x + 2
            list2 = [torch._dynamo.graph_break() or i * 2 for i in range(2)]
            c = x + 3
            return a, list1, b, list2, c

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        a, list1, b, list2, c = compiled(x)
        ref_a, ref_list1, ref_b, ref_list2, ref_c = fn(x)
        self.assertEqual(a, ref_a)
        self.assertEqual(list1, ref_list1)
        self.assertEqual(b, ref_b)
        self.assertEqual(list2, ref_list2)
        self.assertEqual(c, ref_c)
        # two breaks -> three graphs
        self.assertEqual(cnts.frame_count, 3)

    def test_list_and_dict_comprehension_graph_breaks(self):
        def fn(x):
            a = x + 1
            list1 = [torch._dynamo.graph_break() or i for i in range(2)]
            b = x + 2
            dict1 = {i: torch._dynamo.graph_break() or i * 10 for i in range(2)}
            c = x + 3
            return a, list1, b, dict1, c

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        a, list1, b, dict1, c = compiled(x)
        ref_a, ref_list1, ref_b, ref_dict1, ref_c = fn(x)
        self.assertEqual(a, ref_a)
        self.assertEqual(list1, ref_list1)
        self.assertEqual(b, ref_b)
        self.assertEqual(dict1, ref_dict1)
        self.assertEqual(c, ref_c)
        # one break per comprehension -> three graphs
        self.assertEqual(cnts.frame_count, 3)

    def test_nested_dict_in_list_comprehension_graph_break(self):
        def fn(x):
            a = x + 1
            # graph break inside the inner dict comprehension
            result = [
                {j: torch._dynamo.graph_break() or i * j for j in range(2)}
                for i in range(2)
            ]
            b = x + 2
            return a, result, b

        cnts = CompileCounter()
        compiled = torch.compile(fn, backend=cnts)
        x = torch.zeros(4)
        a, result, b = compiled(x)
        ref_a, ref_result, ref_b = fn(x)
        self.assertEqual(a, ref_a)
        self.assertEqual(result, ref_result)
        self.assertEqual(b, ref_b)
        self.assertEqual(cnts.frame_count, 2)

    def test_nested_function_calls_with_comprehension_graph_break_nested_graph_breaks_true(
        self,
    ):
        # Nested graph break variant of test_nested_function_calls_with_
        # comprehension_graph_break (upstream NestedGraphBreakTests). Probed
        # green on tnpu-2.13.0/2.14.0/2.15.0 (audit 2026-11-19): the earlier
        # family-level "2.13 NGB defect" exclusion did not apply here.
        def h(x):
            x = x + 3
            [torch._dynamo.graph_break() or i for i in range(3)]
            x = x + 4
            return x

        def g(x):
            x = x + 2
            x = h(x)
            x = x + 5
            return x

        def f(x):
            x = x + 1
            x = g(x)
            x = x + 6
            return x

        backend = EagerAndRecordGraphs()
        compiled = torch.compile(f, backend=backend)
        x = torch.randn(4)

        self.assertEqual(compiled(x), f(x))
        self.assertEqual(len(backend.graphs), 2)
        self.assertEqual(count_op(backend.graphs[0], operator.add), 3)
        self.assertEqual(count_op(backend.graphs[1], operator.add), 3)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
