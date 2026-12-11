# Owner(s): ["module: dynamo"]

"""
Pin the user-visible graph break reason strings (gb_type) for three common graph
break causes (RFC #5834 C10).

``gb_type`` is the first line of a graph break's "Graph Break Reason" and is part
of the user-facing error contract. These strings should only change here when the
Dynamo graph break site deliberately updates its wording.
"""

import warnings

import torch
import torch_npu  # noqa: F401
import torch._dynamo.test_case

# major/minor pair, robust to "+cpu"/dev suffixes (e.g. 2.14.0+cpu,
# 2.15.0.dev20261005+cpu)
_TORCH_VERSION = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])


class TestGraphBreakErrorMessages(torch._dynamo.test_case.TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def test_graph_break_gb_type(self):
        def fn(x):
            torch._dynamo.graph_break()
            return x + 1

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(cm.exception.gb_type, "Call to `torch._dynamo.graph_break()`")

    def test_data_dependent_branch_gb_type(self):
        def fn(x):
            if x.sum() > 0:
                return x + 1
            return x + 2

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(cm.exception.gb_type, "Data-dependent branching")

    @torch._dynamo.config.patch(capture_scalar_outputs=False)
    def test_item_gb_type(self):
        def fn(x):
            return x + x.sum().item()

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            with torch._dynamo.error_on_graph_break(True):
                torch.compile(fn, backend="eager")(x)
        self.assertEqual(
            cm.exception.gb_type,
            "Unsupported Tensor.item() call with capture_scalar_outputs=False",
        )

    def test_skipped_function_gb_type(self):
        # Original (non-migrated) case: `warnings.warn` is a common skip reason
        # covered by upstream `assertExpectedInlineMunged` (gb0007 "Attempted to
        # call function marked as skipped"). Here we pin only its first-line
        # gb_type, keeping the lightweight assertEqual style used by this file.
        def fn(x):
            warnings.warn("test")
            return x + 1

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(cm.exception.gb_type, "Attempted to call function marked as skipped")

    def test_skipfile_dynamo_call(self):
        # Version-aware golden: upstream main pins gb_type
        # "Call to `torch._dynamo.disable()`"; torch 2.13 still reports the
        # skipped-callable gb_type below, while 2.14+ matches main. Both
        # values are correct per-tree -- assert per version, skip nothing.
        def fn(x):
            torch._dynamo.disable()
            return x + 1

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        if _TORCH_VERSION >= (2, 14):
            self.assertEqual(cm.exception.gb_type, "Call to `torch._dynamo.disable()`")
        else:
            self.assertEqual(
                cm.exception.gb_type, "Attempted to call function marked as skipped"
            )

    def test_disable_message(self):
        # Plain disable-wrapped function called through a variable (upstream
        # main's first two blocks). gb_type first line is identical across
        # torch 2.13/2.14/2.15.
        @torch._dynamo.disable
        def inner(x):
            return x + 1

        def fn(x):
            return inner(x)

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(
            cm.exception.gb_type, "Skip calling `torch.compiler.disable()`d function"
        )

    def test_disable_message_delayed(self):
        # Upstream main's third block ("delayed use"): an OptimizedModule
        # wrapped with torch.compiler.disable, called through a variable under
        # fullgraph. Probed identical gb_type on torch 2.13/2.14/2.15, so a
        # version branch is not needed. Upstream pins a whole munged snapshot
        # here; snapshot detail fields (e.g. Hint lines) drift across versions,
        # so only the gb_type first line is pinned.
        class Mod(torch.nn.Module):
            def forward(self, x):
                return x + 3

        mod = Mod()
        mod.compile()
        mod = torch.compiler.disable(mod, reason="test message 2")

        @torch.compile(backend="eager", fullgraph=True)
        def outer(fn, x):
            return fn(x)

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            outer(mod, x)
        self.assertEqual(cm.exception.gb_type, "Unsupported function call (delayed)")

    def test_unsupported_context(self):
        def fn(obj):
            with obj:
                return 1

        with self.assertRaises(torch._dynamo.exc.Unsupported) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(3)
        self.assertEqual(cm.exception.gb_type, "Unsupported context manager")

    def test_cond_with_graph_break_shows_hop_context(self):
        # torch.cond with a graph break inside a branch surfaces as
        # UncapturedHigherOpError (no gb_type), so pin the message prefix instead.
        def true_fn(x):
            torch._dynamo.graph_break()
            return x.sin()

        def false_fn(x):
            return x.cos()

        def fn(x):
            return torch.cond(x.sum() > 0, true_fn, false_fn, [x])

        x = torch.zeros(3)
        with self.assertRaises(torch._dynamo.exc.UncapturedHigherOrderOpError) as cm:
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIn(
            "This higher order operator doesn't work unless it is captured completely",
            str(cm.exception),
        )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
