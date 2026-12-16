import unittest

import torch
import torch_npu
from torch._dynamo.utils import counters
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves

from torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass import (
    repeat_index_pass,
)


aten = torch.ops.aten
cast = torch.ops.prims.convert_element_type.default


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestRepeatIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = torch.randn(4, 8, 2048, device="npu")
        cls.aux = torch.randn_like(cls.x)
        cls.w = torch.randn(2048, device="npu")
        cls.counts = torch.tensor([0, 7, 1000, 17], device="npu", dtype=torch.int32)
        cls.args = (cls.x, cls.aux, cls.w, cls.counts)

    def check_graph(self, fn, expected, args=None, mode="fake"):
        args = self.args if args is None else args
        with torch.no_grad():
            gm = make_fx(fn, tracing_mode=mode)(*args)
            before = gm.code
            if expected == 0:
                # Reproduce the layout contract recorded by Inductor before POST.
                output = next(n for n in gm.graph.nodes if n.op == "output")
                leaves = tree_leaves(output.args[0])
                strides = [n.meta["val"].stride() for n in leaves]
                output.meta["original_output_strides"] = strides.copy()
                output.meta["user_visible_output_idxs"] = list(range(len(leaves)))
                metadata = {n: n.meta.copy() for n in gm.graph.nodes}
            hits = counters["inductor"]["npu_repeat_index"]
            repeat_index_pass(gm.graph)
            gm.graph.lint()
            gm.recompile()
            self.assertEqual(counters["inductor"]["npu_repeat_index"] - hits, expected)
            if expected == 0:
                self.assertEqual(before, gm.code)
                self.assertEqual(list(gm.graph.nodes), list(metadata))
                self.assertEqual(output.meta["original_output_strides"], strides)
                for node, meta in metadata.items():
                    self.assertEqual(node.meta, meta)
            actual = gm(*args)
            reference = fn(*args)
            for a, b in zip(tree_leaves(actual), tree_leaves(reference), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0, check_stride=True)
        return gm

    def test_shared_inputs_and_output(self):
        def fn(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            a = cast((x[ids] * w).permute(0, 2, 1), torch.bfloat16)
            return a, a.abs(), x + aux, (aux > 0)[ids]
        self.check_graph(fn, 1)

    def test_broadcast_and_common_index(self):
        for expand in (True, False):
            def fn(x, aux, w, c):
                ids = torch.repeat_interleave(c, output_size=1024)
                scale = w.expand(1024, 8, 2048) if expand else w
                return (x[ids] + aux[ids]) * scale
            self.check_graph(fn, 1)

    def test_expanded_scalar_promotion(self):
        def fn(x, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return x[ids] * w.expand(1024, 8, 2048)

        def with_cast(x, w, c):
            return cast(fn(x, w, c), torch.float16)

        # A rank-0 FP32 operand and an expanded FP32 tensor promote differently.
        w = torch.tensor(1.001, device="npu", dtype=torch.float32)
        for dtype in (torch.float16, torch.bfloat16):
            args = (torch.ones_like(self.x, dtype=dtype), w, self.counts)
            with self.subTest(dtype=dtype), torch.no_grad():
                self.check_graph(fn, 0, args)
                self.check_graph(with_cast, 0, args)
                actual = torch.compile(fn, fullgraph=True)(*args)
                torch.testing.assert_close(actual, fn(*args), atol=0, rtol=0, check_stride=True)

    def check_noncontiguous_compile(self, fn, *extra):
        # Native index returns contiguous rows for a transposed table, while
        # FakeTensor preserves their transposed strides. Keep transpose coverage
        # in check_graph and compile a strided slice that preserves dimension order.
        x = torch.randn(4, 8, 4096, device="npu")[..., ::2]
        self.assertFalse(x.is_contiguous())
        args = (x, *extra, self.counts)
        with torch.no_grad():
            hits = counters["inductor"]["npu_repeat_index"]
            actual = torch.compile(fn, fullgraph=True)(*args)
            self.assertEqual(counters["inductor"]["npu_repeat_index"], hits)
            torch.testing.assert_close(actual, fn(*args), atol=0, rtol=0, check_stride=True)

    def test_noncontiguous_table(self):
        def fn(x, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return cast(x[ids], torch.bfloat16)

        def two_tables(x, aux, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return x[ids] + aux[ids]

        x = torch.randn(4, 2048, 8, device="npu").transpose(1, 2)
        self.check_graph(fn, 0, (x, self.counts))
        self.check_graph(two_tables, 0, (self.x, x, self.counts))
        self.check_graph(two_tables, 0, (x, self.x, self.counts))
        self.check_noncontiguous_compile(fn)

    def test_noncontiguous_table_multiple_outputs(self):
        def fn(x, aux, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            y = cast(x[ids].permute(0, 2, 1), torch.bfloat16)
            return aux.transpose(1, 2), y, y

        x = torch.randn(4, 2048, 8, device="npu").transpose(1, 2)
        self.check_graph(fn, 0, (x, self.aux, self.counts))
        self.check_noncontiguous_compile(fn, self.aux)

    def test_repeated_operand_and_keyword_alpha(self):
        def fn(x, aux, w, c):
            y = x[torch.repeat_interleave(c, output_size=1024)]
            z = y * y
            return torch.add(z, w, alpha=2)

        self.check_graph(fn, 1)

    def test_mixed_vector_and_reverse_subtraction(self):
        def fn(x, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return torch.sub(w.expand(1024, 8, 2048), x[ids], alpha=2)

        self.check_graph(fn, 1, (self.x.bfloat16(), self.w, self.counts.long()))

    def test_mutated_secondary_table_and_indices(self):
        def table(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            src = aux.clone()
            y = src[ids]
            src.copy_(x)
            return x[ids] + y, src

        def indices(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            y = x[ids]
            ids.zero_()
            return y * w, ids

        self.check_graph(table, 0)
        self.check_graph(indices, 0)

    def test_method_write_keeps_snapshot(self):
        def fn(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            src = x.clone()
            y = src[ids]
            src.copy_(aux)
            return y * w, src

        with torch.no_grad():
            gm = make_fx(fn, tracing_mode="fake")(*self.args)
            copy = next(n for n in gm.graph.nodes if n.target == aten.copy_.default)
            copy.op, copy.target = "call_method", "copy_"
            before = str(gm.graph)
            repeat_index_pass(gm.graph)
            gm.graph.lint()
            self.assertEqual(str(gm.graph), before)
            gm.recompile()
            torch.testing.assert_close(gm(*self.args), fn(*self.args), rtol=0, atol=0, check_stride=True)

    def test_mixed_fake_modes_and_source_metadata(self):
        def fn(x, c):
            return cast(x[torch.repeat_interleave(c, output_size=1024)], torch.bfloat16)

        with torch.no_grad():
            gm = make_fx(fn, tracing_mode="fake")(self.x, self.counts)
            other = make_fx(fn, tracing_mode="fake")(self.x, self.counts)
            source = next(iter(gm.graph.nodes))
            original = source.meta["val"]
            source.meta["val"] = next(iter(other.graph.nodes)).meta["val"]
            self.assertIsNot(source.meta["val"].fake_mode, original.fake_mode)
            before = str(gm.graph)
            repeat_index_pass(gm.graph)
            self.assertEqual(str(gm.graph), before)
            source.meta["val"] = original
            end = next(n for n in gm.graph.nodes if n.target == cast)
            end.meta["stack_trace"] = "repeat-index source"
            repeat_index_pass(gm.graph)
            gm.graph.lint()
            output = next(n for n in gm.graph.nodes if n.op == "output")
            self.assertEqual(output.args[0].target, aten.index.Tensor)
            self.assertEqual(output.args[0].meta["stack_trace"], "repeat-index source")

    def test_metadata_mismatch_keeps_original_graph(self):
        def fn(x, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return cast(x[ids] * 2, torch.bfloat16)

        for target in (aten.mul.Tensor, cast):
            with self.subTest(target=target), torch.no_grad():
                gm = make_fx(fn, tracing_mode="fake")(self.x, self.counts)
                node = next(n for n in gm.graph.nodes if n.target == target)
                val = node.meta["val"]
                with val.fake_mode:
                    if target == cast:
                        node.meta["val"] = val.new_empty((1025, 8, 2048))[1:]
                    else:
                        node.meta["val"] = val.half()
                before = str(gm.graph)
                metadata = {n: n.meta.copy() for n in gm.graph.nodes}
                repeat_index_pass(gm.graph)
                gm.graph.lint()
                self.assertEqual(str(gm.graph), before)
                for original, meta in metadata.items():
                    self.assertEqual(original.meta, meta)

    def test_residual_after_common_prefix(self):
        residual = torch.randn(1024, 1, 1, device="npu")

        def fn(x, aux, w, c, r):
            ids = torch.repeat_interleave(c, output_size=1024)
            return cast(x[ids], torch.bfloat16) + r
        gm = self.check_graph(fn, 1, (*self.args, residual))
        add = next(n for n in gm.graph.nodes if n.target == aten.add.Tensor)
        self.assertEqual(add.args[0].target, aten.index.Tensor)

    def test_unmatched(self):
        def fn(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            y = x[ids]
            return y, y * w, (aux > 0)[ids], x[ids.flip([0])] * w
        self.check_graph(fn, 0)

        def residual(x, aux, w, c, r):
            return x[torch.repeat_interleave(c, output_size=1024)] + r
        self.check_graph(residual, 0, (*self.args, torch.randn(1024, 1, 1, device="npu")))

        def unrelated(x, aux, w, c, d):
            i = torch.repeat_interleave(c, output_size=1024)
            j = torch.repeat_interleave(d, output_size=1024)
            return x[i] + aux[j]
        self.check_graph(unrelated, 0, (*self.args, self.counts.flip([0])))

    def test_group_axis_or_insufficient_reuse(self):
        def permute(x, aux, w, c):
            y = x[torch.repeat_interleave(c, output_size=1024)]
            return cast(y.permute(1, 0, 2), torch.bfloat16)
        self.check_graph(permute, 0)

        def once(x, aux, w, c):
            return x[torch.repeat_interleave(c, output_size=4)] * w
        self.check_graph(once, 0, (*self.args[:3], torch.ones_like(self.counts)))

    def test_symbolic_and_small_tables(self):
        def fn(x, aux, w, c):
            return cast(x[torch.repeat_interleave(c, output_size=1024)], torch.bfloat16)
        self.check_graph(fn, 0, mode="symbolic")
        self.check_graph(fn, 0, (self.x[:, :, :2], *self.args[1:]))

    def test_cost_boundaries(self):
        def fn(x, c):
            return x[torch.repeat_interleave(c, output_size=1024)] * 2

        # Below the output or reuse threshold, exactly at both, and a 16 MiB table.
        cases = ((4, 2048, 0), (128, 8192, 0), (64, 8192, 1), (64, 65536, 1))
        for groups, width, expected in cases:
            with self.subTest(groups=groups, width=width):
                x = torch.randn(groups, width, device="npu")
                counts = torch.full((groups,), 1024 // groups, dtype=torch.int32, device="npu")
                self.check_graph(fn, expected, (x, counts))

    def test_multiple_tables_are_independent(self):
        def fn(x, aux, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return x[ids] * 2, aux[ids] * 3

        # Both 5 MiB tables qualify independently at 16x expansion.
        x = torch.randn(64, 20480, device="npu")
        counts = torch.full((64,), 16, device="npu", dtype=torch.int32)
        self.check_graph(fn, 2, (x, torch.randn_like(x), counts))

    def test_advanced_index_and_shared_gather(self):
        def multi(x, aux, w, c):
            i = torch.repeat_interleave(c, output_size=1024)
            return x[i, i] * w
        self.check_graph(multi, 0)

        def shared(x, aux, w, c):
            i = torch.repeat_interleave(c, output_size=1024)
            y = aux[i]
            return x[i] + y, y, y.abs()
        self.check_graph(shared, 0)

    def test_mutation_between_index_and_consumer(self):
        def fn(x, aux, w, c):
            i = torch.repeat_interleave(c, output_size=1024)
            src = x.clone()
            y = src[i]
            src.copy_(aux)
            return y * w, src
        self.check_graph(fn, 0)

    def test_cpu_and_registered_paths(self):
        def fn(x, aux, w, c):
            return x[torch.repeat_interleave(c, output_size=1024)] * w

        self.check_graph(fn, 0, tuple(t.cpu() for t in self.args))
        from torch_npu._inductor.fx_passes.ascend_custom_passes import (
            run_register_post_custom_passes,
        )

        for training in (True, False):
            with self.subTest(training=training), torch.set_grad_enabled(training):
                gm = make_fx(fn, tracing_mode="fake")(*self.args)
                before = counters["inductor"]["npu_repeat_index"]
                run_register_post_custom_passes(gm.graph)
                hits = counters["inductor"]["npu_repeat_index"] - before
                self.assertEqual(hits, 0 if training else 1)
                gm.graph.lint()
                gm.recompile()
                torch.testing.assert_close(gm(*self.args), fn(*self.args), check_stride=True)

    def test_unknown_size_and_metadata(self):
        def fn(x, aux, w, c):
            return x[torch.repeat_interleave(c, output_size=1024)] * w

        for variant in ("unknown_size", "keyword_counts", "missing_meta"):
            with self.subTest(variant=variant), torch.no_grad():
                gm = make_fx(fn, tracing_mode="fake")(*self.args)
                ids = next(n for n in gm.graph.nodes if n.target == aten.repeat_interleave.Tensor)
                if variant == "unknown_size":
                    ids.kwargs = {}
                elif variant == "keyword_counts":
                    ids.kwargs = {"repeats": ids.args[0], "output_size": 1024}
                    ids.args = ()
                else:
                    ids.meta.pop("val")
                before = str(gm.graph)
                repeat_index_pass(gm.graph)
                self.assertEqual(str(gm.graph), before)
                gm.graph.lint()
                gm.recompile()
                torch.testing.assert_close(gm(*self.args), fn(*self.args), check_stride=True)

    def test_rejected_graph_compiles(self):
        def fn(x, aux, w, c, residual):
            ids = torch.repeat_interleave(c, output_size=1024)
            y = x[ids]
            return y, y + residual, (aux > 0)[ids]

        residual = torch.randn(1024, 1, 1, device="npu")
        args = (*self.args, residual)
        self.check_graph(fn, 0, args)
        with torch.no_grad():
            hits = counters["inductor"]["npu_repeat_index"]
            actual = torch.compile(fn, fullgraph=True)(*args)
            self.assertEqual(counters["inductor"]["npu_repeat_index"], hits)
            torch.testing.assert_close(actual, fn(*args), atol=0, rtol=0, check_stride=True)

    def test_compile(self):
        def fn(x, aux, w, c):
            ids = torch.repeat_interleave(c, output_size=1024)
            return cast(x[ids] + aux[ids], torch.bfloat16), (x > 0)[ids]

        with torch.no_grad():
            compiled = torch.compile(fn, fullgraph=True)
            before = counters["stats"]["unique_graphs"]
            for counts in (self.counts, self.counts.flip([0]), self.counts):
                args = (*self.args[:3], counts)
                torch.testing.assert_close(compiled(*args), fn(*args), atol=0, rtol=0, check_stride=True)
            self.assertEqual(counters["stats"]["unique_graphs"] - before, 1)


if __name__ == "__main__":
    unittest.main()
