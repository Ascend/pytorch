import contextlib
import unittest
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

import torch_npu
import torch_npu._inductor  # noqa: F401 - initialize the NPU Inductor backend
from torch_npu._inductor import config as npu_config
from torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass import (
    INDEXED_SLICE_CONCAT_TARGET,
    MULTI_SLICE_CONCAT_TARGET,
    cat_cast_pass as rewrite,
    fold_cat,
    indexed_slice_concat_table_pass,
    multi_slice_concat_pass,
)
from torch_npu._inductor.fx_passes.ascend_custom_passes.register_custom_pass import (
    ASCEND_CUSTOME_PASS_REGISTER,
)
from torch_npu._inductor.fx_passes.utils.fx_pass_level import PassType

CAT = torch.ops.aten.cat.default
CAST = torch.ops.prims.convert_element_type.default


def pattern(x, y, *, explicit=False, nested=False, dim=1):
    parts = [x[:, i : i + 1] for i in (9, 1, 9, 4, 15)]
    if explicit:
        parts = [p.float() for p in parts]
    if nested:
        parts = [torch.cat(parts, dim)]
    return torch.cat(parts + [y], dim)


def trace(fn, rows=7, dtype=torch.bfloat16, device="npu"):
    with FakeTensorMode():
        x = torch.empty(rows, 19, dtype=dtype, device=device)
        y = torch.empty(rows, 1, device=device)
        gm = make_fx(lambda a, b: fn(a, b))(x, y)
    # make_fx includes identity row slices; post-grad normally removes these.
    for node in list(gm.graph.nodes):
        if node.target == torch.ops.aten.slice.Tensor and node.args[1] == 0:
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)
    gm.recompile()
    return gm


def count(gm, target):
    return sum(n.target == target for n in gm.graph.nodes)


class TestGraph(unittest.TestCase):
    def check(self, fn, expected_casts=1, rows=7):
        gm = trace(fn, rows)
        x = torch.randn(rows, 19).bfloat16()
        # Include Inf, NaN and signed zero in selected columns.
        if rows:
            x[0, 9], x[0, 1] = float("inf"), float("nan")
            x[0, 4], x[0, 15] = -0.0, -float("inf")
        y = torch.randn(rows, 1)
        expected = gm(x, y)
        rewrite(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(count(gm, CAST), expected_casts)
        actual = gm(x, y)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        self.assertTrue(torch.equal(torch.signbit(actual), torch.signbit(expected)))
        code = gm.code
        rewrite(gm.graph)
        gm.recompile()
        self.assertEqual(gm.code, code)
        return gm

    def test_fake_failure_keeps_original_graph(self):
        from torch_npu._inductor.fx_passes.ascend_custom_passes import ascend_graph_pass as passes

        gm = trace(pattern)
        args = (torch.randn(7, 19).bfloat16(), torch.randn(7, 1))
        expected, before = gm(*args), str(gm.graph)
        with mock.patch.object(FakeTensorMode, "dispatch", side_effect=AssertionError("fake mode mismatch")):
            with self.assertLogs(passes.log.name, level="DEBUG"):
                rewrite(gm.graph)
        self.assertEqual(str(gm.graph), before)
        gm.graph.lint()
        gm.recompile()
        torch.testing.assert_close(gm(*args), expected, rtol=0, atol=0)

    def test_implicit_explicit_nested_and_empty_batch(self):
        for rows in (0, 7, 17):
            for explicit, nested in ((False, False), (True, False), (False, True)):
                with self.subTest(rows=rows, explicit=explicit, nested=nested):
                    self.check(
                        lambda x, y: pattern(
                            x, y, explicit=explicit, nested=nested, dim=-1
                        ),
                        rows=rows,
                    )

    def test_multiple_runs_and_other_users(self):
        def fn(x, y):
            a, b = x[:, 1:2], x[:, 5:7]
            return torch.cat([a, b, y, b, a], 1), a.float(), torch.cat([a, b], 1)

        gm = trace(fn)
        x, y = torch.randn(7, 19).bfloat16(), torch.randn(7, 1)
        expected = gm(x, y)
        rewrite(gm.graph)
        gm.recompile()
        self.assertEqual(count(gm, CAST), 2)
        torch.testing.assert_close(gm(x, y), expected, rtol=0, atol=0)

    def test_misses(self):
        cases = [
            (lambda x, y: pattern(x, y), torch.bfloat16, "cpu"),
            (lambda x, y: torch.cat([x[:, 1:2], y], 1), torch.bfloat16, "npu"),
            (lambda x, y: torch.cat([x[:, 1:2], x[:, 2:3]], 1), torch.bfloat16, "npu"),
            (
                lambda x, y: torch.cat([x[:, 3:3], x[:, 3:3], y], 1),
                torch.bfloat16,
                "npu",
            ),
        ]
        for fn, dtype, device in cases:
            with self.subTest(dtype=dtype, device=device, fn=fn):
                gm = trace(fn, dtype=dtype, device=device)
                before = gm.code
                rewrite(gm.graph)
                gm.recompile()
                self.assertEqual(gm.code, before)

    def test_missing_meta_and_mutation(self):
        for mutation in (False, True):
            gm = trace(pattern)
            if mutation:
                x = next(iter(gm.graph.nodes))
                output = next(n for n in gm.graph.nodes if n.op == "output")
                with gm.graph.inserting_before(output):
                    gm.graph.call_function(torch.ops.aten.add_.Tensor, (x, 1))
            else:
                for n in gm.graph.nodes:
                    if n.target == CAT:
                        n.meta.clear()
            gm.recompile()
            before = gm.code
            rewrite(gm.graph)
            gm.recompile()
            self.assertEqual(gm.code, before)

    def test_composition_and_registration_order(self):
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                gm = self.check(pattern)
                indexed_slice_concat_table_pass(gm.graph)
                multi_slice_concat_pass(
                    gm.graph, max_segments=64, aclnn_copy_free_inputs=0,
                    indexed_same_source=indexed,
                )
                self.assertEqual(count(gm, MULTI_SLICE_CONCAT_TARGET), int(not indexed))
                self.assertEqual(count(gm, INDEXED_SLICE_CONCAT_TARGET), int(indexed))
                self.assertEqual(count(gm, CAST), 1)
        names = [
            fn.__name__
            for levels in ASCEND_CUSTOME_PASS_REGISTER.values()
            for fns in levels.values()
            for fn in fns
        ]
        self.assertEqual(rewrite.__name__ in names, npu_config.is_ascend950)
        if npu_config.is_ascend950:
            self.assertLess(
                names.index(rewrite.__name__),
                names.index(multi_slice_concat_pass.__name__),
            )

    def test_large_run_multiple_sources_and_chunking(self):
        def fn(x, z):
            parts = [
                torch.ops.aten.slice.Tensor(x if i % 2 else z, 1, i % 17, i % 17 + 1)
                for i in range(645)
            ]
            return torch.cat(parts + [x[:, :1].float()], 1)

        with FakeTensorMode():
            x = torch.empty(7, 19, dtype=torch.bfloat16, device="npu")
            gm = make_fx(fn)(x, x.clone())
        x, z = torch.randn(7, 19).bfloat16(), torch.randn(7, 19).bfloat16()
        expected = gm(x, z)
        rewrite(gm.graph)
        self.assertEqual(count(gm, CAST), 1)
        indexed_slice_concat_table_pass(gm.graph)
        multi_slice_concat_pass(gm.graph, max_segments=64, aclnn_copy_free_inputs=0)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(count(gm, MULTI_SLICE_CONCAT_TARGET), 11)
        torch.testing.assert_close(gm(x, z), expected, rtol=0, atol=0)

    @unittest.skipUnless(npu_config.is_ascend950, "cat_cast_pass requires Ascend950")
    def test_pass_switch_changes_fx_cache_key(self):
        from torch_npu._inductor.fx_passes.graph_match_pass import AscendCustomPostPass

        enabled_key = AscendCustomPostPass().uuid()
        with spy_pass():
            self.assertNotEqual(enabled_key, AscendCustomPostPass().uuid())
        self.assertEqual(enabled_key, AscendCustomPostPass().uuid())

    def test_fold_cat_cannot_remove_cast_barrier(self):
        gm = trace(lambda x, y: pattern(x, y, nested=True))
        self.assertEqual(count(gm, CAT), 2)
        fold_cat(gm.graph)
        self.assertEqual(count(gm, CAT), 1)
        rewrite(gm.graph)
        self.assertEqual(count(gm, CAST), 1)
        gm.recompile()
        packed_code = gm.code
        fold_cat(gm.graph)
        gm.recompile()
        self.assertEqual(gm.code, packed_code)

    def test_index_clone_run_packs_under_one_cast(self):
        # Board shape: wide f32 beside a cloned slice and a same-dtype nested cat of
        # aten.index gathers. Without packing, aten.cat casts each narrow input;
        # with packing there is one convert after one cat.
        def fn(table, col0, col1, col2, col3, wide, idx):
            clone = table[:, 3:7].clone()
            gathers = [
                torch.ops.aten.index.Tensor(col, [idx])
                for col in (col0, col1, col2, col3)
            ]
            return torch.cat([wide, torch.cat([clone] + gathers, 1)], 1)

        with FakeTensorMode():
            table = torch.empty(7, 19, dtype=torch.float16, device="npu")
            cols = [torch.empty(7, 2, dtype=torch.float16, device="npu") for _ in range(4)]
            wide = torch.empty(7, 5, dtype=torch.float32, device="npu")
            idx = torch.empty(7, dtype=torch.int64, device="npu")
            gm = make_fx(fn)(table, *cols, wide, idx)
        table = torch.randn(7, 19, dtype=torch.float16)
        cols = [torch.randn(7, 2, dtype=torch.float16) for _ in range(4)]
        wide = torch.randn(7, 5, dtype=torch.float32)
        idx = torch.randint(0, 7, (7,), dtype=torch.int64)
        expected = gm(table, *cols, wide, idx)
        rewrite(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(count(gm, CAST), 1)
        cast = next(n for n in gm.graph.nodes if n.target == CAST)
        self.assertEqual(cast.args[0].target, CAT)
        torch.testing.assert_close(
            gm(table, *cols, wide, idx), expected, rtol=0, atol=0
        )
        before = gm.code
        fold_cat(gm.graph)
        gm.recompile()
        self.assertEqual(gm.code, before)

    @unittest.skipUnless(npu_config.is_ascend950, "cat_cast_pass requires Ascend950")
    def test_cat_cast_runs_before_fold_cat(self):
        names = [
            fn.__name__
            for level in sorted(ASCEND_CUSTOME_PASS_REGISTER[PassType.POST])
            for fn in ASCEND_CUSTOME_PASS_REGISTER[PassType.POST][level]
        ]
        self.assertLess(names.index(rewrite.__name__), names.index(fold_cat.__name__))


@contextlib.contextmanager
def spy_pass():
    seen, originals = [], []

    def spy(graph):
        rewrite(graph)
        seen.extend(
            n for n in graph.nodes if n.target == CAST and n.args[0].target == CAT
        )

    spy.ignore_inference_check = rewrite.ignore_inference_check
    for levels in ASCEND_CUSTOME_PASS_REGISTER.values():
        for level, fns in levels.items():
            originals.append((levels, level, fns))
            levels[level] = [spy if fn is rewrite else fn for fn in fns]
    try:
        yield seen
    finally:
        for levels, level, fns in originals:
            levels[level] = fns


@unittest.skipUnless(npu_config.is_ascend950, "cat_cast_pass requires Ascend950")
class TestCompile(unittest.TestCase):
    def test_dynamic_batch_inference(self):
        torch._dynamo.reset()
        with torch.no_grad(), spy_pass() as seen:
            compiled = torch.compile(pattern, fullgraph=True, dynamic=True)
            for rows in (7, 17):
                x = torch.randn(rows, 19, device="npu", dtype=torch.bfloat16)
                y = torch.randn(rows, 1, device="npu")
                torch._dynamo.mark_static(x, 1)
                expected = pattern(x, y)
                actual = compiled(x, y)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(seen, "compiled graph must actually hit the pass")


class TestGeneralizedGraph(unittest.TestCase):
    def verify(
        self, shape, cat_dim, source_dtype, output_dtype, explicit, slice_dim=None
    ):
        axis = cat_dim % len(shape)
        slice_axis = axis if slice_dim is None else slice_dim
        y_shape = list(shape)
        y_shape[axis] = 1
        if slice_axis != axis:
            y_shape[slice_axis] = 1

        def fn(x, y):
            parts = [
                torch.ops.aten.slice.Tensor(x, slice_axis, i, i + 1) for i in (3, 1, 3)
            ]
            if explicit:
                parts = [p.to(output_dtype) for p in parts]
            return torch.cat(parts + [y], cat_dim)

        with FakeTensorMode():
            gm = make_fx(fn)(
                torch.empty(shape, dtype=source_dtype, device="npu"),
                torch.empty(y_shape, dtype=output_dtype, device="npu"),
            )
        x = torch.randn(shape).to(source_dtype)
        y = torch.randn(y_shape).to(output_dtype)
        if source_dtype.is_floating_point:
            x.flatten()[:4] = torch.tensor(
                [float("nan"), float("inf"), -0.0, -float("inf")]
            )
        expected = gm(x, y)
        before = gm.code
        rewrite(gm.graph)
        gm.graph.lint()
        gm.recompile()
        if source_dtype.itemsize < output_dtype.itemsize:
            self.assertEqual(count(gm, CAST), 1)
        else:
            self.assertEqual(gm.code, before)
        actual = gm(x, y)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        self.assertTrue(torch.equal(torch.signbit(actual), torch.signbit(expected)))
        code = gm.code
        rewrite(gm.graph)
        gm.recompile()
        self.assertEqual(gm.code, code)

    def test_floating_conversion_pairs_respect_itemsize(self):
        dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        for src in dtypes:
            for dst in dtypes:
                if src == dst:
                    continue
                for explicit in (True, False):
                    if not explicit and torch.promote_types(src, dst) != dst:
                        continue
                    with self.subTest(src=src, dst=dst, explicit=explicit):
                        self.verify((5, 7), 1, src, dst, explicit)

    def test_integer_widening(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                self.verify((5, 7), 1, torch.int8, torch.int32, explicit)

    def test_rank_one_to_four_and_every_concat_axis(self):
        for shape in ((7,), (5, 7), (5, 6, 7), (5, 6, 7, 8)):
            for axis in range(len(shape)):
                for dim in (axis, axis - len(shape)):
                    with self.subTest(shape=shape, dim=dim):
                        self.verify(shape, dim, torch.float16, torch.float32, False)
        # A slice along a different axis is also a valid same-dtype concat input.
        self.verify((5, 6, 7), 2, torch.bfloat16, torch.float32, True, slice_dim=1)

    def test_source_dtype_changes_split_runs(self):
        def fn(a, b, c):
            parts = [
                a[:, :1].float(),
                a[:, 1:2].float(),
                b[:, :1].float(),
                b[:, 1:2].float(),
            ]
            return torch.cat(parts + [c], 1)

        with FakeTensorMode():
            gm = make_fx(fn)(
                torch.empty(5, 7, device="npu", dtype=torch.bfloat16),
                torch.empty(5, 7, device="npu", dtype=torch.float16),
                torch.empty(5, 1, device="npu"),
            )
        # Remove identity row slices as the post-grad pipeline does.
        for n in list(gm.graph.nodes):
            if n.target == torch.ops.aten.slice.Tensor and n.args[1] == 0:
                n.replace_all_uses_with(n.args[0])
                gm.graph.erase_node(n)
        gm.recompile()
        inputs = (
            torch.randn(5, 7).bfloat16(),
            torch.randn(5, 7).half(),
            torch.randn(5, 1),
        )
        expected = gm(*inputs)
        rewrite(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(count(gm, CAST), 2)
        torch.testing.assert_close(gm(*inputs), expected, rtol=0, atol=0)

    def test_cross_kind_and_device_copy_are_left_unchanged(self):
        for dtype in (torch.int32, torch.int64, torch.bool, torch.complex64):
            gm = trace(pattern, dtype=dtype)
            before = gm.code
            rewrite(gm.graph)
            gm.recompile()
            self.assertEqual(before, gm.code)
        gm = trace(lambda x, y: pattern(x, y, explicit=True))
        for n in gm.graph.nodes:
            if n.target == torch.ops.aten._to_copy.default:
                n.kwargs = dict(n.kwargs, non_blocking=True)
        gm.recompile()
        before = gm.code
        rewrite(gm.graph)
        gm.recompile()
        self.assertEqual(before, gm.code)


@unittest.skipUnless(npu_config.is_ascend950, "cat_cast_pass requires Ascend950")
class TestGeneralizedCompile(unittest.TestCase):
    def test_rank_three_widening(self):
        for source_dtype, output_dtype in (
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
        ):

            def fn(x, y):
                parts = [x.narrow(1, i, 1).to(output_dtype) for i in (3, 1, 3)]
                return torch.cat(parts + [y], 1)

            torch._dynamo.reset()
            with torch.no_grad(), spy_pass() as seen:
                compiled = torch.compile(fn, fullgraph=True, dynamic=True)
                for rows in (5, 9):
                    x = torch.randn(rows, 7, 3, device="npu", dtype=source_dtype)
                    y = torch.randn(rows, 1, 3, device="npu", dtype=output_dtype)
                    torch._dynamo.mark_static(x, 1)
                    expected, actual = fn(x, y), compiled(x, y)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(seen, "generalized compiled graph must hit the pass")


if __name__ == "__main__":
    unittest.main()
