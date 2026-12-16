import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from torch_npu._inductor.fx_passes.ascend_custom_passes import ascend_graph_pass as passes


CAT = torch.ops.aten.cat.default
MEAN = torch.ops.aten.mean.dim
CAST = torch.ops.prims.convert_element_type.default


def segmented_pool(*inputs, reduce=lambda tensor: tensor.mean(2)):
    packed = torch.cat([x[..., 1:] for x in inputs], dim=-1)
    batch, _, width = packed.shape
    return torch.cat([
        packed[:, :4],
        reduce(packed[:, 4:16].view(batch, 6, 2, width)),
        reduce(packed[:, 16:24].view(batch, 2, 4, width)),
    ], dim=1)


def trace_npu(fn, *inputs):
    # Trace on fake NPU inputs and execute the rewritten graph on CPU.
    with FakeTensorMode():
        args = [
            torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device='npu:0')
            for x in inputs
        ]
        return make_fx(fn)(*args)


class TestCatReduceCat(unittest.TestCase):
    def setUp(self):
        self.inputs = tuple(torch.arange(2 * 24 * (c + 1), dtype=torch.float32)
                            .view(2, 24, c + 1).remainder(17) / 8 for c in (5, 2, 9))

    def test_no_cast_and_multiple_consumers(self):
        def fn(*inputs):
            pooled = segmented_pool(*inputs)
            return pooled, pooled.bfloat16()

        for fn_under_test in (segmented_pool, fn):
            with self.subTest(fn=fn_under_test.__name__):
                gm = trace_npu(fn_under_test, *self.inputs)
                expect = gm(*self.inputs)
                passes.cat_reduce_cat_pass(gm.graph)
                gm.graph.lint()
                gm.recompile()
                torch.testing.assert_close(gm(*self.inputs), expect, rtol=0, atol=0, check_stride=True)
                self.assertEqual(sum(n.target == MEAN for n in gm.graph.nodes), 2 * len(self.inputs))
                self.assertFalse(any(n.target == CAT and n.meta['val'].shape[1] == 24
                                     for n in gm.graph.nodes))
                after = str(gm.graph)
                passes.cat_reduce_cat_pass(gm.graph)
                self.assertEqual(str(gm.graph), after)

    def test_window_reduction_overloads_preserve_fp32_values(self):
        reducers = (
            (MEAN, lambda tensor: tensor.mean(dim=-2)),
            (torch.ops.aten.sum.dim_IntList, lambda tensor: tensor.sum(dim=[2], dtype=torch.float32)),
            (torch.ops.aten.amax.default, lambda tensor: tensor.amax(dim=[2])),
            (torch.ops.aten.amin.default, lambda tensor: tensor.amin(dim=[2])),
            (torch.ops.aten.prod.dim_int, lambda tensor: tensor.prod(dim=2, dtype=torch.float32)),
        )
        self.inputs[0][0, 4, 1] = float('nan')
        self.inputs[1][0, 16, 1] = float('inf')
        for op, reduction in reducers:
            with self.subTest(reduction=op):
                gm = trace_npu(lambda *xs: CAST(segmented_pool(*xs, reduce=reduction), torch.bfloat16),
                               *self.inputs)
                expect = gm(*self.inputs)
                passes.cat_reduce_cat_pass(gm.graph)
                passes.cat_cast_pass(gm.graph)
                reduced = [n for n in gm.graph.nodes if n.target == op]
                self.assertEqual(len(reduced), 6)
                self.assertTrue(all(n.meta['val'].dtype == torch.float32 for n in reduced))
                self.assertTrue(all(next(iter(n.users)).target == CAST for n in reduced))
                gm.graph.lint()
                gm.recompile()
                torch.testing.assert_close(gm(*self.inputs), expect, rtol=0, atol=0, equal_nan=True)

    def test_reduction_window_size(self):
        for window in (1, 9, 16):
            with self.subTest(window=window):
                def fn(*inputs):
                    pack = torch.cat(inputs, dim=-1)
                    part = pack[:, 4:4 + window].view(2, 1, window, pack.shape[-1])
                    return torch.cat([pack[:, :4], part.mean(2)], dim=1)

                gm = trace_npu(fn, *self.inputs)
                passes.cat_reduce_cat_pass(gm.graph)
                gm.graph.lint()
                gm.recompile()
                self.assertEqual(sum(n.target == MEAN for n in gm.graph.nodes),
                                 1 if window == 1 else len(self.inputs))
                torch.testing.assert_close(gm(*self.inputs), fn(*self.inputs), rtol=0, atol=0, check_stride=True)

    def test_inferred_rows_and_window(self):
        def fn(*inputs):
            pack = torch.cat(inputs, dim=-1)
            batch, _, width = pack.shape
            return torch.cat([
                pack[:, :4],
                pack[:, 4:16].view(batch, -1, 2, width).mean(2),
                pack[:, 16:24].reshape(batch, 2, -1, width).mean(2),
            ], dim=1)

        gm = trace_npu(fn, *self.inputs)
        passes.cat_reduce_cat_pass(gm.graph)
        gm.graph.lint()
        gm.recompile()
        self.assertEqual(sum(n.target == MEAN for n in gm.graph.nodes), 2 * len(self.inputs))
        torch.testing.assert_close(gm(*self.inputs), fn(*self.inputs), rtol=0, atol=0, check_stride=True)

    def test_pack_external_user_is_preserved(self):
        def fn(a, b, c):
            pack = torch.cat([a[..., 1:], b[..., 1:], c[..., 1:]], dim=2)
            mean = pack[:, 4:16].view(2, 6, 2, 16).mean(2)
            return torch.cat([pack[:, :4], mean], dim=1), pack

        gm = trace_npu(fn, *self.inputs)
        before = str(gm.graph)
        passes.cat_reduce_cat_pass(gm.graph)
        self.assertEqual(str(gm.graph), before)

    def test_reshape_mixing_channels_is_rejected(self):
        def fn(a, b, c):
            pack = torch.cat([a[..., 1:], b[..., 1:], c[..., 1:]], dim=2)
            mixed = pack[:, 4:12].view(2, 8, 2, 8).mean(2)
            return torch.cat([pack[:, :4, :8], mixed], dim=1)

        gm = trace_npu(fn, *self.inputs)
        before = str(gm.graph)
        passes.cat_reduce_cat_pass(gm.graph)
        self.assertEqual(str(gm.graph), before)


class TestCatCast(unittest.TestCase):
    def test_narrowing_after_arbitrary_producers(self):
        def fn(x, y):
            return CAST(torch.cat([x, y.relu(), x], dim=1), torch.bfloat16)

        inputs = (torch.randn(2, 3), torch.randn(2, 4))
        gm = trace_npu(fn, *inputs)
        passes.cat_cast_pass(gm.graph)
        gm.graph.lint()
        gm.recompile()
        cat = next(n for n in gm.graph.nodes if n.target == CAT)
        first, second, third = cat.args[0]
        self.assertIs(first, third)
        self.assertEqual(first.target, CAST)
        self.assertEqual(first.args[0].op, 'placeholder')
        self.assertEqual(second.target, CAST)
        self.assertEqual(second.args[0].target, torch.ops.aten.relu.default)
        torch.testing.assert_close(gm(*inputs), fn(*inputs), rtol=0, atol=0, check_stride=True)

    def test_narrowing_across_two_cat_levels(self):
        def fn(*xs):
            groups = [torch.cat(xs[i:i + 8], dim=-1) for i in range(0, len(xs), 8)]
            return CAST(torch.cat(groups, dim=0), torch.bfloat16)

        inputs = tuple(torch.randn(2, 3) for _ in range(64))
        gm = trace_npu(fn, *inputs)
        passes.cat_cast_pass(gm.graph)
        gm.graph.lint()
        gm.recompile()
        cats = [n for n in gm.graph.nodes if n.target == CAT]
        self.assertEqual(len(cats), 9)
        self.assertTrue(all(n.meta['val'].dtype == torch.bfloat16 for n in cats))
        torch.testing.assert_close(gm(*inputs), fn(*inputs), rtol=0, atol=0, check_stride=True)

    def test_narrowing_skips_deeper_or_shared_cat(self):
        def three_levels(x, y):
            inner = torch.cat([x, y], dim=1)
            middle = torch.cat([inner, y], dim=1)
            return CAST(torch.cat([middle, x], dim=1), torch.bfloat16)

        def shared_inner(x, y):
            inner = torch.cat([x, y], dim=1)
            return CAST(torch.cat([inner, x], dim=1), torch.bfloat16), inner

        for fn in (three_levels, shared_inner):
            with self.subTest(fn=fn.__name__):
                gm = trace_npu(fn, torch.randn(2, 3), torch.randn(2, 4))
                before = str(gm.graph)
                passes.cat_cast_pass(gm.graph)
                self.assertEqual(str(gm.graph), before)

    def test_narrowing_cast_moves_before_cat(self):
        cases = (
            (torch.float32, torch.float16),
            (torch.float32, torch.bfloat16),
            (torch.float64, torch.float32),
            (torch.int32, torch.int8),
        )
        for source_dtype, target_dtype in cases:
            with self.subTest(source=source_dtype, target=target_dtype):
                def fn(a, b):
                    return CAST(torch.cat((a[:, :2], b[:, 1:]), dim=1), target_dtype)

                inputs = tuple(torch.arange(8).view(2, 4).to(source_dtype) for _ in range(2))
                gm = trace_npu(fn, *inputs)
                passes.cat_cast_pass(gm.graph)
                gm.graph.lint()
                gm.recompile()
                casts = [node for node in gm.graph.nodes if node.target == CAST]
                self.assertEqual(len(casts), 2)
                self.assertTrue(all(node.args[0].target == torch.ops.aten.slice.Tensor for node in casts))
                self.assertTrue(all(node.meta['val'].dtype == target_dtype for node in casts))
                torch.testing.assert_close(gm(*inputs), fn(*inputs), rtol=0, atol=0, check_stride=True)
                after = str(gm.graph)
                passes.cat_cast_pass(gm.graph)
                self.assertEqual(str(gm.graph), after)

    def test_keep_widening_same_width_and_unsupported_casts_after_cat(self):
        for source_dtype, target_dtype in (
            (torch.bfloat16, torch.float32),
            (torch.int8, torch.int32),
            (torch.float16, torch.bfloat16),
            (torch.int16, torch.float32),
            (torch.float16, torch.int32),
            (torch.bool, torch.uint8),
            (torch.int8, torch.bool),
            (torch.complex64, torch.complex128),
            (torch.float32, torch.complex64),
        ):
            with self.subTest(source=source_dtype, target=target_dtype):
                def fn(a, b):
                    return CAST(torch.cat((a[:, :2], b[:, 1:]), dim=1), target_dtype)

                inputs = tuple(torch.ones(2, 4, dtype=source_dtype) for _ in range(2))
                gm = trace_npu(fn, *inputs)
                before = str(gm.graph)
                passes.cat_cast_pass(gm.graph)
                self.assertEqual(str(gm.graph), before)

    def test_narrowing_keeps_mixed_cat_promotion(self):
        def fn(a, b):
            return CAST(torch.cat((a[:, :2], b[:, 1:]), dim=1), torch.float16)

        # Cat first promotes the int64 operand to FP32.
        a = torch.full((2, 4), 2**24 + 1, dtype=torch.int64)
        b = torch.zeros(2, 4, dtype=torch.float32)
        gm = trace_npu(fn, a, b)
        before = str(gm.graph)
        passes.cat_cast_pass(gm.graph)
        self.assertEqual(str(gm.graph), before)

    def test_stops_at_fp32_mean_and_composes(self):
        x = torch.arange(2 * 24 * 6, dtype=torch.float32).view(2, 24, 6) / 32
        y = torch.arange(2 * 24 * 3, dtype=torch.float32).view(2, 24, 3) / 16
        x[0, 5, 1] = float('inf')
        y[0, 21, 1] = float('nan')

        def fn(a, b):
            return CAST(segmented_pool(a, b), torch.bfloat16)

        for pack in (False, True):
            with self.subTest(pack=pack):
                gm = trace_npu(fn, x, y)
                expected = gm(x, y)
                if pack:
                    passes.cat_reduce_cat_pass(gm.graph)
                passes.cat_cast_pass(gm.graph)
                gm.graph.lint()
                gm.recompile()
                torch.testing.assert_close(gm(x, y), expected, rtol=0, atol=0, equal_nan=True)
                casts = [n for n in gm.graph.nodes if n.target == CAST]
                self.assertEqual(len(casts), 6 if pack else 3)
                self.assertTrue(all(n.args[0].target in (MEAN, torch.ops.aten.slice.Tensor) for n in casts))
                self.assertTrue(all(n.meta['val'].dtype == torch.float32
                                    for n in gm.graph.nodes if n.target == MEAN))
                after = str(gm.graph)
                passes.cat_cast_pass(gm.graph)
                self.assertEqual(str(gm.graph), after)

    def test_keep_shared_fp32_pool(self):
        def fn(a, b):
            pool = segmented_pool(a, b)
            return pool, CAST(pool, torch.bfloat16)

        gm = trace_npu(fn, torch.ones(2, 24, 6), torch.ones(2, 24, 3))
        before = str(gm.graph)
        passes.cat_cast_pass(gm.graph)
        self.assertEqual(str(gm.graph), before)


if __name__ == '__main__':
    unittest.main()
