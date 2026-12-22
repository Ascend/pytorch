import unittest
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.fx_passes.ascend_custom_passes import ascend_graph_pass as passes
from torch_npu._inductor.fx_passes.ascend_custom_passes.register_custom_pass import (
    ASCEND_CUSTOME_PASS_REGISTER,
)
from torch_npu._inductor.fx_passes.utils.fx_pass_level import PassType


PIPELINE = (
    passes.cat_cast_pass,
    passes.sink_pointwise_cat_pass,
    passes.multi_slice_concat_pass,
)


def mixed_branches(x, bias):
    parts = [torch.ops.aten.slice.Tensor(x, 1, i, i + 2) for i in (0, 3, 6, 9, 12, 15)]
    return torch.cat(
        [p.float() for p in parts[:3]]
        + [p.float().clamp(-1, 1) for p in parts[3:]] + [bias], 1
    )


class TestSliceCatPassComposition(unittest.TestCase):
    def test_registration_order(self):
        names = [fn.__name__ for fns in ASCEND_CUSTOME_PASS_REGISTER[PassType.POST].values()
                 for fn in fns]
        expected = PIPELINE if npu_config.is_ascend950 else ()
        for fn in PIPELINE:
            self.assertEqual(names.count(fn.__name__), int(fn in expected), fn.__name__)
            self.assertEqual(fn.ignore_inference_check, fn is not passes.cat_cast_pass, fn.__name__)
        positions = [names.index(fn.__name__) for fn in expected]
        self.assertEqual(positions, sorted(positions))
        if npu_config.is_ascend950:
            self.assertLess(names.index(passes.cat_reduce_cat_pass.__name__),
                            names.index(passes.cat_cast_pass.__name__))

    def test_mixed_cast_and_clamp_runs(self):
        from torch._inductor import config

        # Match post-grad's cast decomposition while keeping the eager function differentiable.
        decompositions = {
            torch.ops.aten._to_copy.default:
                lambda x, *, dtype: torch.ops.prims.convert_element_type.default(x, dtype),
        }
        x = torch.randn(4, 40, dtype=torch.bfloat16)[:, 1:39:2]
        x[0, :4] = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.])
        inputs = (x, torch.randn(4, 1))
        # Fix MSC's native Cat routing policy; sinking does not use this limit.
        for is_ascend950 in (False, True):
            with self.subTest(is_ascend950=is_ascend950), \
                    patch.object(passes, 'is_ascend950', is_ascend950), \
                    config.patch(max_pointwise_cat_inputs=8):
                with FakeTensorMode():
                    gm = make_fx(mixed_branches, decomposition_table=decompositions)(
                        torch.empty(4, 20, device='npu', dtype=torch.bfloat16),
                        torch.empty(4, 1, device='npu'),
                    )
                expected = gm(*inputs)
                # The indexed route reads a table registered before AOT runs.
                passes.indexed_slice_concat_table_pass(gm.graph)
                for fn in PIPELINE:
                    before = str(gm.graph)
                    fn(gm.graph)
                    gm.graph.lint()
                    expected_change = fn is not passes.multi_slice_concat_pass or is_ascend950
                    self.assertEqual(str(gm.graph) != before, expected_change, fn.__name__)

                def count(target):
                    return sum(n.target is target for n in gm.graph.nodes)

                # Cast packing and sinking each leave a complete three-input Cat.
                # Non-950 keeps these native; 950 uses the indexed route instead.
                self.assertEqual(count(passes.INDEXED_SLICE_CONCAT_TARGET), 2 if is_ascend950 else 0)
                self.assertEqual(count(passes.MULTI_SLICE_CONCAT_TARGET), 0)
                self.assertEqual(count(torch.ops.aten.cat.default), 1 if is_ascend950 else 3)
                self.assertEqual(count(torch.ops.prims.convert_element_type.default), 2)
                self.assertEqual(count(torch.ops.aten.clamp.default), 1)
                gm.recompile()
                actual = gm(*inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                zeros = expected == 0
                self.assertTrue(torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros])))
                before = str(gm.graph)
                for fn in PIPELINE:
                    fn(gm.graph)
                gm.graph.lint()
                self.assertEqual(str(gm.graph), before)

    @patch.object(passes, 'is_ascend950', True)
    def test_narrowing_cast_allows_pointwise_sink(self):
        cast = torch.ops.prims.convert_element_type.default

        def fn(x):
            parts = [torch.ops.aten.slice.Tensor(x, 1, i, i + 2).neg() for i in range(0, 64, 4)]
            return cast(torch.cat(parts, 1), torch.bfloat16)

        with FakeTensorMode():
            gm = make_fx(fn)(torch.empty(4, 64, device='npu'))
        passes.indexed_slice_concat_table_pass(gm.graph)
        for rewrite in PIPELINE:
            rewrite(gm.graph)
            gm.graph.lint()
            if rewrite is passes.cat_cast_pass:
                self.assertEqual(sum(n.target is cast for n in gm.graph.nodes), 16)

        self.assertEqual([n.target for n in gm.graph.nodes if n.op == 'call_function'],
                         [passes.INDEXED_SLICE_CONCAT_TARGET, torch.ops.aten.neg.default, cast])
        gm.recompile()
        x = torch.randn(4, 64)
        torch.testing.assert_close(gm(x), fn(x), rtol=0, atol=0, check_stride=True)

    def test_intermediate_rounding_is_preserved(self):
        def fn(x):
            return torch.cat([x[:, i:i + 2].bfloat16().abs().float()
                              for i in (0, 3, 6)], 1)

        with FakeTensorMode():
            gm = make_fx(fn)(torch.empty(4, 20, device='npu'))
        before = str(gm.graph)
        for rewrite in PIPELINE:
            rewrite(gm.graph)
        gm.graph.lint()
        self.assertEqual(str(gm.graph), before)


if __name__ == '__main__':
    unittest.main()
