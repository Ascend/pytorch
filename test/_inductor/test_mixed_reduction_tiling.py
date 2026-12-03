"""Host-only checks for axis-aware tiling dtype selection."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy
import torch
from torch._inductor.virtualized import V

from torch_npu._inductor import config
from torch_npu._inductor.codegen.triton import (
    DisableReduction,
    EnableReduction,
    NPUIndexTritonKernel,
)
from torch_npu._inductor.codegen.triton_utils import NPUKernelType
from torch_npu._inductor.runtime.tile_generator import TileGenerator


AXIS_SYMBOL = sympy.Symbol("x")
AXIS_PARENT = object()
AXIS = SimpleNamespace(symbol=lambda: AXIS_SYMBOL, parent=AXIS_PARENT)


def select_dtype(
    dtypes, keys=None, range_nodes=None, removed_nodes=None,
    axis=AXIS, include_markers=False,
):
    keys = [AXIS_SYMBOL] * len(dtypes) if keys is None else keys
    buffers = {f"buf{i}": dtype for i, dtype in enumerate(dtypes)}
    nodes = [
        SimpleNamespace(
            node=SimpleNamespace(name=name),
            _body=SimpleNamespace(indexing_map={key: key}),
        )
        for name, key in zip(buffers, keys)
    ]
    if include_markers:
        nodes = [EnableReduction, *nodes[:1], DisableReduction, *nodes[1:]]
    kernel = SimpleNamespace(
        node_schedule=nodes,
        range_tree_nodes=range_nodes or {},
        range_tree_nodes_removed=removed_nodes or {},
    )
    with V.set_graph_handler(SimpleNamespace(get_dtype=buffers.__getitem__)):
        return NPUIndexTritonKernel.get_axis_dtype(kernel, axis)


def related_dim():
    return SimpleNamespace(parent=AXIS_PARENT)


class TestAxisTilingDtype(unittest.TestCase):
    def test_all_direct_matches_contribute_regardless_of_order(self):
        cases = [
            ([torch.bool, torch.float16, torch.float32], torch.float32),
            ([torch.int8, torch.int16, torch.bool], torch.int16),
            ([torch.bfloat16, torch.int32], torch.int32),
            ([torch.bool, torch.float16], torch.float16),
            ([torch.bool, torch.bfloat16], torch.bfloat16),
        ]
        for dtypes, expected in cases:
            for order in (dtypes, list(reversed(dtypes))):
                with self.subTest(dtypes=order):
                    self.assertEqual(select_dtype(order), expected)

    def test_64bit_nodes_do_not_dominate_matched_nodes(self):
        for wide in (torch.int64, torch.float64, torch.uint64, torch.complex64):
            for dtypes in ([wide, torch.float16], [torch.float16, wide]):
                with self.subTest(dtypes=dtypes):
                    self.assertEqual(select_dtype(dtypes), torch.float16)
        self.assertEqual(select_dtype([torch.int64, torch.bool]), torch.bool)

    def test_all_matched_nodes_64bit_fall_back_to_float32(self):
        for dtypes in ([torch.int64], [torch.float64], [torch.int64, torch.float64]):
            with self.subTest(dtypes=dtypes):
                self.assertEqual(select_dtype(dtypes), torch.float32)

    def test_unrelated_wider_node_does_not_override_direct_match(self):
        other = sympy.Symbol("other")
        self.assertEqual(
            select_dtype([torch.float32, torch.float16], keys=[other, AXIS_SYMBOL]),
            torch.float16,
        )

    def test_parent_fallback_collects_all_matching_nodes(self):
        q, r = sympy.symbols("q r")
        self.assertEqual(
            select_dtype(
                [torch.bool, torch.float32], keys=[q, r],
                range_nodes={q: related_dim(), r: related_dim()},
            ),
            torch.float32,
        )

    def test_parent_fallback_excludes_unrelated_parent(self):
        q, r = sympy.symbols("q r")
        self.assertEqual(
            select_dtype(
                [torch.float32, torch.float16], keys=[q, r],
                range_nodes={q: SimpleNamespace(parent=object()), r: related_dim()},
            ),
            torch.float16,
        )

    def test_parent_fallback_uses_removed_axis_records(self):
        q = sympy.Symbol("q")
        self.assertEqual(
            select_dtype([torch.float32], keys=[q], removed_nodes={q: related_dim()}),
            torch.float32,
        )

    def test_parent_fallback_handles_expression_free_symbols(self):
        q = sympy.Symbol("q")
        self.assertEqual(
            select_dtype(
                [torch.bool, torch.float32], keys=[197 * q + 1, q + 3],
                range_nodes={q: related_dim()},
            ),
            torch.float32,
        )

    def test_direct_matches_keep_priority_over_parent_fallback(self):
        q = sympy.Symbol("q")
        self.assertEqual(
            select_dtype(
                [torch.float16, torch.float32], keys=[AXIS_SYMBOL, q],
                range_nodes={q: related_dim()},
            ),
            torch.float16,
        )

    def test_64bit_direct_matches_do_not_switch_to_parent_stage(self):
        q = sympy.Symbol("q")
        self.assertEqual(
            select_dtype(
                [torch.int64, torch.float16], keys=[AXIS_SYMBOL, q],
                range_nodes={q: related_dim()},
            ),
            torch.float32,
        )

    def test_control_markers_do_not_stop_matching_nodes(self):
        self.assertEqual(
            select_dtype([torch.bool, torch.float32], include_markers=True),
            torch.float32,
        )

    def test_boolean_only_matches_keep_boolean_estimate(self):
        self.assertEqual(select_dtype([torch.bool, torch.bool]), torch.bool)

    def test_no_matches_keep_original_none_result(self):
        q = sympy.Symbol("q")
        self.assertIsNone(select_dtype([], include_markers=True))
        self.assertIsNone(select_dtype([torch.float32], keys=[q]))
        self.assertIsNone(select_dtype(
            [torch.float32], keys=[q],
            range_nodes={q: SimpleNamespace(parent=object())},
        ))

    def test_missing_axis_keeps_original_none_result(self):
        self.assertIsNone(select_dtype([torch.float32], axis=None))

    def test_beit_query_axis_remains_tileable(self):
        dtype = select_dtype([torch.bool, torch.float32, torch.float32])
        with patch.object(config, "_get_core_nums", return_value=(None, 1, 56)):
            generator = TileGenerator(
                [8, 12, 197, 197], ["z0", "y1", "x2", "r3"],
                [0, 1, 2, 3], [], [0, 1], {1, 2, 3}, True,
                dtype, NPUKernelType.SIMT_TEMPLATE, input_ptr_num=3,
            )
            self.assertNotIn(2, generator.no_loop_axis)
            candidates = generator.descend_split_tiling()
        self.assertTrue(candidates)
        self.assertTrue(any(c.kwargs["X2BLOCK_SUB"] < 197 for c in candidates))


if __name__ == "__main__":
    unittest.main()
