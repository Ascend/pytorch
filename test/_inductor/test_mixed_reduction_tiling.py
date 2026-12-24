"""Host-only checks for axis-aware tiling dtype selection."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy
import torch
from torch._inductor.codegen.simd_kernel_features import NodeScheduleMarker

from torch_npu._inductor import config
from torch_npu._inductor.codegen.triton import (
    DisableReduction,
    EnableReduction,
    NPULinearTritonKernel,
)
from torch_npu._inductor.codegen.triton_utils import NPUKernelType
from torch_npu._inductor.runtime.tile_generator import TileGenerator
from version_mark import runIfVersion


SPATIAL, REDUCTION = sympy.symbols("x r")
AXIS = SimpleNamespace(symbol=lambda: REDUCTION)


def select_dtype(dtypes, ranks=None, axis=AXIS, include_markers=False):
    ranks = [2] * len(dtypes) if ranks is None else ranks
    nodes = [
        SimpleNamespace(
            node=SimpleNamespace(get_dtype=lambda dtype=dtype: dtype),
            _body=SimpleNamespace(var_ranges=dict.fromkeys((SPATIAL, REDUCTION)[:rank], 32)),
        )
        for dtype, rank in zip(dtypes, ranks, strict=True)
    ]
    if include_markers:
        nodes = [EnableReduction, *nodes[:1], DisableReduction, *nodes[1:]]
    kernel = SimpleNamespace(
        _planned_entry_symbols=(SPATIAL, REDUCTION),
        features=SimpleNamespace(scheduler_nodes=lambda: NodeScheduleMarker.only_nodes(nodes)),
    )
    return NPULinearTritonKernel.get_axis_dtype(kernel, axis)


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

    def test_post_reduction_nodes_contribute_only_to_spatial_axis(self):
        dtypes = [torch.float16, torch.float32]
        self.assertEqual(select_dtype(dtypes, ranks=[2, 1]), torch.float16)
        spatial_axis = SimpleNamespace(symbol=lambda: SPATIAL)
        self.assertEqual(select_dtype(dtypes, ranks=[2, 1], axis=spatial_axis), torch.float32)
        self.assertEqual(select_dtype([torch.int64, torch.float16], ranks=[2, 1]), torch.float32)

    def test_control_markers_do_not_stop_matching_nodes(self):
        self.assertEqual(
            select_dtype([torch.bool, torch.float32], include_markers=True),
            torch.float32,
        )

    def test_boolean_only_matches_keep_boolean_estimate(self):
        self.assertEqual(select_dtype([torch.bool, torch.bool]), torch.bool)

    def test_no_matches_keep_original_none_result(self):
        self.assertIsNone(select_dtype([], include_markers=True))
        self.assertIsNone(select_dtype([torch.float32], ranks=[1]))
        unknown_axis = SimpleNamespace(symbol=lambda: sympy.Symbol("unknown"))
        self.assertIsNone(select_dtype([torch.float32], axis=unknown_axis))

    def test_missing_axis_keeps_original_none_result(self):
        self.assertIsNone(select_dtype([torch.float32], axis=None))

    @runIfVersion(max="2.13")
    def test_sub_block_size_is_independent_of_split_candidates(self):
        with patch.object(config, "_get_core_nums", return_value=(None, 1, 56)):
            generator = TileGenerator(
                [32, 64], ["r0", "r1"], [0, 1], [], [], {0, 1}, False, torch.float32,
            )
        self.assertEqual(generator.candidate_blocks, [])
        self.assertEqual(generator.calculate_total_numel(), 32 * 64)
        generator.sub_blocks = [8, 16]
        self.assertEqual(generator.calculate_total_numel(), 8 * 16)
        generator.candidate_blocks.append([32, 64])
        self.assertEqual(generator.calculate_total_numel(), 8 * 16)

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
