"""Arithmetic checks for combo split boundaries; NPU accuracy is tested separately."""
import copy
import unittest
from itertools import product
from unittest.mock import patch

import torch

from torch_npu._inductor import config
from torch_npu._inductor.runtime.combo_subkernel_autotune import (
    Config, _budget_launch, _global_combinations, config_from_dict, config_to_dict,
)
from torch_npu._inductor.runtime.combo_tile_generator import ComboTileGenerator
from torch_npu._inductor.runtime.tile_generator import aligned_numel_32byte


def subkernel(extent, inner=128, persistent=False):
    return {
        'axis_names': ['x0', 'r0' if persistent else 'x1'],
        'size_hints': {'x0': extent, 'r0' if persistent else 'x1': inner},
        'split_axis': [0],
        'tiling_axis': [0, 1],
        'no_loop_axis': [],
        'low_dims': [1],
        'split_axis_dtype': torch.float32,
        'dual_reduction': False,
        'persistent_reduction': persistent,
    }


class TestComboTileGenerator(unittest.TestCase):
    def test_budget_launch_minimizes_subtiles_then_programs(self):
        # A third, non-adjustable split axis consumes two programs.
        seed = Config(dict(XBLOCK=7, YBLOCK=19, XBLOCK_SUB=2, YBLOCK_SUB=3))
        item = dict(local_config=config_to_dict(seed), programs=2)
        extents = {'XBLOCK': 7, 'YBLOCK': 19}

        def score(x, y):
            return ((x + 1) // 2 * ((y + 2) // 3),
                    2 * ((7 + x - 1) // x) * ((19 + y - 1) // y))

        scores = [score(x, y) for x, y in product(range(1, 8), range(1, 20))]
        for budget in range(2, 65):
            with self.subTest(budget=budget):
                result = _budget_launch(item, extents, budget)
                blocks = config_from_dict(result['local_config']).kwargs
                expected = min(pair for pair in scores if pair[1] <= budget)
                self.assertEqual(score(blocks['XBLOCK'], blocks['YBLOCK']), expected)
                self.assertEqual(result['programs'], expected[1])
                self.assertEqual((blocks['XBLOCK_SUB'], blocks['YBLOCK_SUB']), (2, 3))
        self.assertEqual(item['local_config'], config_to_dict(seed))

    def test_budget_keeps_both_measured_ranks_and_their_launches(self):
        pool = [
            dict(local_config=config_to_dict(Config(dict(XBLOCK=64, XBLOCK_SUB=sub))),
                 time_ms=latency, programs=1)
            for sub, latency in ((2, 1.0), (4, 2.0), (8, 3.0))
        ]
        origins = {}
        combos = _global_combinations([pool], 8, [dict(numel=64, runtime_split_extents={'XBLOCK': 64})], origins)
        candidates = [config_from_dict(items[0]['local_config']).kwargs for items in combos]
        for sub in (2, 4):
            self.assertIn({'XBLOCK': 64, 'XBLOCK_SUB': sub}, candidates)
            self.assertIn({'XBLOCK': 8, 'XBLOCK_SUB': sub}, candidates)
        self.assertFalse(any(c['XBLOCK_SUB'] == 8 and c['XBLOCK'] != 64 for c in candidates))

    def setUp(self):
        self.core_count_patch = patch.object(config, '_get_core_nums', return_value=(None, 1, 56))
        self.core_count_patch.start()
        self.addCleanup(self.core_count_patch.stop)

    def test_candidates_fit_wave_budget_and_ignore_subkernel_order(self):
        kernels = [subkernel(x) for x in (555, 423, 111)]
        original = copy.deepcopy(kernels)
        first = ComboTileGenerator(kernels)
        candidates = first.descend_split_tiling()
        self.assertTrue(candidates)
        for candidate in candidates:
            block = candidate.kwargs['X0BLOCK']
            self.assertLessEqual(first.calculate_total_programs([block, 128]),
                                 config.num_vector_core * config.combo_kernel_max_waves)
            self.assertIn('X1BLOCK_SUB', candidate.kwargs)
        second = ComboTileGenerator(list(reversed(kernels)))
        other = second.descend_split_tiling()

        def normalize(values):
            return {tuple(sorted(item.kwargs.items())) for item in values}

        self.assertEqual(normalize(candidates), normalize(other))
        self.assertEqual(kernels, original)

    def test_search_reaches_each_wave_boundary_and_keeps_one_wave_configs(self):
        cores = 8
        kernels = [subkernel(794624, 1), subkernel(3178496, 1)]
        with patch.object(config, "_get_core_nums", return_value=(None, 1, cores)):
            with patch.object(config, "combo_kernel_max_waves", 1):
                one_wave = ComboTileGenerator(copy.deepcopy(kernels)).descend_split_tiling()
            generator = ComboTileGenerator(copy.deepcopy(kernels))
            candidates = generator.descend_split_tiling()

            def key(candidate):
                return (
                    tuple(sorted(candidate.kwargs.items())),
                    candidate.num_warps,
                    candidate.num_stages,
                )

            self.assertLessEqual({key(candidate) for candidate in one_wave},
                                 {key(candidate) for candidate in candidates})
            programs = [
                generator.calculate_total_programs([candidate.kwargs["X0BLOCK"], 1])
                for candidate in candidates
            ]
            self.assertTrue(any(programs_per_wave > cores for programs_per_wave in programs))
            self.assertLessEqual(max(programs), cores * generator.max_waves)
            for waves in range(1, generator.max_waves + 1):
                limit = cores * waves
                with patch.object(generator, "_program_limit", limit):
                    boundary = generator.calcu_last_split_blocks(0)
                aligned_boundary = aligned_numel_32byte(boundary, generator.dtype_bytes)
                self.assertTrue(any(candidate.kwargs["X0BLOCK"] == aligned_boundary for candidate in candidates))
                self.assertLessEqual(generator.calculate_total_programs([aligned_boundary, 1]), limit)
                self.assertLessEqual(generator.calculate_total_programs([boundary, 1]), limit)
                self.assertGreater(generator.calculate_total_programs([boundary - 1, 1]), limit)
            self.assertEqual(generator.max_programs, cores * config.combo_kernel_max_waves)

    def test_full_subblock_is_kept_for_each_retained_split(self):
        kernels = [subkernel(x, 1) for x in (49664, 198656, 297984)]
        for item in kernels:
            item['split_axis_dtype'] = torch.bfloat16
        generator = ComboTileGenerator(kernels)
        candidates = generator.descend_split_tiling()
        minimum = generator.calcu_last_split_blocks(0)
        self.assertTrue(any(
            item.kwargs['X0BLOCK'] > minimum
            and item.kwargs['X0BLOCK_SUB'] >= item.kwargs['X0BLOCK']
            for item in candidates
        ))

    def test_persistent_extent_uses_actual_branch_shapes(self):
        generator = ComboTileGenerator([subkernel(100, 32, True),
                                       subkernel(200, 512, True)])
        self.assertEqual(generator.calculate_config_numel(
            {'X0BLOCK_SUB': 8, 'R0BLOCK_SUB': 1}), 8 * 512)

    def test_mixed_dtype_footprint_uses_common_dtype_units(self):
        kernels = [subkernel(208, 788, True), subkernel(388, 20, True)]
        for small, large, ratio in (
            (torch.float32, torch.int64, 2),
            (torch.float8_e4m3fn, torch.uint64, 8),
        ):
            with self.subTest(small=small, large=large):
                kernels[0]['split_axis_dtype'] = small
                kernels[1]['split_axis_dtype'] = large
                generator = ComboTileGenerator(kernels, input_ptr_num=3)
                self.assertEqual(
                    generator.calculate_config_numel({'X0BLOCK_SUB': 24}),
                    24 * 788 // ratio,
                )

    def test_no_split_subkernel_still_has_one_program(self):
        item = subkernel(1)
        item['split_axis'] = []
        item['split_axis_dtype'] = None
        generator = ComboTileGenerator([item, copy.deepcopy(item)])
        self.assertEqual(generator.calculate_total_programs([1, 128]), 2)
        self.assertTrue(generator.descend_split_tiling())


if __name__ == '__main__':
    unittest.main()
