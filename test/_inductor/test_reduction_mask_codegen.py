import sympy

import torch
from torch._inductor.codegen.triton import TritonCSEVariable
from torch._inductor.utils import IndentedBuffer
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils._sympy.value_ranges import ValueRanges
from torch_npu._inductor.codegen.loop_emitter import LoopEmitter

from test_linear_codegen_execution_plan import LinearKernelFixture


class TestReductionMaskCodegen(LinearKernelFixture, TestCase):
    def test_mask_proof_uses_emitted_block_size(self):
        for length, block in ((1, 1), (31, 31), (31, 32), (197, 197), (197, 256), (256, 256)):
            with self.subTest(length=length, block=block):
                kernel = self.kernel(
                    space=(), reduction=(length,), whole=True, vector_blocks=(("r:0", block),)
                )
                (tree,) = kernel.range_trees
                (symbol,) = kernel._planned_entry_symbols
                entry = tree.full_range()
                constants = IndentedBuffer()
                kernel.codegen_static_numels(constants)
                self.assertIn(f"{symbol.name.upper()}BLOCK_SUB: tl.constexpr = {block}", constants.getvalue())
                code = IndentedBuffer()
                LoopEmitter._emit_coordinate(kernel, code, tree.plan, entry)
                mask = tree.mask_name()
                masks = {mask}
                kernel.filter_masks(masks)
                if length == block:
                    self.assertFalse(masks)
                    self.assertNotIn(f"{mask} =", code.getvalue())
                else:
                    self.assertEqual(masks, {mask})
                    self.assertIn(f"{mask} = {symbol} < {symbol}_numel", code.getvalue())

    def test_unproven_masks_are_retained(self):
        for length, optimize in ((197, True), (sympy.Symbol("s0", positive=True, integer=True), True), (256, False)):
            with self.subTest(length=length, optimize=optimize):
                kernel = self.kernel(space=(), reduction=(length,))
                kernel.optimize_mask = optimize
                mask = kernel.range_trees[0].mask_name()
                masks = {mask}
                kernel.filter_masks(masks)
                self.assertEqual(masks, {mask})

    def test_persistent_runtime_block_covers_full_extent(self):
        from triton import Config
        from torch_npu._inductor.runtime.triton_heuristics import set_reduction_runtime_blocks_to_numel

        for length in (197, 256):
            with self.subTest(length=length):
                configs = [Config({"R1BLOCK": block, "split_blocks": (block,)}) for block in (1, 64, 512)]
                set_reduction_runtime_blocks_to_numel(configs, [0], ["r1"], [length], ["R1BLOCK"])
                for config in configs:
                    self.assertEqual(config.kwargs["R1BLOCK"], length)
                    self.assertEqual(config.kwargs["split_blocks"], (length,))

    def test_semantic_mask_survives_axis_mask_elimination(self):
        kernel = self.kernel(space=(), reduction=(256,), whole=True)
        semantic_mask = TritonCSEVariable("semantic_mask", ValueRanges.unknown(), torch.bool, (256,))
        masks = {kernel.range_trees[0].mask_name(), semantic_mask}
        kernel.filter_masks(masks)
        self.assertEqual(masks, {semantic_mask})


if __name__ == "__main__":
    run_tests()
