import unittest
from math import prod
from types import SimpleNamespace
from unittest.mock import patch

import sympy
import torch
import torch_npu
from torch._inductor.codegen.simd import CantSplit
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.value_ranges import int_oo
from torch_npu._inductor.codegen.triton import NPUIndexTritonKernel


class TestLinearSymbolicRanges(unittest.TestCase):
    def test_split_iteration_ranges(self):
        shape_env = ShapeEnv()
        rows = shape_env.create_unbacked_symint().node.expr
        width = shape_env.create_unbacked_symint().node.expr
        shape_env.constrain_symbol_range(rows, 0, int_oo)
        shape_env.constrain_symbol_range(width, 0, int_oo)
        batch, cols = map(sympy.Integer, (6, 20161))
        groups = (batch, rows, cols, sympy.S.One)
        split = NPUIndexTritonKernel._split_iteration_ranges

        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(shape_env))):
            ranges, (pointwise, reduction) = split(groups, ((batch, rows * cols), ()))
            self.assertEqual(ranges, [[batch], [rows], [cols], []])
            self.assertEqual(reduction, [])
            z, y, x = sympy.symbols("z y x", integer=True)
            self.assertEqual([get((z, y, x)) for get in pointwise], [z, cols * y + x])
            with self.assertRaises(CantSplit):
                split(groups, ((batch, rows * cols + 1), ()))

            # Both trailing pointwise axes may be dynamic.
            groups = (rows, width, sympy.S.One)
            ranges, (pointwise, reduction) = split(groups, ((rows * width,), (sympy.S.One,)))
            self.assertEqual(ranges, [[rows], [width], []])
            self.assertEqual([get((y, x)) for get in pointwise], [width * y + x])
            self.assertEqual([get((y, x)) for get in reduction], [0])
            with self.assertRaises(CantSplit):
                split((rows, width, cols, sympy.S.One), ((rows * width, cols), ()))
            with self.assertRaises(CantSplit):
                split(groups, ((rows * width, sympy.S.One), ()))
            with self.assertRaises(CantSplit):
                split((rows, width, cols), ((rows * width,), (cols,)))

    def test_compile_dynamic_zero_fill(self):
        if not torch.npu.is_available():
            self.skipTest("requires an Ascend NPU")

        import triton
        import triton.language as tl
        from torch._inductor.utils import run_and_get_code
        from torch_npu._inductor import config as npu_config
        from torch_npu._inductor.runtime import triton_helpers, triton_heuristics

        if not npu_config.is_ascend950:
            self.skipTest("requires the Ascend 950 linear backend")
        torch_npu._inductor._load_triton_backend()
        triton_helpers.set_driver_to_gpu()

        @triton.jit
        def touch_mask(mask, rows):
            if rows > 0:
                tl.store(mask, False)

        def zero_fill(length):
            rows = length.item()
            torch._check(rows >= 0)
            mask = torch.full((6, rows, 20161), False, dtype=torch.bool, device=length.device)
            # The external consumer fixes the allocation layout before scheduling.
            touch_mask[(1,)](mask, rows, compile_mode="simd_simt_template", num_warps=1)
            return mask

        configs = triton_heuristics.triton_config_npu_index

        def one_bounded_config(*args, **kwargs):
            # Only one native tile is needed to exercise the generated indexing.
            for candidate in configs(*args, **kwargs):
                blocks = {
                    k: v for k, v in candidate.kwargs.items()
                    if k.endswith(("BLOCK", "BLOCK_SUB")) and isinstance(v, int)
                }
                leaf_size = prod(v for k, v in blocks.items() if k.endswith("BLOCK_SUB"))
                if max(blocks.values(), default=1) <= 4096 and leaf_size <= 65536:
                    return [candidate]
            raise AssertionError("no bounded pointwise config")

        with (
            torch._dynamo.config.patch(capture_scalar_outputs=True),
            torch._inductor.config.patch(fx_graph_cache=False, compile_threads=1),
            patch.object(npu_config, "inductor_ascend_linear_mode", "linear"),
            patch.object(triton_heuristics, "triton_config_npu_index", one_bounded_config),
        ):
            compiled = torch.compile(zero_fill, fullgraph=True, dynamic=False)
            length = torch.tensor(1151, dtype=torch.int64, device="npu")
            first, codes = run_and_get_code(compiled, length)
            source = "\n".join(codes)
            self.assertIn("'axis_names': ['z0', 'y1', 'x2']", source)
            self.assertIn("x2 + 20161*y1", source)
            self.assertNotIn("div_floor_integer(xindex", source)

            for rows in (1151, 0, 1, 17):
                with self.subTest(rows=rows):
                    length.fill_(rows)
                    actual = first if rows == 1151 else compiled(length)
                    expected = zero_fill(length)
                    self.assertEqual(actual.stride(), expected.stride())
                    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
